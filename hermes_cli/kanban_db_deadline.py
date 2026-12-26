"""Runtime-cap accounting: how many times in a row a card hit its cap or parked at its soft
deadline, and what a capped run had saved when it was stopped.

Both streaks are read from the event log. ``consecutive_failures`` cannot hold them: it is the
crash budget, and every timed wake resets it, so a card that parks or overruns forever would
never reach a limit. Only a person's decision or a finished card starts them over.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, NamedTuple, Optional

from hermes_cli import kanban_db as _kb
from hermes_cli.kanban_constants import (
    DEADLINE_OVERRUN_LIMIT,
    DEADLINE_PARK_LIMIT,
    SOFT_DEADLINE_FRACTION,
)

_log = logging.getLogger(__name__)

_FRESH_START_KINDS = ("completed", "descendant_invalidated", "unblocked", "assigned")
# A park streak also ends where the card changed hands with a result, or already asked for help.
_PARK_BREAK_KINDS = ("blocked", "block_loop_detected", "review_requested", "changes_requested")

_SUMMARY_MAX_CHARS = 2000
_TRANSCRIPT_PATIENCE_SECONDS = 2.0


def _is_fresh_start(kind: str, payload: Mapping[str, Any]) -> bool:
    if kind == "unblocked":
        return "deadline" not in payload  # the timer's own wake is nobody's decision
    if kind == "assigned":  # same rule as ``assign_task``: only a different profile starts over
        return "from" in payload and payload["from"] != payload.get("assignee")
    return kind in ("completed", "descendant_invalidated")


def count_overruns(events_newest_first: Iterable[tuple[str, Mapping[str, Any]]]) -> int:
    """Wall-clock overruns since the last fresh start. An iteration-budget ``timed_out`` carries
    no ``limit_seconds``: that one is charged to the failure counter, not here."""
    count = 0
    for kind, payload in events_newest_first:
        if _is_fresh_start(kind, payload):
            break
        if kind == "timed_out" and payload.get("limit_seconds") is not None:
            count += 1
    return count


def _events_newest_first(
    conn: sqlite3.Connection, task_id: str, kinds: tuple[str, ...],
) -> Iterator[tuple[str, dict]]:
    marks = ",".join("?" * len(kinds))
    for row in conn.execute(
        f"SELECT kind, payload FROM task_events WHERE task_id = ? AND kind IN ({marks}) "
        "ORDER BY id DESC", (task_id, *kinds),
    ).fetchall():
        yield row["kind"], _kb._json_dict(row["payload"])


def overrun_streak(conn: sqlite3.Connection, task_id: str) -> int:
    return count_overruns(_events_newest_first(conn, task_id, (*_FRESH_START_KINDS, "timed_out")))


def overrun_limit(max_retries: Optional[int]) -> tuple[int, str]:
    """``(limit, source)``; the card's own ``max_retries`` wins, as it does for failures."""
    return (int(max_retries), "task") if max_retries is not None else (DEADLINE_OVERRUN_LIMIT, "default")


def park_streak(conn: sqlite3.Connection, task_id: str) -> int:
    """Soft-deadline parks in a row. Crashes and overruns in between do not break the streak:
    each wake clears the failure counter, so breaking it here would let the pair alternate forever."""
    count = 0
    for kind, payload in _events_newest_first(
            conn, task_id, (*_FRESH_START_KINDS, *_PARK_BREAK_KINDS, "scheduled")):
        if kind in _PARK_BREAK_KINDS or _is_fresh_start(kind, payload):
            break
        if kind == "scheduled" and payload.get("soft_deadline"):
            count += 1
    return count


def says_partial(reason: Optional[str]) -> bool:
    """The label the deadline notice asks for on a hand-over of unfinished work."""
    return (reason or "").lstrip("[*_ ").upper().startswith("PARTIAL")


def is_partial_block(conn: sqlite3.Connection, task_id: str, reason: Optional[str]) -> bool:
    """True when the running, capped attempt blocks with work done and more to do. Stricter than a
    park: the label is required, because a late block may still be a real question to a person."""
    return says_partial(reason) and is_soft_deadline_park(conn, task_id, reason)


def is_deadline_handover_block(conn: sqlite3.Connection, task_id: str, reason: Optional[str]) -> bool:
    """True when the running, capped attempt blocks as a deadline hand-over: it carries the
    PARTIAL label, or the park limit is already exhausted at this deadline.

    The second arm is structural, not a wording test. Once ``DEADLINE_PARK_LIMIT`` soft-deadline
    parks in a row have run, the deadline notice tells the worker to block instead of park, so a
    needs_input block past the soft deadline is that instructed hand-over whichever words the
    worker chose (t_af3915d6 run 3 wrote "Soft-deadline handover: ..." — no PARTIAL prefix —
    and would otherwise re-arm the triage counter by the notice's own instruction). An unlabelled
    late block with no park streak is still a real blocker and keeps counting."""
    if not is_soft_deadline_park(conn, task_id, reason):
        return False
    return says_partial(reason) or park_streak(conn, task_id) >= DEADLINE_PARK_LIMIT


def is_soft_deadline_park(conn: sqlite3.Connection, task_id: str, reason: Optional[str]) -> bool:
    """True when the running, capped attempt is handing over because of its cap: it is past the
    soft deadline, or its reason says PARTIAL. A park that waits for something else is neither."""
    row = conn.execute(
        "SELECT t.max_runtime_seconds AS cap, r.started_at FROM tasks t "
        "JOIN task_runs r ON r.id = t.current_run_id WHERE t.id = ? AND t.status = 'running'",
        (task_id,),
    ).fetchone()
    if row is None or row["cap"] is None:
        return False
    started = _kb._to_epoch(row["started_at"])
    past_soft = started is not None and time.time() - started >= SOFT_DEADLINE_FRACTION * int(row["cap"])
    return past_soft or says_partial(reason)


def park_limit_reason(parks: int, reason: Optional[str]) -> str:
    return (f"Runtime cap too small for the work left: {parks} runs in a row already parked at the "
            f"soft deadline (limit {DEADLINE_PARK_LIMIT}). Raise the cap, split the card or change "
            f"the model route, then unblock. Last run: {reason or 'no reason given'}")


# --- What a stopped run had saved ---


class UnfinishedWork(NamedTuple):
    summary: str
    no_model_reply: bool  # only when the transcript was read and holds none


def _clip(text: Any, limit: int) -> str:
    """Redacted BEFORE the cut: a cut through a token leaves a body the redactor no longer knows."""
    flat = " ".join(str(_kb.redact_review_value(str(text or ""))).split())
    return flat if len(flat) <= limit else flat[: limit - 1].rstrip() + "…"


def _transcript_lines(conn: sqlite3.Connection, run_id: int) -> tuple[list[str], bool]:
    """``(lines, no_model_reply)`` from the session the owner admitted this run into."""
    row = conn.execute(
        "SELECT payload FROM task_events WHERE run_id = ? AND kind = 'owner_admitted' "
        "ORDER BY id DESC LIMIT 1", (run_id,),
    ).fetchone()
    admitted = _kb._json_dict(row["payload"]) if row else {}
    if not admitted.get("db") or not admitted.get("session_id"):
        return [], False
    from persistence_assembly import open_persistence_reader
    from session_rules.turns import FAILED_TURN_DISPLAY_KIND, flatten_message_text
    with open_persistence_reader(
            Path(admitted["db"]), patience_s=_TRANSCRIPT_PATIENCE_SECONDS) as owner:
        messages = owner.messages.read_conversation(admitted["session_id"])
    # The owner closes a lost turn with a notice in the assistant role; the model never wrote it.
    replies = [m for m in messages
               if m.role == "assistant" and m.display_kind != FAILED_TURN_DISPLAY_KIND]
    if not replies:
        if any(m.compressed_summary for m in messages):
            return ["No model reply since the last context compaction."], False
        return ["No model reply finished before the cap: the run spent it waiting for the model."], True
    calls = sum(len(m.tool_calls or ()) for m in replies)
    last_tool = next((m.tool_name for m in reversed(messages) if m.role == "tool" and m.tool_name), None)
    lines = [f"Model replies: {len(replies)}; tool calls: {calls}"
             + (f"; last finished tool: {last_tool}" if last_tool else "") + "."]
    text = next((t for t in (flatten_message_text(m.content).strip() for m in reversed(replies)) if t), "")
    if text:
        lines.append(f"Last model text: {_clip(text, 700)}")
    return lines, False


def _board_lines(conn: sqlite3.Connection, task_id: str, run_id: int) -> list[str]:
    """What this run's own profile left on the card since the run started."""
    run = conn.execute("SELECT profile, started_at FROM task_runs WHERE id = ?", (run_id,)).fetchone()
    since = _kb._to_epoch(run["started_at"]) if run else None
    if since is None:
        return []
    lines = []
    comments = conn.execute(
        "SELECT body FROM task_comments WHERE task_id = ? AND author = ? AND created_at >= ? "
        "ORDER BY id DESC", (task_id, run["profile"], since),
    ).fetchall()
    if comments:
        last = _clip(_kb._lossy_text(comments[0]["body"]), 600)
        lines.append(f"Comments posted: {len(comments)}; last: {last}")
    files = [row["filename"] for row in conn.execute(
        "SELECT filename FROM task_attachments WHERE task_id = ? AND created_at >= ? "
        "ORDER BY id DESC LIMIT 5", (task_id, since))]
    if files:
        lines.append(f"Files attached: {_clip(', '.join(files), 300)}")
    return lines


def unfinished_work(
    conn: sqlite3.Connection, task_id: str, run_id: int, *, elapsed: int, limit: int,
    progress: Optional[Mapping[str, Any]] = None,
) -> UnfinishedWork:
    """Bounded, redacted summary of what a run stopped at its cap had already saved. Opens no
    write transaction, and an unreadable transcript never stops the booking: the worker is
    already dead, so its run must still be closed ``timed_out`` this tick."""
    lines = [f"UNFINISHED: stopped at its {limit}s runtime cap after {elapsed}s. "
             "This is what the run had saved, not a completed result."]
    no_reply = False
    try:
        found, no_reply = _transcript_lines(conn, run_id)
        lines += found
    except Exception:  # health: allow BLE001 -- another profile's store; the booking must go on
        _log.warning("kanban: transcript of run %s unreadable for its timeout summary", run_id, exc_info=True)
        lines.append("The run's transcript could not be read.")
    if progress:
        lines.append(f"Last heartbeat: {_clip(progress.get('activity') or 'no activity named', 160)} "
                     f"({progress.get('api_calls', '?')} model calls finished in that turn).")
    lines += _board_lines(conn, task_id, run_id)
    return UnfinishedWork("\n".join(lines)[:_SUMMARY_MAX_CHARS], no_reply)
