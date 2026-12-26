"""Background jobs a Kanban run leaves behind.

The worker's terminal fence keeps every background job when a worker is lost: a chat session adopts
its own again. A Kanban retry is a new session that would only run beside them. The fence cannot
tell how a run ended; the board can, so the decision is made here:

* a run that was STOPPED (cap, crash, reclaim, ...): its jobs are stopped before a retry starts;
* a run that handed the card over itself (completed, blocked, scheduled, review): its jobs go on;
* a job started with ``persist_on_release`` goes on either way.

Whatever goes on, or could not be stopped, is named in the run's summary and metadata.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from pathlib import Path
from typing import Any, Iterable, Optional

from hermes_cli import kanban_db as _kb
from hermes_cli import kanban_db_dispatch as _kbd

_log = logging.getLogger(__name__)

# Ends the worker did not choose. An outcome missing here keeps its jobs, and names them.
STOPPED_RUN_OUTCOMES = (
    "timed_out", "crashed", "reclaimed", "stale", "rate_limited", "harness_interrupted",
    "content_policy_blocked", "gave_up", "spawn_failed", "failed",
)

_METADATA_KEY = "background_jobs"
_LINE_PREFIX = "Background jobs: "
_COMMAND_MAX_CHARS = 160
_LABELS = (
    ("not_stopped", "COULD NOT BE STOPPED"),
    ("kept", "still running, started with persist_on_release"),
    ("left_running", "left running by this run"),
    ("stopped", "stopped with the run"),
)


def _command(job: dict[str, Any]) -> str:
    """What the worker asked to run, redacted before it is cut: from its process checkpoint, since
    the live command line starts with the terminal tool's own shell setup."""
    text = ""
    try:
        if job.get("profile_home") and job.get("proc_id"):
            entries = json.loads((Path(job["profile_home"]) / "processes.json").read_text(encoding="utf-8"))
            text = next((str(entry.get("command") or "") for entry in entries
                         if entry.get("session_id") == job["proc_id"] and entry.get("pid") == job["pid"]), "")
        if not text:
            import psutil

            text = " ".join(psutil.Process(int(job["pid"])).cmdline())
    except Exception:  # health: allow BLE001 -- a label only; the job is identified by pid and start time
        _log.debug("kanban: no command recorded for job %s", job.get("pid"), exc_info=True)
    flat = " ".join(str(_kb.redact_review_value(text)).split())
    return (flat if len(flat) <= _COMMAND_MAX_CHARS else flat[: _COMMAND_MAX_CHARS - 1] + "…") or "command unknown"


def _settle_job(job: dict[str, Any], *, stop: bool) -> Optional[dict[str, Any]]:
    """Stop or keep one job; its record, or None when nothing of it is running."""
    from tools import worker_terminal_fence as fence

    # A receipt written before start times were kept proves nothing about a live pid.
    if not job.get("start_ticks") or not fence.job_alive(job):
        return None
    record = {"pid": job["pid"], "start_ticks": job["start_ticks"], "command": _command(job)}
    if job.get("persist_on_release"):
        return {**record, "state": "kept"}
    if not stop:
        return {**record, "state": "left_running"}
    left = fence.stop_preserved_job(job)
    if left:
        return {**record, "state": "not_stopped", "running_pids": left}
    return {**record, "state": "stopped"}


def _survivor_record(entry: dict[str, Any]) -> Optional[dict[str, Any]]:
    """A foreground command the fence itself could not end, while that exact process still runs."""
    from tools import worker_terminal_fence as fence

    if not entry.get("start_ticks") or not fence.job_alive(entry):
        return None
    return {"pid": entry["pid"], "start_ticks": entry["start_ticks"], "command": _command(entry),
            "state": "not_stopped"}


def _summary_line(jobs: Iterable[dict[str, Any]]) -> str:
    jobs = list(jobs)
    parts = []
    for state, label in _LABELS:
        named = [f"pid {', '.join(map(str, job.get('running_pids') or [job['pid']]))} ({job['command']})"
                 for job in jobs if job["state"] == state]
        if named:
            parts.append(f"{label}: {'; '.join(named)}")
    return _LINE_PREFIX + ". ".join(parts) + "."


def _with_line(summary: Optional[str], line: str) -> str:
    """``summary`` with its background line replaced; second in an UNFINISHED one, else last."""
    lines = [text for text in (summary or "").split("\n") if not text.startswith(_LINE_PREFIX)]
    if lines == [""]:
        return line
    lines.insert(1 if lines[0].startswith("UNFINISHED") else len(lines), line)
    return "\n".join(lines)


def _record(conn: sqlite3.Connection, task_id: str, run_id: int, found: list[dict[str, Any]], reason: str) -> None:
    """Merge ``found`` into the closed run; writes nothing when it says nothing new."""
    with _kb.write_txn(conn):
        row = conn.execute("SELECT summary, metadata FROM task_runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            return
        metadata = _kb._json_dict(row["metadata"])
        known = {(job["pid"], job["start_ticks"]): job for job in metadata.get(_METADATA_KEY) or []}
        merged = {**known, **{(job["pid"], job["start_ticks"]): job for job in found}}
        if merged == known:
            return
        jobs = list(merged.values())
        conn.execute(
            "UPDATE task_runs SET summary = ?, metadata = ? WHERE id = ?",
            (_with_line(row["summary"], _summary_line(jobs)),
             _kb._json_or_null({**metadata, _METADATA_KEY: jobs}), run_id),
        )
        _kb._append_event(conn, task_id, _METADATA_KEY, {"reason": reason, "jobs": found}, run_id=run_id)


def settle_jobs(
    conn: sqlite3.Connection, task_id: str,
    fences: Iterable[tuple[int, dict[str, Any], dict[str, Any]]], *, reason: str,
) -> list[int]:
    """Stop or name the jobs behind each closed fence; the pids that should be gone and are not."""
    still_running: list[int] = []
    for run_id, _identity, fence in fences:
        row = conn.execute("SELECT outcome, ended_at FROM task_runs WHERE id = ?", (run_id,)).fetchone()
        if row is None or row["ended_at"] is None:
            continue
        stop = row["outcome"] in STOPPED_RUN_OUTCOMES
        found = [job for job in (_settle_job(entry, stop=stop) for entry in fence.get("preserved") or []) if job]
        still_running += [pid for job in found for pid in job.get("running_pids", ())]
        found += [job for job in map(_survivor_record, fence.get("survivors") or []) if job]
        if found:
            _record(conn, task_id, run_id, found, reason)
    return still_running


def settle_stopped_runs(conn: sqlite3.Connection) -> None:
    """Stop the jobs of every run that was just stopped, whichever path stopped it.

    Runs on each tick after the reclaim passes and before any spawn, so a card that gets no retry is
    covered too. ``reap_terminal_workers`` clears ``worker_pid`` about two minutes after the end, which
    bounds both this scan and the attempts on a job that will not die; that one stays named on the
    run, and the spawn gate goes on holding its retry.
    """
    marks = ",".join("?" * len(STOPPED_RUN_OUTCOMES))
    rows = conn.execute(
        "SELECT id, task_id, claim_lock FROM task_runs WHERE ended_at IS NOT NULL "
        f"AND worker_pid IS NOT NULL AND outcome IN ({marks})", STOPPED_RUN_OUTCOMES,
    ).fetchall()
    host_prefix = _kb._host_prefix()
    for row in rows:
        if not str(row["claim_lock"] or "").startswith(host_prefix):
            continue
        started = time.monotonic()
        try:
            fences, _blocked = _kbd._fence_bound_worker_incarnations(
                conn, row["task_id"], run_ids={int(row["id"])}, reason="kanban_run_stopped")
            left = settle_jobs(conn, row["task_id"], fences, reason="kanban_run_stopped")
        except Exception:  # health: allow BLE001 -- one run must not stop the tick; the spawn gate still holds its retry
            _log.warning("kanban: background jobs of stopped run %s not settled", row["id"], exc_info=True)
            continue
        if left:
            _log.warning("kanban: run %s of %s left processes that could not be stopped after %.1fs: %s",
                         row["id"], row["task_id"], time.monotonic() - started, left)
