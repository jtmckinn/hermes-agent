"""Cross-turn identical-tool-target loop watch for kanban workers (t_6529b244 Gap 2).

The per-turn guardrail controller (``agent.tool_guardrails``) resets every turn, so a
worker replaying the same read across hundreds of turns — run1754 re-scanned the same
cron announce outputs for four hours while every liveness check passed — never trips it,
and the kanban board saw only heartbeats: proof of BUSY, never of PROGRESS.

This module keeps one tiny consecutive-streak memory per worker process (a dispatcher
worker serves exactly one task, so process state is run state) and, at the streak
threshold, asks ``tools.kanban_tools`` to record a ``loop_suspect`` task event so the
daemon, gate reviewers, and leg-watch lanes can distinguish a busy loop from real work.

Fire-and-forget: never raises into the agent loop.
"""

from __future__ import annotations

import hashlib
import os
import threading
from typing import Any, Mapping

# Nth consecutive identical (tool, canonical args) call that surfaces loop_suspect.
# Deliberately above the in-turn guardrail notice (3): this is a board-visible claim,
# so a legitimate double-check plus one retry must never raise it.
LOOP_SUSPECT_STREAK_THRESHOLD = 8
# Re-fire cadence for the SAME target after the first claim (8 -> 40 -> 72 ...). The
# kanban-db note dedupes on its own ladder too, so this only bounds attempted writes.
LOOP_SUSPECT_REFIRE_EVERY = 32

_LOCK = threading.Lock()
_state: dict[str, Any] = {"sig": None, "count": 0}


def reset_state() -> None:
    """Drop streak memory (tests; safe between runs in a reused process)."""
    with _LOCK:
        _state["sig"] = None
        _state["count"] = 0


def _call_signature(tool_name: str, args: Mapping[str, Any] | None) -> tuple[str, str]:
    """Return ``(digest, human_preview)`` for one call target.

    The digest is the identity (tool + canonical args); the preview is a bounded hint
    for the event payload, same 120-char convention as the guardrail result stub.
    """
    from agent.tool_guardrails import canonical_tool_args

    canonical = canonical_tool_args(args or {})
    digest = hashlib.sha256(f"{tool_name}|{canonical}".encode("utf-8", "replace")).hexdigest()[:16]
    keys = ",".join(sorted(args or {}))
    return digest, f"{tool_name}({keys}) {canonical[:120]}"


def observe_worker_tool_call(tool_name: str, args: Mapping[str, Any] | None) -> None:
    """Count consecutive identical tool targets; report ``loop_suspect`` at the threshold.

    Called from the tool executor at every tool start. Zero-cost for non-kanban
    sessions; pollers (``process_manage``, ``*_poll``/``*_get_result``) are exempt for
    the same reason the stall guard exempts them: an unchanged poll IS progress.
    """
    if not os.environ.get("HERMES_KANBAN_TASK"):
        return
    from agent.tool_guardrails import is_stall_guard_repeatable

    if is_stall_guard_repeatable(tool_name):
        return
    try:
        digest, preview = _call_signature(tool_name, args)
    except Exception:
        return
    with _LOCK:
        if _state["sig"] == digest:
            _state["count"] += 1
        else:
            _state["sig"], _state["count"] = digest, 1
        count = _state["count"]
        fire = count == LOOP_SUSPECT_STREAK_THRESHOLD or (
            count > LOOP_SUSPECT_STREAK_THRESHOLD
            and (count - LOOP_SUSPECT_STREAK_THRESHOLD) % LOOP_SUSPECT_REFIRE_EVERY == 0
        )
    if not fire:
        return
    try:
        from tools.kanban_tools import note_worker_loop_suspect_from_env

        note_worker_loop_suspect_from_env(tool_name, preview, count, digest)
    except Exception:
        # The watch must never break the agent loop; a missed note costs nothing, the
        # streak state already advanced.
        pass
