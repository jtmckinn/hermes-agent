"""Dispatcher: crash/stale/orphan detection, failure accounting and the respawn circuit breaker, memory-aware concurrency caps, the one-shot ``dispatch_once`` pass, worker spawning (``_default_spawn``), worker-log rotation and the long-lived ``run_daemon`` loop.

Split out of ``hermes_cli.kanban_db``; origin-resident helpers are reached
late-bound via ``_kb`` (import-cycle breaking) so monkeypatching
``kanban_db.<name>`` keeps working.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import signal
import logging
import sqlite3
import subprocess
import sys
import time
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Any
from typing import Callable
from typing import Iterable
from typing import Mapping
from typing import Optional
from typing import TYPE_CHECKING

from hermes_cli.quiet_single_query import KANBAN_WORKER_EXIT_TRAILER
from hermes_cli._startup_fast import project_root_str
from hermes_cli.kanban_worker_log import open_task_worker_log as _open_worker_log

if TYPE_CHECKING:
    from hermes_cli.kanban_db import Task


from hermes_cli.kanban_constants import DEFAULT_FAILURE_LIMIT

DEFAULT_RATE_LIMIT_COOLDOWN_SECONDS = 300  # 5 minutes (shared with kanban_db_respawn_guard)

# Keep a little wall-clock budget for the worker to observe a terminal timeout
# and make a terminal board call (kanban_block/kanban_complete/kanban_request_review)
# before max_runtime_seconds kills it.
KANBAN_TERMINAL_TIMEOUT_GRACE_SECONDS = 30

# A healthy worker is still alive for a while after kanban_complete /
# kanban_request_review returns (final assistant turn, session persistence), so
# a run's retained worker is only reaped once ended_at is at least this old
# (two default dispatch ticks).
TERMINAL_WORKER_REAP_GRACE_SECONDS = 120

# Cooldown after a rate-limited (quota-wall) requeue before re-spawning. Without
# it the task would re-spawn on the very next tick and bounce off the same quota
# wall, burning a worker slot every tick for hours. Overridable via
# ``HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS``.
# (The constant itself is defined above, shared with kanban_db_respawn_guard.)


# Measured liveness of a task row that currently occupies a concurrency slot.
# ``UNCHECKED`` means the probe could not run; it is NEVER folded into "alive",
# because a capacity page that guesses healthy is the blind spot this
# diagnostic exists to close (t_568f2370, @pve's measured-cause rule).
LIVENESS_ALIVE = "alive"
LIVENESS_DEAD = "DEAD"
LIVENESS_UNCHECKED = "UNCHECKED"
LIVENESS_NO_PID = "no-pid"
LIVENESS_FOREIGN = "FOREIGN-HOST"

# Slot holders named in one diagnostic line. Caps are small by nature; the
# bound only exists so a pathological board cannot mint a kilobyte-per-tick log.
_MAX_CAPACITY_HOLDER_ROWS = 16


@dataclass
class SlotHolder:
    """One task row occupying a concurrency slot, with its MEASURED liveness.

    ``liveness`` is measured here, at the emitting tick, never inferred from
    silence: ``heartbeat_age_s`` is the row's own silence in seconds and rides
    beside the pid answer so a live-but-wedged worker reads as one number
    instead of an adjective.
    """

    task_id: str
    board: str
    pid: Optional[int]
    liveness: str
    heartbeat_age_s: Optional[int] = None
    assignee: Optional[str] = None

    def render(self) -> str:
        # A missing pid needs no pid token: the liveness field below already
        # answers with its own ``no-pid`` (LIVENESS_NO_PID), and emitting both
        # read "no-pid no-pid". The pid number is shown only when it exists.
        pid = f" pid {self.pid}" if self.pid else ""
        hb = "" if self.heartbeat_age_s is None else f" hb {self.heartbeat_age_s}s"
        who = f" ({self.assignee})" if self.assignee else ""
        # Say what a non-local answer MEANS: a reader must not have to know
        # that the pid belongs to another host to read the line correctly.
        note = " (pid unreadable from this host)" if self.liveness == LIVENESS_FOREIGN else ""
        return f"{self.task_id}@{self.board}{who}{pid} {self.liveness}{hb}{note}"


@dataclass
class UrgentBurst:
    """State of the bounded urgent admission lane for one dispatcher tick.

    ``burst`` is the configured ceiling of EXTRA slots above
    ``kanban.max_in_progress`` that urgent work may occupy; ``used`` is how far
    the live running count is already above that ceiling (derived from the
    measured running count, never from a stored counter a crashed worker could
    leak); ``free`` is what this tick may still spend. ``threshold`` is the
    priority fallback that also makes a card urgent — the primary mark is the
    explicit ``tasks.urgent`` column, because ``priority`` is a casual author
    knob (``hermes kanban create/edit --priority`` and the dashboard are its only
    writers, and the same value 100 carries a real escalation and routine review
    work alike) and must not buy an above-cap slot (t_4600783e).
    """

    burst: int
    used: int
    free: int
    threshold: int
    # True when urgent work is actually waiting (ready/review, unclaimed). The
    # lane is never reported as "exhausted" on a quiet board.
    demand: bool = False
    # Set only when a free burst slot was refused by a guard that outranks the
    # lane (the board's own ``max_spawn``), so the summary can name it.
    suppressed_by: Optional[str] = None
    # Task ids admitted through the lane on this tick.
    admitted: list[str] = field(default_factory=list)
    # The board's own remaining max_spawn room when the lane was measured, if the
    # board declares a cap. A guard that outranks the lane: the lane buys HOST
    # room, not permission to break the board's declared concurrency contract.
    board_budget: Optional[int] = None
    # How many RUNNING tasks actually satisfy the urgency predicate at the
    # moment the lane was measured. Display attribution only — the admission
    # budget stays ``used = running - cap``, because a host over its cap earns
    # no new burst slots whoever caused it. This exists because ``used`` is
    # positive for ANY above-cap residency, including a cap lowered after
    # admission (2026-12-18: a live 2→8→2 cap excursion left six non-urgent
    # workers permanently labelled "urgent burst" residents). None = the count
    # could not be measured; callers must treat attribution as unknown, never zero.
    urgent_running: Optional[int] = None

    def render(self) -> str:
        """One line naming the lane state, for the suppression summary.

        The point is to make a lane that is *free* visible in a line that would
        otherwise read as "held": an operator (and the 15-minute watcher) must
        be able to tell "urgent work would start now" from "urgent work is
        stuck" without reading code. Every branch names the knob
        (``kanban.urgent_burst``) so a log line is greppable to its config key.
        """
        knob = f"kanban.urgent_burst={self.burst}"
        if self.suppressed_by:
            return (f"urgent lane free but suppressed by {self.suppressed_by} — "
                    f"urgent work waits ({knob}, "
                    f"{self.used} above cap)")
        if self.free > 0:
            return (f"urgent lane: burst slot {min(self.used + 1, self.burst)} of "
                    f"{self.burst} is free ({knob}) — an urgent card starts now "
                    f"instead of waiting for a normal slot "
                    f"({urgency_fallback_label(self.threshold)})")
        if self.demand:
            return (f"urgent lane exhausted: {self.used} of {self.burst} burst "
                    f"slots are already above the cap ({knob}) — the next urgent "
                    "card waits")
        return (f"urgent lane: {self.used}/{self.burst} burst slots in use above "
                f"the cap ({knob}); no urgent work waiting")


def _fmt_wait_age(seconds: Optional[int]) -> str:
    """Compact human-facing wait age for diagnostic lines: 45s / 47m / 3h12m."""
    if seconds is None:
        return "unknown"
    if seconds < 90:
        return f"{seconds}s"
    if seconds < 5400:
        return f"{seconds // 60}m"
    return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"


def _ready_queue_backlog(conn: sqlite3.Connection) -> tuple[Optional[int], Optional[int]]:
    """``(ready_depth, oldest_ready_age_seconds)`` for this board, this tick.

    Deliberately the same definition ``board_stats`` publishes as
    ``oldest_ready_age_seconds`` (``MIN(created_at)`` over ``status = 'ready'``
    rows) so the dispatcher line and ``hermes kanban stats`` can never disagree
    about how long work has been waiting. Cost is one COUNT/MIN over a
    row-count-bounded table, paid only on a tick that is actually holding.
    """
    row = conn.execute(
        "SELECT COUNT(*) AS n, MIN(created_at) AS ts FROM tasks WHERE status = 'ready'"
    ).fetchone()
    depth = int(row["n"]) if row is not None else 0
    if depth == 0:
        return 0, None
    ts = row["ts"]
    age = max(int(time.time()) - int(ts), 0) if ts is not None else None
    return depth, age


@dataclass
class CapacityHold:
    """This tick claimed nothing because the slot budget was already full.

    ``scope`` names which cap bound the tick — ``host`` (``kanban.max_in_progress``
    across every board), ``board`` (the board's ``max_spawn``) or ``lane``
    (``kanban.max_in_progress_per_profile`` on every spawnable card's assignee) —
    the same three-way predicate ``scripts/kanban-dispatcher-liveness.sh`` calls
    ``DISPATCH_LIVENESS_BUSY_HOST``. ``holders`` carries each slot's measured
    liveness, which is what turns a dead-claim wedge from an investigation into
    one line naming the dead pid (t_568f2370).
    """

    scope: str
    running: int
    cap: int
    holders: list[SlotHolder] = field(default_factory=list)
    # Set when the host cap is full but the bounded urgent lane was consulted
    # (free, exhausted, or refused by a higher guard). ``capacity_hold`` is what
    # stops the NORMAL lane, so the lane state rides along here to say plainly
    # that urgent work is not stuck behind this hold.
    urgent_lane: Optional[UrgentBurst] = None
    # Backlog measured on this tick for the board the cap bound: how many cards
    # sit ``ready`` and how long the oldest has waited (same definition as
    # ``board_stats``' ``oldest_ready_age_seconds``: MIN(created_at) over ready
    # rows). Without it a hold line cannot distinguish "slot frozen while work
    # backs up" — the dead-holder wedge (84 deferred ticks) — from "cap reached
    # on an idle board, nothing wants this slot".
    ready_depth: Optional[int] = None
    ready_oldest_age_s: Optional[int] = None

    @property
    def holders_all_alive(self) -> bool:
        """True only when holders were enumerated AND each one measured alive.

        Empty is False on purpose: a cap we reached whose holders we could not
        enumerate is not a proven-benign tick, and this stays alert-biased.
        """
        return bool(self.holders) and all(h.liveness == LIVENESS_ALIVE for h in self.holders)

    def render(self) -> str:
        named = ", ".join(h.render() for h in self.holders[:_MAX_CAPACITY_HOLDER_ROWS])
        extra = len(self.holders) - _MAX_CAPACITY_HOLDER_ROWS
        if extra > 0:
            named += f" (+{extra} more)"
        above = ""
        if self.running > self.cap:
            # Running above the configured cap is not a broken counter: the
            # urgent lane admits slots ABOVE ``max_in_progress``, and a cap
            # lowered after admission also leaves the headroom negative. Say
            # which, or "(4/2)" reads as an arithmetic bug. Attribution comes
            # from the urgent-RUNNING count, never from ``used`` — ``used`` is
            # positive for both causes, so using it here blamed every
            # cap-lowered resident on the burst lane (2026-12-18 incident).
            ur = self.urgent_lane.urgent_running if self.urgent_lane is not None else None
            if ur is None:
                via = (
                    " via urgent burst"
                    if self.urgent_lane is not None and self.urgent_lane.used > 0
                    else ""
                )
            elif ur > 0:
                via = f" via urgent burst ({ur} urgent holder(s))"
            else:
                via = " — no urgent holders; the cap was lowered after admission"
            above = f" [{self.running - self.cap} above cap{via}]"
        line = (f"{self.scope} cap reached ({self.running}/{self.cap}){above} holders: "
                f"{named or 'none enumerable'}")
        if self.ready_depth is not None:
            line += f"; {self.ready_depth} ready waiting"
            if self.ready_oldest_age_s is not None:
                line += f" (oldest {_fmt_wait_age(self.ready_oldest_age_s)})"
        if self.urgent_lane is not None:
            line = f"{line}; {self.urgent_lane.render()}"
        return line


@dataclass
class DispatchResult:
    """Outcome of a single ``dispatch`` pass.

    ``kanban.default_assignee`` applied this tick before spawning (#27145). Surfaces the auto-assignment to
    telemetry / CLI / dashboard so the operator can see when the dispatcher is acting on the fallback rule
    ``kanban.max_in_progress_per_profile`` (#21582). Each entry is ``(task_id, assignee,
    current_running_count)``. NOT an operator-actionable failure — the task will be picked up on a
    subsequent tick when the assignee has capacity. Separate bucket so telemetry / dashboards can show "this
    profile is busy" vs
    the board's dispatch lock (issue #35240). A losing dispatcher does no DB writes this tick — the lock
    holder is making progress on the same board. This is the steady-state signal that a single-writer guard
    is
    """

    reclaimed: int = 0
    promoted: int = 0
    reconciled_orphans: list[str] = field(default_factory=list)
    """``running`` cards requeued by :func:`reconcile_orphaned_running` (broken
    claim bookkeeping, dead/gone worker)."""
    reaped_terminal_workers: list[str] = field(default_factory=list)
    """Task ids whose worker outlived its closed run and was terminated by
    :func:`reap_terminal_workers`."""
    spawned: list[tuple[str, str, str]] = field(default_factory=list)
    """``(task_id, assignee, workspace_path)`` triples."""
    urgent_lane: Optional[UrgentBurst] = None
    """State of the bounded urgent admission lane on this tick.

    Set when the host cap bound the tick and the lane was consulted: the lane's
    own ``render()`` says whether an urgent card could start now, is out of
    burst, or was refused by a guard that outranks it. ``admitted`` names the
    cards that actually entered through the lane. ``None`` whenever the cap was
    not the binding constraint — no lane state to report.
    """
    skipped_unassigned: list[str] = field(default_factory=list)
    """Ready task ids with no assignee at all — operator-actionable (usually a
    misfiled task waiting for routing)."""
    auto_assigned_default: list[str] = field(default_factory=list)
    """Unassigned task ids that had ``kanban.default_assignee`` applied this
    tick before spawning, so telemetry/CLI/dashboard can show the dispatcher
    acting on the fallback rule rather than explicit assignments."""
    skipped_nonspawnable: list[str] = field(default_factory=list)
    """Ready task ids whose assignee names a control-plane lane (e.g. a Claude
    Code terminal like ``orion-cc``), not a Hermes profile. Expected steady-state
    on multi-lane setups, NOT operator-actionable; tracked apart so health
    telemetry can tell "stuck" from "correctly idle"."""
    skipped_per_profile_capped: list[tuple[str, str, int]] = field(default_factory=list)
    """``(task_id, assignee, current_running_count)`` deferred because the
    assignee is at ``kanban.max_in_progress_per_profile``. Picked up on a later
    tick; separate bucket so dashboards show "profile busy" vs "stuck"."""
    crashed: list[str] = field(default_factory=list)
    """Task ids reclaimed because their worker PID disappeared."""
    auto_blocked: list[str] = field(default_factory=list)
    """Task ids auto-blocked by the spawn-failure circuit breaker."""
    timed_out: list[str] = field(default_factory=list)
    """Task ids whose workers exceeded ``max_runtime_seconds``."""
    stale: list[str] = field(default_factory=list)
    """Task ids reclaimed for no heartbeat within ``dispatch_stale_timeout_seconds``."""
    respawn_guarded: list[tuple[str, str]] = field(default_factory=list)
    """``(task_id, reason)`` skipped by the respawn guard: ``"blocker_auth"``
    (quota/auth error — also auto-blocked), ``"recent_success"`` (completed run
    within guard window), ``"active_pr"`` (GitHub PR URL in a recent comment)."""
    rate_limited: list[str] = field(default_factory=list)
    """Task ids whose workers bailed on a provider rate-limit / quota wall
    (EX_TEMPFAIL sentinel exit) and were released to ``ready`` WITHOUT counting
    a failure — a long quota window must never trip the circuit breaker."""
    harness_interrupted: list[str] = field(default_factory=list)
    """Task ids whose bound workers were killed by a gateway drain/restart
    (owner ``worker_lost`` with ``draining: true``, or the client's
    ``Gateway draining`` refusal trailer) and were released to ``ready``
    WITHOUT counting a failure — a harness maintenance stop must never spend a
    card's payload failure budget (2026-12-17: one raw gateway stop gave_up 5
    cards at limit 1)."""
    skipped_locked: bool = False
    """True when another process held the board's dispatch lock: this tick did
    no DB writes; the lock holder is making progress on the same board."""
    memory_pressure: Optional[str] = None
    """Memory pressure that restricted this tick: ``"critical"`` (no new
    workers), ``"elevated"`` (at most one), ``None`` (no restriction).
    Reclaim/promotion bookkeeping still ran; deferred tasks stay queued."""
    admission_hold: Optional[str] = None
    """The host gateway cannot admit Kanban workers right now, so this tick claimed and
    spawned nothing: ``"update_paused"`` (an update owns the install) or ``"draining"``
    (a drain request is active). Reclaim bookkeeping still ran; the same work claims on a
    later tick once the owner is ready. Spawning into these states can only spend a
    pre-payload crash on an admission the owner already refuses, and a live claim keeps
    the zero-worker census above zero, starving a checked restart
    (INC-ONEUP-UPDATE-PAUSED-20261202)."""
    capacity_hold: Optional[CapacityHold] = None
    """The tick was bounded by a concurrency cap that was already full. ``None``
    when no cap bound it, which is the alert-biased default: an unreadable cap
    must keep the stuck warning rather than be read as "at capacity, all well".
    Carries the running/cap numbers and every slot holder with its measured
    liveness, so ``describe_suppression`` can name the cause instead of
    advising a profile-health hunt over live workers (t_568f2370)."""


def describe_suppression(results: Iterable[Optional[DispatchResult]]) -> str:
    """One line naming why the tick(s) held ready work back, or ``""``.

    ``active_pr=1, recent_success=2, rate_limited=1, skipped_locked=1,
    memory_pressure=critical`` — the respawn-guard reasons counted per task
    plus the tick-level holds. Feeds the "dispatcher stuck" warnings of the
    CLI daemon and the embedded gateway dispatcher, which otherwise report a
    bare zero-spawn count while ``hermes kanban tail`` is the only place the
    guard reason is written (#111910).

    A full slot set is a reason too, and the commonest one: ``at_capacity=host
    cap reached (8/8) holders: t_x pid 123 alive hb 12s, t_y pid 456 DEAD`` and
    ``per_profile_capped=alice@4`` say which bound held the tick and who is
    standing in it, measured rather than inferred (t_568f2370).
    """
    counts: dict[str, int] = {}
    pressure: Optional[str] = None
    hold: Optional[str] = None
    capacity: Optional[CapacityHold] = None
    lanes: dict[str, int] = {}
    for res in results:
        if res is None:
            continue
        for _task_id, reason in res.respawn_guarded:
            counts[reason] = counts.get(reason, 0) + 1
        if res.rate_limited:
            counts["rate_limited"] = counts.get("rate_limited", 0) + len(res.rate_limited)
        if res.harness_interrupted:
            counts["harness_interrupted"] = counts.get(
                "harness_interrupted", 0) + len(res.harness_interrupted)
        if res.skipped_locked:
            counts["skipped_locked"] = counts.get("skipped_locked", 0) + 1
        for _task_id, lane_name, current in res.skipped_per_profile_capped:
            lanes[lane_name or "?"] = max(lanes.get(lane_name or "?", 0), int(current))
        if res.memory_pressure:
            pressure = res.memory_pressure
        if res.admission_hold:
            hold = res.admission_hold
        if res.capacity_hold is not None:
            capacity = res.capacity_hold
    parts = [f"{k}={v}" for k, v in sorted(counts.items())]
    if pressure:
        parts.append(f"memory_pressure={pressure}")
    if hold:
        parts.append(f"admission_hold={hold}")
    if capacity is not None:
        parts.append(f"at_capacity={capacity.render()}")
    if lanes:
        parts.append("per_profile_capped=" + ",".join(
            f"{name}@{running}" for name, running in sorted(lanes.items())))
    return ", ".join(parts)


def capacity_verdict(results: Iterable[Optional[DispatchResult]]) -> tuple[bool, str]:
    """``(benign, line)`` for a tick that claimed nothing: was it full slots?

    ``line`` is the rendered capacity hold (``""`` when no cap bounded the tick),
    and ``benign`` says every named holder MEASURED alive with nothing else
    holding the tick back. Alert-biased by construction: no capacity hold, no
    enumerable holders, an UNCHECKED probe, or memory pressure in play all keep
    the caller on the stuck-warning path. Dead holders still page — and the
    ``line`` names them, which is the whole point (t_568f2370).
    """
    capacity: Optional[CapacityHold] = None
    pressured = False
    for res in results:
        if res is None:
            continue
        if res.capacity_hold is not None:
            capacity = res.capacity_hold
        if res.memory_pressure:
            pressured = True
    if capacity is None:
        return (False, "")
    return (capacity.holders_all_alive and not pressured, capacity.render())


# Bounded registry of recently-reaped worker exits, filled by the reap loop in
# ``dispatch_once`` and read by ``detect_crashed_workers`` to classify a dead-pid
# task. Entry: ``pid -> (raw_wait_status, reaped_at_epoch)``; raw status kept so
# both WIFEXITED/WEXITSTATUS and WIFSIGNALED can be consulted. Trimmed by age
# plus a total size cap. Process-local by nature (``waitpid`` only reaps our own
# children): a per-tick ``hermes kanban dispatch`` process finds it empty, so
# ``_classify_dead_worker_exit`` falls back to the exit trailer the worker
# leaves in its own log (``KANBAN_WORKER_EXIT_TRAILER``).
_RECENT_WORKER_EXIT_TTL_SECONDS = 600
_RECENT_WORKER_EXITS_MAX = 4096
_recent_worker_exits: dict[int, tuple[int, float]] = {}

# Windows has no ``waitpid(-1)``: a child's exit code is only recoverable
# through a live handle, so ``_default_spawn`` parks each worker's ``Popen``
# here (Windows only) and ``reap_worker_zombies`` polls it. Entry: ``pid -> Popen``.
_live_worker_procs: dict[int, subprocess.Popen] = {}


def _wait_status_from_returncode(returncode: int) -> int:
    """Encode a ``Popen.returncode`` in the wait-status layout the registry stores."""
    return (int(returncode) & 0xFF) << 8


def _record_worker_exit(pid: int, raw_status: int) -> None:
    """Record a reaped child's exit status; duplicate pids overwrite (latest wins)."""
    if not pid or pid <= 0:
        return
    now = time.time()
    _recent_worker_exits[int(pid)] = (int(raw_status), now)
    if len(_recent_worker_exits) > _RECENT_WORKER_EXITS_MAX // 2:
        cutoff = now - _RECENT_WORKER_EXIT_TTL_SECONDS
        for _pid in [p for p, (_s, t) in _recent_worker_exits.items() if t < cutoff]:
            _recent_worker_exits.pop(_pid, None)
    if len(_recent_worker_exits) > _RECENT_WORKER_EXITS_MAX:
        # Drop oldest half.
        ordered = sorted(_recent_worker_exits.items(), key=lambda kv: kv[1][1])
        for _pid, _ in ordered[: len(ordered) // 2]:
            _recent_worker_exits.pop(_pid, None)


def _classify_worker_exit(pid: int) -> tuple[str, Optional[int]]:
    """``(kind, code)`` for a reaped worker PID: ``clean_exit`` (rc 0 while
    still ``running`` = protocol violation), ``rate_limited``
    (``KANBAN_RATE_LIMIT_EXIT_CODE``, never counts as a failure),
    ``nonzero_exit``, ``signaled`` (``code`` is the signal), ``unknown`` (pid
    not in the reap registry; ``code`` None)."""
    entry = _recent_worker_exits.get(int(pid))
    if entry is None:
        return ("unknown", None)
    raw, _ = entry
    # Bit-level POSIX wait-status decode instead of os.WIFEXITED/WEXITSTATUS/
    # WIFSIGNALED/WTERMSIG: those helpers do not exist on Windows, where the
    # registry is fed by reap_worker_zombies' Popen poll. Low 7 bits = signal
    # (0 = normal exit, 0x7F = stopped), bits 8-15 = exit code.
    raw = int(raw)
    signal_number = raw & 0x7F
    if signal_number == 0:
        return _exit_code_kind((raw >> 8) & 0xFF)
    if signal_number != 0x7F:
        return ("signaled", signal_number)
    return ("unknown", None)


def _exit_code_kind(code: int) -> tuple[str, int]:
    """``(kind, code)`` for a worker's exit code, however it was observed."""
    if code == 0:
        return ("clean_exit", 0)
    if code == _kb.KANBAN_RATE_LIMIT_EXIT_CODE:
        return ("rate_limited", code)
    if code == _kb.KANBAN_CONTENT_POLICY_EXIT_CODE:
        return ("content_policy_blocked", code)
    if code == _kb.KANBAN_TERMINAL_PROVIDER_EXIT_CODE:
        return ("terminal_provider", code)
    return ("nonzero_exit", code)


_EXIT_TRAILER_RE = re.compile(
    r"^" + re.escape(KANBAN_WORKER_EXIT_TRAILER) + r"(\d+)\s*$", re.MULTILINE,
)


def _worker_log_exit_code(task_id: str, board: Optional[str] = None) -> Optional[int]:
    """Exit code from the trailer the worker CLI wrote to its own log; None when absent.

    The durable twin of ``_recent_worker_exits``: written by the worker itself
    (``hermes_cli.quiet_single_query.exit_single_query``), so it is there whether
    or not the process running this sweep ever reaped the worker. Last trailer
    wins — the log is append-mode across re-runs.
    """
    try:
        raw = _kb.read_worker_log(task_id, tail_bytes=4000, board=board)
    except Exception:
        return None
    matches = _EXIT_TRAILER_RE.findall(raw or "")
    return int(matches[-1]) if matches else None


def reap_worker_zombies() -> list[int]:
    """Reap exited workers without blocking; returns reaped PIDs. POSIX reaps
    every child via ``waitpid(-1)``; Windows polls the ``Popen`` handles
    parked by ``_default_spawn`` (the only way to learn a child's exit code
    there), so the rate-limit sentinel exit is classified on both hosts."""
    reaped: list[int] = []
    if _kb._IS_WINDOWS:
        for pid, proc in list(_live_worker_procs.items()):
            returncode = proc.poll()
            if returncode is None:
                continue
            _record_worker_exit(pid, _wait_status_from_returncode(returncode))
            _live_worker_procs.pop(pid, None)
            reaped.append(pid)
        return reaped
    try:
        while True:
            try:
                pid, status = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                break
            if pid == 0:
                break
            _record_worker_exit(pid, status)
            reaped.append(pid)
    except Exception:
        pass
    return reaped


def _pid_alive(pid: Optional[int]) -> bool:
    """Return True if ``pid`` is still running on this host.

    Uses ``gateway.status._pid_exists`` (OpenProcess on Windows, ``os.kill(pid, 0)``
    on POSIX). **DO NOT** call ``os.kill(pid, 0)`` directly on Windows — there
    ``sig=0`` is ``CTRL_C_EVENT`` broadcast to the console group, potentially
    killing unrelated processes.

    Zombies (exited, not yet reaped) still pass the existence check, so a
    worker would look "alive" forever between exit and reap. Linux: peek at
    ``/proc/<pid>/status`` and treat ``State: Z`` as dead; macOS: ask ``ps``
    for the BSD ``stat`` field and treat ``Z`` as dead.
    """
    if not pid or pid <= 0:
        return False
    from gateway.status import _pid_exists
    if not _pid_exists(int(pid)):
        return False
    if sys.platform == "linux":
        try:
            with open(f"/proc/{int(pid)}/status", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("State:"):
                        # "State:\tZ (zombie)" → dead
                        if "Z" in line.split(":", 1)[1]:
                            return False
                        break
        except (FileNotFoundError, PermissionError, OSError):
            # proc entry gone → already reaped; treat as dead.
            pass
    elif sys.platform == "darwin":
        try:
            proc = subprocess.run(
                ["ps", "-o", "stat=", "-p", str(int(pid))],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True, encoding='utf-8', errors='replace',
                timeout=1,
                check=False,
            )
            if proc.returncode != 0:
                return False
            if "Z" in (proc.stdout or "").strip():
                return False
        except (OSError, subprocess.SubprocessError, TimeoutError):
            # If the secondary probe fails, keep the kill(0) answer.
            pass
    return True


# ``worker_started_at`` value for a spawn whose fingerprint could not be captured. Distinct from the
# NULL legacy row (pre-fingerprint spawn): such a worker is held (its claim is never released beside
# the live PID) but NEVER signalled — missing process identity is refusal, not permission (#99558).
UNVERIFIED_WORKER_FINGERPRINT = "unverified"


def _process_fingerprint(pid: int) -> Optional[str]:
    """Restart-stable identity of a live process: ``"<instantiation epoch>|<start time>"``. The start
    time alone (``/proc/<pid>/stat`` field 22 on Linux) is clock ticks since THIS boot, so a row that
    survives a reboot could match an unrelated process with the same PID and the same tick value;
    ``gateway.drain_control.current_instantiation_epoch`` (``boot_id`` + PID-1 start) changes on every
    reboot / container recreate, so the composed value never survives one. ``None`` when unreadable."""
    from gateway.drain_control import current_instantiation_epoch
    from gateway.status import get_process_start_time
    start = get_process_start_time(int(pid))
    if start is None:
        return None
    return f"{current_instantiation_epoch()}|{start}"


def _worker_alive(pid: Optional[int], started_at) -> bool:
    """True when ``pid`` is live AND is still the worker we spawned. ``started_at`` is the fingerprint
    recorded by ``_set_worker_pid``; after a reboot (or any PID recycle) an unrelated process can own
    the number, so bare existence is never enough to extend a claim or to signal. A legacy row without
    a fingerprint keeps the existence answer: killing it is the pre-fingerprint behaviour and the row is
    rewritten with a fingerprint on its next spawn. An UNVERIFIED spawn also keeps the existence answer
    (a claim is never released beside a possibly-live worker) but ``_terminate_reclaimed_worker``
    refuses to signal it."""
    if not _kb._pid_alive(pid):
        return False
    if started_at == UNVERIFIED_WORKER_FINGERPRINT:
        return True
    return not _pid_recycled(pid, started_at)


def _pid_recycled(pid: Optional[int], started_at) -> bool:
    """True when a live ``pid`` is NOT the process fingerprinted at spawn (or the fingerprint can no
    longer be read). Signalling it would hit a stranger. ``None`` fingerprint = legacy row, never
    recycled; the UNVERIFIED marker is always foreign. An integer fingerprint (rows written before the
    boot witness was added) compares the start time only."""
    if started_at is None or not pid:
        return False
    if started_at == UNVERIFIED_WORKER_FINGERPRINT:
        return True
    if isinstance(started_at, str) and "|" in started_at:
        return _process_fingerprint(int(pid)) != started_at
    from gateway.status import _start_times_agree, get_process_start_time
    current = get_process_start_time(int(pid))
    if current is None:
        return True
    try:
        return not _start_times_agree(current, started_at)
    except (TypeError, ValueError):
        return True


def _kill_fn(signal_fn) -> Optional[Callable[[int, int], None]]:
    """``signal_fn`` test hook, else ``os.kill`` when the platform has one."""
    if signal_fn is not None:
        return signal_fn
    return os.kill if hasattr(os, "kill") else None


def _poll_worker_exit(pid: int, started_at: Optional[int] = None) -> bool:
    """Poll ~5 s (10 x 0.5 s) for ``pid`` to die; True once it is gone."""
    for _ in range(10):
        if not _worker_alive(pid, started_at):
            return True
        time.sleep(0.5)
    return False


def _sigkill(kill, pid: int) -> bool:
    """Best-effort SIGKILL; True when the signal was delivered."""
    try:
        # signal.SIGKILL doesn't exist on Windows; SIGTERM maps to TerminateProcess.
        kill(int(pid), getattr(signal, "SIGKILL", signal.SIGTERM))
        return True
    except (ProcessLookupError, OSError):
        return False


def _terminate_reclaimed_worker(
    pid: Optional[int],
    claim_lock: Optional[str],
    *,
    signal_fn=None,
    started_at=None,
) -> dict[str, Any]:
    """Best-effort host-local worker termination for reclaim paths. ``started_at`` is the spawn-time
    fingerprint: when the live process no longer matches it, the PID was recycled and nothing is
    signalled — the worker is gone, which is what the reclaim wanted (``terminated`` = True). An
    UNVERIFIED spawn (fingerprint capture failed) that is still live is never signalled either, but
    it is reported as surviving (``signal_refused``) so the reclaim holds the claim instead of
    spawning a duplicate beside it."""
    info: dict[str, Any] = {
        "prev_pid": int(pid) if pid else None,
        "host_local": False,
        "termination_attempted": False,
        "terminated": False,
        "sigkill": False,
    }
    if not pid or pid <= 0 or not claim_lock:
        return info
    if not str(claim_lock).startswith(_kb._host_prefix()):
        return info
    info["host_local"] = True
    if _kb.is_session_claim(claim_lock):
        # A SESSION claim's worker_pid is the session's host process (gateway
        # / CLI chat), not a worker this reclaim spawned (t_3ac9eb79).
        # Signalling it would kill every other session the host multiplexes,
        # so nothing is ever killed here. Reaching this branch already means
        # the release loop found the owner dead OR the 1 h heartbeat backstop
        # fired (a live owner with a fresh heartbeat was EXTENDED, not
        # terminated, upstream) — so the reclaim proceeds: ``terminated``
        # reports whether the owner is gone for the audit payload, and
        # ``session_owner`` keeps ``_worker_survived_termination`` from
        # deferring on a host process that was never ours to kill.
        info["terminated"] = not _kb._pid_alive(pid)
        info["session_owner"] = True
        return info

    kill = _kill_fn(signal_fn)
    if kill is None:
        return info
    if started_at == UNVERIFIED_WORKER_FINGERPRINT:
        # Never signal by bare number: a dead PID is "gone" (reclaim proceeds), a live one is held.
        info["signal_refused"] = True
        info["terminated"] = not _kb._pid_alive(pid)
        return info
    if _kb._pid_alive(pid) and _pid_recycled(pid, started_at):
        info["terminated"] = True
        info["pid_recycled"] = True
        return info

    info["termination_attempted"] = True
    try:
        kill(int(pid), signal.SIGTERM)
    except OSError:
        # Already gone = successful termination (Windows reports an absent pid as a bare OSError, not
        # ProcessLookupError). Leaving terminated=False would make the reclaim defer forever.
        info["terminated"] = not _worker_alive(pid, started_at)
        return info

    if _poll_worker_exit(pid, started_at):
        info["terminated"] = True
        return info
    if _worker_alive(pid, started_at):
        if not _sigkill(kill, pid):
            return info
        info["sigkill"] = True
    info["terminated"] = not _worker_alive(pid, started_at)
    return info


def reap_terminal_workers(conn: sqlite3.Connection, *, signal_fn=None) -> list[str]:
    """End host-local workers that outlived their run (issue #111791) — a worker
    that called ``kanban_complete`` and then hung keeps its ``state.db`` sidecar
    fds open and no ``running``-only sweep can see it once ``tasks.worker_pid`` is
    cleared. Keys on the closed ``task_runs`` row's retained pid + spawn
    fingerprint: a legacy row (NULL fingerprint) or a recycled PID is never
    signalled; a pid that is simply gone just has its evidence cleared. A run
    that ended less than ``TERMINAL_WORKER_REAP_GRACE_SECONDS`` ago is left
    alone so a worker still finalising after its own transition is not killed.
    One row's failure (signal, /proc probe) is logged and skips only that row.
    Returns the task ids whose worker was terminated."""
    rows = conn.execute(
        "SELECT id, task_id, worker_pid, worker_started_at, claim_lock FROM task_runs "
        "WHERE ended_at IS NOT NULL AND ended_at <= ? "
        "AND worker_pid IS NOT NULL AND worker_started_at IS NOT NULL",
        (int(time.time()) - TERMINAL_WORKER_REAP_GRACE_SECONDS,),
    ).fetchall()
    host_prefix = _kb._host_prefix()
    reaped: list[str] = []
    for row in rows:
        try:
            _reap_terminal_worker_row(conn, row, host_prefix, signal_fn, reaped)
        except Exception:
            _kb._log.debug(
                "kanban dispatch: terminal worker reap failed for run %s (task %s)",
                row["id"], row["task_id"], exc_info=True,
            )
    return reaped


def _terminate_bound_worker_sessions(
    conn, task_id: str, fences, *, run_id: Optional[int], reason: str,
) -> list[dict[str, Any]]:
    """Close the reclaimed-session window and name what was closed (t_96759dd4).

    ``fence_lost_worker`` contains a run's owned terminals and closes its fence
    but never signals the session process itself, so a reclaimed session could
    keep thinking for minutes with no execution surface (terminal fence closed)
    and no accepted board transition (run guard). Called only after the loss path
    decided the run is finished; the module re-checks the durable fence receipt per
    incarnation before signalling anything, so an unresolved fence is never
    touched here. Returns the notable rows (a session that was still alive) and
    appends one ``reclaimed_worker_session_terminated`` event naming
    session id / run id / successor run id for each.
    """
    from tools.worker_terminal_fence import terminate_bound_worker_sessions

    # The run id is already known from the event history that produced each
    # identity, so carry it explicitly: a session that never wrote its fence
    # receipt (crashed, or pre-registration) is still named by run instead of
    # surfacing as an anonymous pid.
    annotated: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for (rid, identity, fence) in fences:
        if isinstance(identity, dict) and identity.get("run_id") is None and type(rid) is int:
            identity = {**identity, "run_id": rid}
        annotated.append((identity, fence))
    rows = terminate_bound_worker_sessions(annotated, reason=reason)
    notable = [row for row in rows if row.get("outcome") not in {"already_dead", "skipped"}]
    if not notable:
        return rows
    # ``current_run_id`` at this instant IS the successor for a card a new run has
    # already taken; for a card still held by the reclaimed run it names the run
    # that continues to own it. It is legitimately NULL for ``kanban_respawn``:
    # ``_orphan_spawn_gate`` runs before the successor is claimed, so no successor
    # run id exists yet at the teardown instant (t_9967a377; do not reorder the
    # gate to fill it). ``terminal_worker_reap`` normally names the successor.
    try:
        successor = _kb._current_run_id(conn, task_id)
    except Exception:  # health: allow BLE001 -- naming context must never change the termination outcome
        successor = None
    with _kb.write_txn(conn):
        _kb._append_event(
            conn, task_id, "reclaimed_worker_session_terminated",
            {"reason": reason, "reclaimed_run_id": run_id, "successor_run_id": successor,
             "sessions": notable},
            run_id=run_id,
        )
    _kb._log.info(
        "kanban dispatch: reclaimed worker sessions terminated on task %s: %s",
        task_id, ", ".join(
            f"pid={row.get('pid')} session={row.get('session_id') or 'unknown'} "
            f"run={row.get('run_id') or run_id} outcome={row.get('outcome')}"
            for row in notable
        ),
    )
    return rows


def _reap_terminal_worker_row(conn, row, host_prefix: str, signal_fn, reaped: list[str]) -> None:
    pid, fingerprint = int(row["worker_pid"]), row["worker_started_at"]
    if pid == os.getpid() or not str(row["claim_lock"] or "").startswith(host_prefix):
        return
    if fingerprint == UNVERIFIED_WORKER_FINGERPRINT and _kb._pid_alive(pid):
        return  # unproven identity: never signalled; its evidence is cleared once the pid is gone
    # A managed run's terminal children belong to its run-scoped bound
    # interpreter, not this dispatcher-spawned submitter PID.
    _fences, blocked = _fence_bound_worker_incarnations(
        conn, row["task_id"], run_ids={int(row["id"])}, reason="terminal_worker_reap",
    )
    if blocked:
        return
    from hermes_cli.kanban_db_jobs import settle_jobs
    settle_jobs(conn, row["task_id"], _fences, reason="terminal_worker_reap")
    alive = _worker_alive(pid, fingerprint)
    termination = None
    if alive:
        termination = _terminate_reclaimed_worker(
            pid, row["claim_lock"], signal_fn=signal_fn, started_at=fingerprint)
        if not termination["terminated"]:
            return  # still alive: try again next tick
    # The run is finished and its fence is durably closed: any still-live bound
    # session of it is a zombie by construction (no terminal surface, no accepted
    # board transition), so end it here instead of letting it degrade for minutes.
    _terminate_bound_worker_sessions(
        conn, row["task_id"], _fences, run_id=int(row["id"]), reason="terminal_worker_reap",
    )
    with _kb.write_txn(conn):
        conn.execute(
            "UPDATE task_runs SET worker_pid = NULL, worker_started_at = NULL "
            "WHERE id = ? AND worker_pid = ? AND worker_started_at = ?",
            (row["id"], pid, fingerprint),
        )
        if alive:
            _kb._append_event(
                conn, row["task_id"], "terminal_worker_reaped",
                {"pid": pid, "worker_started_at": fingerprint, **termination}, run_id=row["id"],
            )
    if alive:
        reaped.append(row["task_id"])


def _worker_survived_termination(termination: dict) -> bool:
    """True when we tried to kill our own host-local worker and it is still alive.

    Reclaiming then would release the claim and spawn a second worker while the
    first still runs — the duplication loop. Only host-local workers we actually
    signalled count; a non-local lock or no-op attempt (no ``os.kill``) must fall
    through to the normal release path since we cannot manage that worker anyway.
    """
    return bool(
        termination.get("host_local")
        and (termination.get("termination_attempted") or termination.get("signal_refused"))
        and not termination.get("terminated")
    )


def _defer_reclaim_for_live_worker(
    conn: sqlite3.Connection,
    task_id: str,
    claim_lock: Optional[str],
    now: int,
    termination: dict,
    *,
    reason: str,
) -> None:
    """Hold a claim whose worker survived termination instead of releasing it.

    Extends ``claim_expires`` by ``RECLAIM_DEFER_GRACE_SECONDS`` so the task
    stays ``running`` (no duplicate spawn) and records ``reclaim_deferred``.
    The next tick retries the kill; not spawning a duplicate is what lets the
    throttled worker finally die.
    """
    grace = now + _kb.RECLAIM_DEFER_GRACE_SECONDS
    with _kb.write_txn(conn):
        cur = conn.execute(
            "UPDATE tasks SET claim_expires = ? "
            "WHERE id = ? AND status = 'running' AND claim_lock IS ?",
            (grace, task_id, claim_lock),
        )
        if cur.rowcount != 1:
            return
        run_id = _kb._current_run_id(conn, task_id)
        if run_id is not None:
            conn.execute("UPDATE task_runs SET claim_expires = ? WHERE id = ?", (grace, run_id))
        payload = {"reason": reason, "claim_lock": claim_lock, "claim_expires_now": grace}
        payload.update(termination)
        _kb._append_event(conn, task_id, "reclaim_deferred", payload, run_id=run_id)


def heartbeat_worker(
    conn: sqlite3.Connection,
    task_id: str,
    *,
    note: Optional[str] = None,
    expected_run_id: Optional[int] = None,
    progress: Optional[dict] = None,
) -> bool:
    """Record a ``heartbeat`` event + touch ``last_heartbeat_at``.

    ``progress`` (``api_calls`` completed, current ``activity``) separates "alive" from
    "getting somewhere": a worker queued on a saturated model beats every minute with
    ``api_calls`` standing still. Evidence only; no reclaim path acts on it.

    Liveness signal orthogonal to the PID check: a worker whose forked child
    (train loop, crawl) is stuck can still have a live Python process.
    Returns False if the task is not running or its claim expired.
    """
    now = int(time.time())
    with _kb.write_txn(conn):
        sql = "UPDATE tasks SET last_heartbeat_at = ? WHERE id = ? AND status = 'running'"
        params: tuple = (now, task_id)
        if expected_run_id is not None:
            sql += " AND current_run_id = ?"
            params += (int(expected_run_id),)
        cur = conn.execute(sql, params)
        if cur.rowcount != 1:
            return False
        run_id = (
            int(expected_run_id)
            if expected_run_id is not None
            else _kb._current_run_id(conn, task_id)
        )
        if run_id is not None:
            conn.execute("UPDATE task_runs SET last_heartbeat_at = ? WHERE id = ?", (now, run_id))
        _kb._append_event(
            conn, task_id, "heartbeat",
            {**({"note": note} if note else {}), **({"progress": progress} if progress else {})} or None,
            run_id=run_id,
        )
    return True


def _last_run_progress(conn: sqlite3.Connection, task_id: str) -> Optional[dict]:
    """The newest heartbeat ``progress`` of the task's CURRENT run, or None."""
    row = conn.execute(
        "SELECT e.payload FROM task_events e JOIN tasks t ON t.current_run_id = e.run_id "
        "WHERE t.id = ? AND e.task_id = t.id AND e.kind = 'heartbeat' "
        "AND e.payload LIKE '%\"progress\"%' ORDER BY e.id DESC LIMIT 1",
        (task_id,),
    ).fetchone()
    progress = _kb._json_dict(row["payload"]).get("progress") if row else None
    return progress if isinstance(progress, dict) else None


def note_loop_suspect(
    conn: sqlite3.Connection, task_id: str, *, run_id: int, tool_name: str,
    target_digest: str, args_preview: str, streak: int,
) -> bool:
    """Record a ``loop_suspect`` event for a worker repeating one call target.

    t_6529b244 Gap 2: heartbeats prove a worker is BUSY; this names what it is busy
    with when the same (tool, args) target runs tens of times ACROSS turns — activity
    that is not progress (run1754 re-scanned the same announce outputs for 4 h while
    every liveness check passed and the per-turn guardrail stayed silent because its
    counters reset every turn). Board-visible evidence the dispatcher, gate reviewers,
    and leg-watch lanes can consume; the notifier treats unknown kinds as silent, so
    this never pages anyone by itself.

    Deduped by a per-(run, target) ladder: the first note lands, further notes only at
    >= 4x the previously recorded streak — a four-hour loop costs a handful of rows,
    not one per repeat. Returns False when the run is no longer current or the note
    deduped.
    """
    with _kb.write_txn(conn):
        task_row = conn.execute(
            "SELECT status, current_run_id FROM tasks WHERE id = ?", (task_id,)
        ).fetchone()
        if task_row is None or task_row[0] != "running" or (task_row[1] or 0) != int(run_id):
            return False
        last_streak = 0
        for ev_row in conn.execute(
            "SELECT payload FROM task_events "
            "WHERE task_id = ? AND kind = 'loop_suspect' AND run_id = ?",
            (task_id, int(run_id)),
        ):
            payload = ev_row[0]
            if not payload:
                continue
            try:
                data = json.loads(payload)
            except Exception:
                continue
            if not isinstance(data, dict) or data.get("target_digest") != target_digest:
                continue
            try:
                last_streak = max(last_streak, int(data.get("streak") or 0))
            except Exception:
                continue
        if last_streak and int(streak) < last_streak * 4:
            return False
        _kb._append_event(
            conn, task_id, "loop_suspect",
            {
                "tool": tool_name,
                "target": args_preview,
                "target_digest": target_digest,
                "streak": int(streak),
            },
            run_id=int(run_id),
        )
    return True


def enforce_max_runtime(conn: sqlite3.Connection, *, signal_fn=None) -> list[str]:
    """Terminate workers whose per-task ``max_runtime_seconds`` has elapsed.

    SIGTERM, short grace, then SIGKILL. Emits ``timed_out`` and restores the
    task's source phase so the next tick re-spawns the same kind of worker —
    unless this overrun reaches the overrun limit (``kanban_db_deadline``, apart
    from the crash budget), which blocks the card in the SAME transaction: no
    reader can see a ``timed_out`` that still promises a retry. Host-local
    only (same reasoning as ``detect_crashed_workers``). ``signal_fn`` is a test
    hook. SESSION claims (``claim_lock`` containing ``:session:``) are released
    and booked with NO signal at all: their ``worker_pid`` is the session's host
    process (gateway / CLI chat), not a worker this enforcer spawned — killing
    it would take the whole gateway down (t_3e31d272).
    """
    timed_out: list[str] = []
    now = int(time.time())
    host_prefix = _kb._host_prefix()

    rows = conn.execute(
        "SELECT t.id, t.worker_pid, t.worker_started_at, "
        "       COALESCE(r.started_at, t.started_at) AS active_started_at, "
        "       t.max_runtime_seconds, t.max_retries, t.current_run_id, t.claim_lock "
        "FROM tasks t "
        "LEFT JOIN task_runs r ON r.id = t.current_run_id "
        "WHERE t.status = 'running' AND t.max_runtime_seconds IS NOT NULL "
        "  AND COALESCE(r.started_at, t.started_at) IS NOT NULL "
        "  AND t.worker_pid IS NOT NULL"
    ).fetchall()
    from hermes_cli.kanban_db_deadline import overrun_limit, overrun_streak, unfinished_work
    from hermes_cli.kanban_owner_recovery import owner_reclaim_blocked, owner_reclaim_blocked_after_kill
    for row in rows:
        if owner_reclaim_blocked(conn, row["id"]):
            continue
        lock = row["claim_lock"] or ""
        if not lock.startswith(host_prefix):
            continue
        # Runtime is per attempt: ``tasks.started_at`` records the FIRST start,
        # so retries must be measured from the active task_runs row.
        elapsed = now - (_kb._to_epoch(row["active_started_at"]) or now)  # unreadable clock: never kill
        limit = int(row["max_runtime_seconds"])
        if elapsed < limit:
            continue

        pid = int(row["worker_pid"])
        tid = row["id"]
        started_at = _kb._row_get(row, "worker_started_at")
        # A SESSION claim's worker_pid is the session's host process (gateway /
        # CLI chat), never a worker this enforcer spawned (t_3ac9eb79). Never
        # signal it (t_3e31d272): same rule as _terminate_reclaimed_worker's
        # session branch. The bookkeeping below still releases the claim and
        # books ``timed_out`` with no signal at all — a late completion from the
        # surviving session is fenced by the stale-lock refusal, and a dead
        # owner is reclaimed without a hand laid on the pid.
        session_owner = _kb.is_session_claim(lock)
        if (not session_owner and started_at == UNVERIFIED_WORKER_FINGERPRINT
                and _kb._pid_alive(pid)):
            # Fingerprint capture failed at spawn: we cannot prove this live PID is our worker, so
            # it is neither signalled nor released beside (duplicate). It is reclaimed once it exits.
            _kb._log.warning("kanban: task %s worker pid %s exceeded max runtime but has no verified "
                             "identity; not signalled", tid, pid)
            continue
        # SIGTERM then SIGKILL after 5 s grace; workers wanting a cleaner
        # shutdown install their own SIGTERM handler. A recycled PID (fingerprint
        # mismatch) is never signalled: the worker is already gone.
        killed = False
        kill = _kill_fn(signal_fn)
        if (not session_owner and kill is not None
                and not (_kb._pid_alive(pid) and _pid_recycled(pid, started_at))):
            with contextlib.suppress(ProcessLookupError, OSError):
                kill(pid, signal.SIGTERM)
            # Short polling wait — no time.sleep on the write txn.
            _poll_worker_exit(pid, started_at)
            if _worker_alive(pid, started_at):
                killed = _sigkill(kill, pid)

        # Read before the write lock: it opens the worker's own session store.
        progress = _last_run_progress(conn, tid)
        saved = unfinished_work(
            conn, tid, row["current_run_id"], elapsed=int(elapsed), limit=limit, progress=progress,
        ) if row["current_run_id"] else None
        with _kb.write_txn(conn):
            # Again under the write lock, after the kill wait: an interpreter that bound
            # meanwhile is invisible to the pid/claim CAS below. ``signalled=True`` for every row
            # here: they are host-local by the filter above, so the bound pid is ours to judge.
            # Not ``killed``: that is SIGKILL only, and a worker that dies on SIGTERM (the normal
            # case) then reads as an owner in flight and is misbooked ``crashed`` next tick.
            if owner_reclaim_blocked_after_kill(conn, tid, signalled=True):
                continue
            retry_status = _kb._retry_status_for_run(conn, tid)
            overruns = overrun_streak(conn, tid) + 1
            allowed, limit_source = overrun_limit(row["max_retries"])
            gave_up = overruns >= allowed
            cause = {"cause": "no_model_reply"} if saved and saved.no_model_reply else {}
            error = (f"elapsed {int(elapsed)}s > limit {limit}s (runtime overrun {overruns} of {allowed}"
                     + ("; no model reply finished" if cause else "") + ")")
            cur = conn.execute(
                "UPDATE tasks SET status = ?, claim_lock = NULL, "
                "claim_expires = NULL, worker_pid = NULL, worker_started_at = NULL, "
                "last_heartbeat_at = NULL, last_failure_error = ? "
                "WHERE id = ? AND status = 'running' "
                "  AND worker_pid = ? AND claim_lock IS ?",
                ("blocked" if gave_up else retry_status, error, tid, pid, row["claim_lock"]),
            )
            if cur.rowcount != 1:
                continue
            # ``retry_status`` is the phase to resume in, also after a give-up.
            common = {"pid": pid, "sigkill": killed, "retry_status": retry_status, **cause}
            payload = {
                **common,
                "elapsed_seconds": int(elapsed),
                "limit_seconds": limit,
                "will_retry": not gave_up,
                "overruns": overruns,
                "overrun_limit": allowed,
                **({"last_progress": progress} if progress else {}),
            }
            run_id = _kb._end_run(
                conn, tid, outcome="timed_out", status="timed_out",
                summary=saved.summary if saved else None, error=error, metadata=payload,
            )
            _kb._append_event(conn, tid, "timed_out", payload, run_id=run_id)
            if gave_up:
                _kb._append_event(conn, tid, "gave_up", {
                    **common, "failures": overruns, "effective_limit": allowed,
                    "limit_source": limit_source, "error": error, "trigger_outcome": "timed_out",
                })
            timed_out.append(tid)
    return timed_out


# A running task with no heartbeat for this long is inactive regardless of
# ``dispatch_stale_timeout_seconds`` (spec: ">4h started + no commits in 1h").
_STALE_HEARTBEAT_GAP_SECONDS = 3600


def detect_stale_running(
    conn: sqlite3.Connection,
    *,
    stale_timeout_seconds: int = 0,
    signal_fn=None,
) -> list[str]:
    """Reclaim ``running`` tasks with no heartbeat progress; returns their ids.

    Stale = running longer than ``stale_timeout_seconds`` (active run's
    ``started_at``, else ``tasks.started_at``) AND ``last_heartbeat_at`` NULL or
    older than ``_STALE_HEARTBEAT_GAP_SECONDS``. Task returns to its source
    phase, run closes ``outcome='stale'``, a live host-local worker is killed.
    ``0`` disables the check; ``signal_fn`` is a test hook. Deliberately NOT
    counted via ``_record_task_failure``: an absent heartbeat is not a worker
    failure, and counting it would let long-running tasks trip the breaker.
    """
    if stale_timeout_seconds <= 0:
        return []

    now = int(time.time())
    reclaimed: list[str] = []

    rows = conn.execute(
        "SELECT t.id, t.worker_pid, t.worker_started_at, t.last_heartbeat_at, t.claim_lock, "
        "       COALESCE(r.started_at, t.started_at) AS active_started_at "
        "FROM tasks t "
        "LEFT JOIN task_runs r ON r.id = t.current_run_id "
        "WHERE t.status = 'running'"
    ).fetchall()

    from hermes_cli.kanban_owner_recovery import owner_reclaim_blocked, owner_reclaim_blocked_after_kill
    for row in rows:
        if owner_reclaim_blocked(conn, row["id"]):
            continue
        if row["active_started_at"] is None:
            continue
        elapsed = now - (_kb._to_epoch(row["active_started_at"]) or now)  # unreadable clock: never reclaim
        if elapsed < stale_timeout_seconds:
            continue

        last_hb = _kb._to_epoch(row["last_heartbeat_at"])
        hb_age = (now - last_hb) if last_hb is not None else None
        if hb_age is not None and hb_age < _STALE_HEARTBEAT_GAP_SECONDS:
            continue

        pid = row["worker_pid"]
        tid = row["id"]
        lock = row["claim_lock"] or ""

        termination = _kb._terminate_reclaimed_worker(
            pid, lock, signal_fn=signal_fn, started_at=_kb._row_get(row, "worker_started_at"))

        # Never release a claim while our own worker is still alive: that would
        # spawn a duplicate beside it. Hold the claim and retry next tick.
        if _worker_survived_termination(termination):
            _defer_reclaim_for_live_worker(
                conn, tid, lock, now, termination,
                reason="heartbeat_stale_worker_alive",
            )
            continue

        with _kb.write_txn(conn):
            # Again under the write lock, after the termination wait (see enforce_max_runtime).
            if owner_reclaim_blocked_after_kill(conn, tid, signalled=bool(termination.get("termination_attempted"))):
                continue
            retry_status = _kb._retry_status_for_run(conn, tid)
            cur = conn.execute(
                "UPDATE tasks SET status = ?, claim_lock = NULL, "
                "claim_expires = NULL, worker_pid = NULL, worker_started_at = NULL, "
                "last_heartbeat_at = NULL "
                "WHERE id = ? AND status = 'running' "
                "  AND claim_lock IS ?",
                (retry_status, tid, row["claim_lock"]),
            )
            if cur.rowcount != 1:
                continue

            payload = {
                "elapsed_seconds": int(elapsed),
                "last_heartbeat_at": _kb._opt_int(last_hb),
                "heartbeat_age_seconds": _kb._opt_int(hb_age),
                "timeout_seconds": stale_timeout_seconds,
                "pid": int(pid) if pid else None,
                "retry_status": retry_status,
            }
            payload.update(termination)

            run_id = _kb._end_run(
                conn, tid,
                outcome="stale", status="stale",
                error=(
                    f"no heartbeat for {int(hb_age)}s "
                    if hb_age is not None
                    else "no heartbeat ever"
                ) + f" after {int(elapsed)}s running",
                metadata=payload,
            )
            _kb._append_event(conn, tid, "stale", payload, run_id=run_id)
            reclaimed.append(tid)

    return reclaimed


def reconcile_orphaned_running(conn: sqlite3.Connection) -> list[str]:
    """Requeue ``running`` cards with broken claim bookkeeping; returns their ids.

    A task ``running`` with NULL ``claim_lock``/``claim_expires`` (crash
    mid-claim, manual SQL, DB restore) is a zombie forever: ``release_stale_claims``
    needs ``claim_expires``, ``detect_crashed_workers`` needs a host-local lock +
    pid, ``detect_stale_running`` is off by default. Orphans go back to ``ready``
    with a comment, leaked run closed, ``reconciled`` event; a row with a live
    host-local PID is deferred so no duplicate spawns beside it.
    """
    now = int(time.time())
    reconciled: list[str] = []
    rows = conn.execute(
        "SELECT id, claim_lock, claim_expires, worker_pid, worker_started_at FROM tasks "
        "WHERE status = 'running' "
        "  AND (claim_lock IS NULL OR claim_expires IS NULL)"
    ).fetchall()
    from hermes_cli.kanban_owner_recovery import owner_reclaim_blocked
    for row in rows:
        if owner_reclaim_blocked(conn, row["id"]):
            continue
        tid = row["id"]
        pid = row["worker_pid"]
        if pid and _worker_alive(pid, _kb._row_get(row, "worker_started_at")):
            # Never requeue beside a live process. Retry next tick.
            _kb._log.debug(
                "kanban reconcile: task %s has broken claim bookkeeping but "
                "pid %s is alive on this host — deferring", tid, pid,
            )
            continue
        with _kb.write_txn(conn):
            if owner_reclaim_blocked(conn, tid):
                continue
            cur = conn.execute(
                "UPDATE tasks SET status = 'ready', claim_lock = NULL, "
                "claim_expires = NULL, worker_pid = NULL, worker_started_at = NULL, "
                "last_heartbeat_at = NULL "
                "WHERE id = ? AND status = 'running' "
                "  AND claim_lock IS ? AND claim_expires IS ?",
                (tid, row["claim_lock"], row["claim_expires"]),
            )
            if cur.rowcount != 1:
                continue
            payload = {
                "reason": "orphaned_running",
                "claim_lock": row["claim_lock"],
                "claim_expires": _kb._to_epoch(row["claim_expires"]),
                "worker_pid": int(pid) if pid else None,
                "now": now,
            }
            run_id = _kb._end_run(
                conn, tid,
                outcome="reclaimed", status="reclaimed",
                error="orphaned running card (broken claim bookkeeping)",
                metadata=payload,
            )
            _kb._insert_comment(
                conn, tid, "dispatcher",
                "reconciliation: card was 'running' with no valid claim "
                "(dead/gone worker) — requeued to ready",
                now,
            )
            _kb._append_event(conn, tid, "reconciled", payload, run_id=run_id)
            reconciled.append(tid)
        _kb._log.info(
            "kanban reconcile: requeued orphaned running task %s "
            "(claim_lock=%r, worker_pid=%r)", tid, row["claim_lock"], pid,
        )
    return reconciled


def _error_fingerprint(error_text: str) -> str:
    """Normalize an error message (strip PIDs, timestamps) so same-root-cause errors group."""
    fp = re.sub(r'\bpid \d+\b', 'pid N', error_text[:80])
    fp = re.sub(r'\b\d{10,}\b', '<TS>', fp)
    return fp.lower().strip()


# ~96% of "clean exit without a terminal tool call" tasks complete on a later
# run, so a protocol violation gets a bounded retry before the breaker trips.
# The budget is a violation-only STREAK (``_protocol_violation_streak``),
# independent of ``consecutive_failures``: other failure kinds neither consume
# nor extend it. Per-task ``max_retries`` overrides it.
_PROTOCOL_VIOLATION_FAILURE_LIMIT = 3

# Closed runs to walk when counting the streak; it trips at a handful anyway.
_PROTOCOL_VIOLATION_SCAN_LIMIT = 50


def _protocol_violation_streak(conn: sqlite3.Connection, task_id: str) -> int:
    """Count the task's trailing run of clean-exit protocol violations.

    Walks closed runs newest-first (including the one ``detect_crashed_workers``
    just closed). ``rate_limited`` runs are neutral and skipped (a quota wall
    says nothing about the task); any other closed run breaks the streak, so
    the budget counts ONLY protocol violations. Violations are recognized by the
    ``protocol_violation`` run-metadata marker, with the error text as fallback
    for runs recorded before the marker existed.
    """
    streak = 0
    rows = conn.execute(
        "SELECT outcome, error, metadata FROM task_runs "
        "WHERE task_id = ? AND ended_at IS NOT NULL "
        "ORDER BY id DESC LIMIT ?",
        (task_id, _PROTOCOL_VIOLATION_SCAN_LIMIT),
    ).fetchall()
    for row in rows:
        outcome = row["outcome"] or ""
        if outcome == "rate_limited":
            continue
        head = (row["error"] or "").partition(WORKER_OUTPUT_SEP)[0]  # never the worker's own words
        if outcome == "crashed" and (
                _kb._json_dict(row["metadata"]).get("protocol_violation") or "protocol violation" in head):
            streak += 1
            continue
        break
    return streak


WORKER_OUTPUT_SEP = " Worker's last output: "  # dead-worker error text: our words, then the worker's
_PROTOCOL_VIOLATION_ERROR = (
    # Worker subprocess returned 0 but its task is still ``running`` in the DB — it exited without calling
    # ``kanban_complete`` / ``kanban_block`` / ``kanban_request_review``. Overwhelmingly the work itself succeeded and only the
    # paperwork was skipped, so a retry usually completes; the corrective sentence below is surfaced to the
    # retry worker via the prior-attempt error in ``build_worker_context`` (guidance approach from #61817).
    # Keep this short: ``_record_task_failure`` caps the stored error at 500 chars and the worker's own
    # last output (``_worker_final_output``, up to 400 chars) is appended after it — a longer preamble
    # truncates away the worker's explanation, which is the part the board and the retry worker need.
    "worker exited cleanly (rc=0) without kanban_complete, kanban_block "
    "or kanban_request_review — protocol violation. "
    "If the prior run already did the work, verify it and "
    "report it via kanban_complete (or kanban_request_review); "
    "a run without a terminal kanban call counts as failed no "
    "matter what it did."
)


# Rich panel/rule chrome around the rendered response, and the CLI's own preamble lines.
_LOG_CHROME = re.compile(r"[─━═╭╮╰╯│┃┌┐└┘]+|☤\s*Hermes")


def _exit_summary_marker() -> str:
    """The CLI exit-summary header (``cli_session_mixin.show_exit_summary``), in the active language."""
    from agent.i18n import t
    return t("cli.session.exit_resume_hint")


def _log_noise_prefixes() -> tuple[str, ...]:
    from agent.i18n import t
    return ("session_id:", "Query:", t("cli.chat.initializing_agent"))


def _worker_final_output(task_id: str, board: Optional[str] = None) -> str:
    """Best-effort read of a dead worker's last printed text, for the board diagnostic.

    A ``chat -q`` worker's stdout/stderr are redirected to its per-task log
    (``_default_spawn``), so when it exits without a terminal board call the
    reason is usually sitting there: the model's own explanation of why it could
    not comply (#88603), or the rendered provider error (#46593). The reap used to
    discard it in favour of a canned message on every retry. Trims the CLI exit
    summary, rule lines and the ``session_id:`` trailer; returns "" (never raises)
    on a missing/empty log.

    ``board`` must come from the dispatching tick: ambient current-board resolution
    is wrong for every board but the one the dispatcher thread happens to call
    "current", so the log would silently not be found.
    """
    try:
        raw = _kb.read_worker_log(task_id, tail_bytes=4000, board=board)
    except Exception:
        return ""
    if not raw:
        return ""
    raw = _EXIT_TRAILER_RE.sub("", raw)
    cut = raw.rfind(_exit_summary_marker())
    if cut != -1:
        raw = raw[:cut]
    lines = []
    for ln in raw.splitlines():
        ln = _LOG_CHROME.sub("", ln).strip()
        if ln and not ln.startswith(_log_noise_prefixes()):
            lines.append(ln)
    return " ".join(lines)[-400:]


@dataclass
class _DeadWorker:
    """How ``detect_crashed_workers`` should book one dead worker."""

    kind: str
    code: Optional[int]
    error_text: str
    event_kind: str
    event_payload: dict
    protocol_violation: bool = False
    rate_limited: bool = False
    content_policy_blocked: bool = False
    """Provider rejected this exact context; retrying the whole card unchanged is terminal."""
    terminal_provider: bool = False
    """``KANBAN_TERMINAL_PROVIDER_EXIT_CODE``: the provider rejected the worker's
    credential/model — trips the breaker on this first occurrence."""
    harness_interrupted: bool = False
    """The worker died because the HARNESS interrupted it — its bound gateway was
    draining/restarting (systemd stop, update handoff, owner death) while the
    payload was still valid. Booked like ``rate_limited``: requeued with the
    failure budget untouched, so a maintenance restart can never spend a card's
    retries into ``gave_up`` (2026-12-17 22:17: one raw gateway stop killed 8
    bound workers and tripped 5 cards at limit 1). Set by the reclaim loop from
    the owner's ``worker_lost`` drain record or the worker's refusal trailer —
    never from a payload-level class, and payload classes win when both appear."""

    @property
    def run_outcome(self) -> str:
        # A rate-limited requeue is recorded as ``rate_limited`` so board history
        # doesn't show a phantom crash for a quota wall.
        if self.rate_limited:
            return "rate_limited"
        if self.content_policy_blocked:
            return "content_policy_blocked"
        if self.harness_interrupted:
            return "harness_interrupted"
        return "crashed"


def _classify_dead_worker(
    pid: int, claimer: Optional[str], exit_code=None, *, task_id: Optional[str] = None,
    board: Optional[str] = None, conn: Optional[sqlite3.Connection] = None, no_fallback: bool = False,
) -> _DeadWorker:
    """Map a dead worker's reaped exit status to its reclaim bookkeeping.

    A clean exit or a crash carries the worker's own last output (``worker_output``
    in the event payload, appended to the error text) so the board and the retry
    worker see WHY instead of a bare label; a rate-limited requeue attaches only
    ``quota_resets_at`` so the respawn guard can hold until the window reopens.

    ``no_fallback`` is the card's pin mark: on such a card a quota/credit refusal is
    booked terminal by design (``gateway.session_kanban._card_exit_code``), so the
    copy must not claim only a credential/model break — see ``_classify_dead_worker_exit``.
    """
    dead = _classify_dead_worker_exit(pid, claimer, exit_code, task_id=task_id, board=board,
                                      no_fallback=no_fallback)
    if task_id and not dead.rate_limited:
        worker_output = _worker_final_output(task_id, board=board)
        if worker_output:
            dead.error_text += f"{WORKER_OUTPUT_SEP}{worker_output!r}"
            dead.event_payload["worker_output"] = worker_output
    elif task_id and dead.rate_limited:
        _record_rate_limit_reset(conn, task_id, dead, board=board)
    return dead


def _classify_dead_worker_exit(
    pid: int,
    claimer: Optional[str],
    exit_code=None,
    *,
    task_id: Optional[str] = None,
    board: Optional[str] = None,
    no_fallback: bool = False,
) -> _DeadWorker:
    """Exit status -> reclaim bookkeeping, before the worker's own words are folded in.

    ``exit_code`` is the authority's exact-run result for a managed worker (a child of the
    profile owner, never of this dispatcher, so it cannot be reaped here). Otherwise the reap
    registry only knows children of THIS process; a per-tick dispatcher reads the exit trailer
    the worker left in its log instead, so the same death gets the same booking (protocol
    violation / rate-limit requeue / crash) as under the gateway-embedded dispatcher. A worker
    that never reached its exit epilogue (killed, OOM) leaves no trailer and stays a plain crash.
    """
    kind, code = _classify_worker_exit(pid)
    if exit_code is not None:
        kind, code = _exit_code_kind(int(exit_code))
    elif kind == "unknown" and task_id:
        logged = _worker_log_exit_code(task_id, board=board)
        if logged is not None:
            kind, code = _exit_code_kind(logged)
    if kind == "clean_exit":
        # rc=0 while still ``running``: usually the work succeeded and only the
        # paperwork was skipped; the corrective sentence reaches the retry
        # worker via ``build_worker_context``.
        return _DeadWorker(
            kind, code, _PROTOCOL_VIOLATION_ERROR, "protocol_violation",
            # ``protocol_violation`` is the durable marker for
            # _protocol_violation_streak: _end_run copies this payload into the
            # run metadata.
            {"pid": pid, "claimer": claimer, "exit_code": code, "protocol_violation": True},
            protocol_violation=True,
        )
    if kind == "rate_limited":
        # Quota wall — NOT a task failure. Release to the source phase and do
        # NOT count a failure so a long quota window can't trip the breaker.
        return _DeadWorker(
            kind, code,
            f"pid {pid} exited rate-limited (quota wall) — requeued without counting a failure",
            "rate_limited",
            {"pid": pid, "claimer": claimer, "exit_code": code},
            rate_limited=True,
        )
    if kind == "content_policy_blocked":
        return _DeadWorker(
            kind, code,
            f"pid {pid} exited on a provider content policy block (exit {code}): "
            "retrying the unchanged card context is not permitted.",
            "content_policy_blocked",
            {
                "pid": pid,
                "claimer": claimer,
                "exit_kind": kind,
                "exit_code": code,
                "content_policy_blocked": True,
            },
            content_policy_blocked=True,
        )
    if kind == "terminal_provider":
        # The worker classified its own provider failure as unhealable (credential
        # revoked, model gone): every further spawn would hit the same wall, so
        # ``_account_crashes`` trips the breaker now instead of after ``failure_limit``.
        # On a ``no_fallback`` card exit 78 also carries the documented remap: a quota
        # or credit refusal on the pinned route is terminal there by design
        # (``gateway.session_kanban._card_exit_code``), so the copy must not assert a
        # credential/model break the provider's own words (worker output) may contradict.
        if no_fallback:
            return _DeadWorker(
                kind, code,
                f"pid {pid} exited on a terminal provider refusal (exit {code}): this card "
                "pins a route with no fallback, so a usage-limit refusal is terminal there too; "
                "the worker output says which — wait for the limit reset or fix the credential/"
                "pin, then unblock.",
                "crashed",
                {"pid": pid, "claimer": claimer, "exit_kind": kind, "exit_code": code,
                 "terminal_provider": True, "no_fallback": True},
                terminal_provider=True,
            )
        return _DeadWorker(
            kind, code,
            f"pid {pid} exited on a terminal provider error (exit {code}): the provider refused "
            "the model route (spent quota, credential or model) — fix or change the route, then unblock.",
            "crashed",
            {"pid": pid, "claimer": claimer, "exit_kind": kind, "exit_code": code, "terminal_provider": True},
            terminal_provider=True,
        )
    if kind == "nonzero_exit":
        error_text = f"pid {pid} exited with code {code}"
    elif kind == "signaled":
        error_text = f"pid {pid} killed by signal {code}"
    else:
        error_text = f"pid {pid} not alive"
    event_payload = {"pid": pid, "claimer": claimer}
    if code is not None and kind != "unknown":
        event_payload["exit_kind"] = kind
        event_payload["exit_code"] = code
    return _DeadWorker(kind, code, error_text, "crashed", event_payload)


@dataclass
class _CrashSweep:
    """Everything ``detect_crashed_workers`` collects inside its reclaim txn."""

    crashed: list[str] = field(default_factory=list)
    rate_limited: list[str] = field(default_factory=list)
    # Drain-killed workers: harness interruptions, booked like rate_limited —
    # requeued with the failure budget untouched.
    harness_interrupted: list[str] = field(default_factory=list)
    # ``(task_id, pid, claimer, dead_worker)``: charged by ``_account_crashes`` once the
    # whole tick is known (a systemic wave needs every fingerprint), still inside the txn.
    crash_details: list[tuple[str, int, str, _DeadWorker]] = field(default_factory=list)
    auto_blocked: list[str] = field(default_factory=list)
    # Worker-exit observer payloads, fired only after every reclaim/accounting
    # txn has committed.
    exited_hook_payloads: list[dict] = field(default_factory=list)


def _bound_worker_incarnations(
    conn: sqlite3.Connection, task_id: str, *, run_ids: Optional[set[int]] = None,
) -> list[tuple[int, dict[str, Any]]]:
    """Every fence-enabled managed interpreter bound to the selected runs.

    The submitter PID in ``task_runs`` is deliberately absent: terminal ownership
    is published by the immutable run-scoped ``worker_bound`` event. No history
    limit is safe; terminal receipts make already-resolved incarnations cheap.
    """
    rows = conn.execute(
        "SELECT run_id, payload FROM task_events "
        "WHERE task_id = ? AND kind = 'worker_bound' ORDER BY id",
        (task_id,),
    ).fetchall()
    result: list[tuple[int, dict[str, Any]]] = []
    seen: set[tuple[Any, ...]] = set()
    for row in rows:
        run_id = _kb._row_get(row, "run_id")
        if run_id is None or (run_ids is not None and int(run_id) not in run_ids):
            continue
        try:
            payload = json.loads(row["payload"])
        except (TypeError, ValueError):
            continue
        # Pre-fence workers never published terminal state, so they create no
        # safety obligation this protocol could resolve. Every v2 binding does.
        if not isinstance(payload, dict) or payload.get("fence_version") != 2:
            continue
        identity = {
            "pid": payload.get("pid"),
            "start_ticks": payload.get("start_ticks"),
            "boot_id": payload.get("boot_id"),
            "clock_ticks_per_second": payload.get("clock_ticks_per_second"),
        }
        key = tuple(identity.values())
        if key in seen:
            continue
        seen.add(key)
        result.append((int(run_id), identity))
    return result


def _fence_bound_worker_incarnations(
    conn: sqlite3.Connection, task_id: str, *, run_ids: Optional[set[int]] = None,
    reason: str,
) -> tuple[list[tuple[int, dict[str, Any], dict[str, Any]]], bool]:
    """Fence every selected binding; ``True`` means admission/reclaim must hold."""
    from tools import worker_terminal_fence

    results: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
    blocked = False
    for run_id, identity in _bound_worker_incarnations(conn, task_id, run_ids=run_ids):
        if (type(identity.get("pid")) is not int or type(identity.get("start_ticks")) is not int
                or not isinstance(identity.get("boot_id"), str)
                or type(identity.get("clock_ticks_per_second")) is not int):
            fence = {
                "error": "malformed run-scoped managed-worker fence identity",
                "fenced": [], "survivors": [], "preserved": [], "gone": 0, "files": [],
                "reason": reason,
            }
        else:
            fence = worker_terminal_fence.fence_lost_worker(
                identity["pid"], start_ticks=identity["start_ticks"],
                boot_id=identity["boot_id"],
                clock_ticks_per_second=identity["clock_ticks_per_second"], reason=reason,
            )
        results.append((run_id, identity, fence))
        blocked = blocked or bool(fence.get("survivors") or fence.get("error"))
    return results, blocked


# A proven-absent worker whose heartbeat is older than this is a *dead holder*:
# holding its claim buys nothing, because the independent spawn-time orphan gate
# (``_orphan_spawn_gate``) already refuses to admit a successor while any
# terminal orphan survives or the fence stays indeterminate.  Indefinite claim
# deferral for such a holder only froze the admission slot (84 consecutive
# ``reclaim_deferred`` ticks observed on a live board before this release).
_DEAD_HOLDER_RELEASE_HEARTBEAT_STALE_SECONDS = 60


def _fence_dead_worker_orphans(
    conn: sqlite3.Connection, *, board: Optional[str] = None,
) -> set[str]:
    """Fence terminal children before releasing a dead worker's claim.

    ``survivors`` or an indeterminate registry error holds the claim **only
    while the holder's heartbeat is still fresh** — this is the fail-closed
    complement to the primary process-group owner supervisor, not a claim lock
    for processes that no longer exist.  Once the bound worker is proven absent
    (this pass only reaches here after the crash-grace window) and its
    heartbeat is stale or missing, the claim is released on this same sweep;
    duplicate-writer safety for a *successor* is enforced independently at
    admission by ``_orphan_spawn_gate`` re-deriving the identical fence.
    """
    from hermes_cli.kanban_owner_recovery import owner_reclaim_blocked

    rows = conn.execute(
        "SELECT id, current_run_id, worker_pid, worker_started_at, claim_lock, started_at, "
        "last_heartbeat_at "
        "FROM tasks WHERE status = 'running' AND worker_pid IS NOT NULL"
    ).fetchall()
    host_prefix = _kb._host_prefix()
    now = int(time.time())
    deferred: set[str] = set()
    for row in rows:
        lock = row["claim_lock"] or ""
        if not lock.startswith(host_prefix):
            continue
        started_at = _kb._to_epoch(_kb._row_get(row, "started_at"))
        if started_at is not None and time.time() - started_at < _kb._resolve_crash_grace_seconds():
            continue
        if _worker_alive(row["worker_pid"], _kb._row_get(row, "worker_started_at")):
            continue
        if owner_reclaim_blocked(conn, row["id"], crash_sweep=True):
            continue
        run_ids = {int(row["current_run_id"])} if row["current_run_id"] is not None else set()
        fences, blocked = _fence_bound_worker_incarnations(
            conn, row["id"], run_ids=run_ids, reason="kanban_reclaim",
        )
        completed = [
            {"run_id": run_id, "worker_identity": identity, "fence": fence}
            for run_id, identity, fence in fences if fence.get("fenced")
        ]
        if completed:
            with _kb.write_txn(conn):
                run_id = _kb._current_run_id(conn, row["id"])
                _kb._append_event(
                    conn, row["id"], "orphan_scopes_fenced",
                    {"incarnations": completed}, run_id=run_id,
                )
        if blocked:
            heartbeat_at = _kb._to_epoch(_kb._row_get(row, "last_heartbeat_at"))
            heartbeat_fresh = (
                heartbeat_at is not None
                and now - heartbeat_at < _DEAD_HOLDER_RELEASE_HEARTBEAT_STALE_SECONDS
            )
            if heartbeat_fresh:
                # The process is gone but its heartbeat touched seconds ago
                # (identity race or an immediate re-claim): hold this one tick;
                # the heartbeat can only go stale, so this self-clears.
                deferred.add(row["id"])
                _defer_reclaim_for_live_worker(
                    conn, row["id"], row["claim_lock"], now,
                    {"orphan_fences": [item[2] for item in fences], "board": board},
                    reason="terminal orphans survived loss fence; heartbeat fresh",
                )
                continue
            # Dead holder: the process is proven absent and no heartbeat has
            # landed since the stale bound. Releasing the claim returns the
            # admission slot on this sweep instead of deferring forever; the
            # fence verdict (and its evidence) is recorded, and the successor
            # remains gated by ``_orphan_spawn_gate`` re-deriving it live.
            with _kb.write_txn(conn):
                _kb._append_event(
                    conn, row["id"], "orphan_fence_dead_release",
                    {
                        "reason": "dead holder claim released despite blocked orphan fence",
                        "orphan_fences": [item[2] for item in fences],
                        "board": board,
                    },
                    run_id=_kb._current_run_id(conn, row["id"]),
                )
    return deferred


def _orphan_spawn_gate(conn: sqlite3.Connection, task_id: str) -> Optional[str]:
    """Fence every recorded managed-worker incarnation before replacement admission."""
    fences, blocked = _fence_bound_worker_incarnations(conn, task_id, reason="kanban_respawn")
    if blocked:
        held = next((item for item in fences if item[2].get("survivors") or item[2].get("error")), None)
        pid = held[1].get("pid") if held else "unknown"
        return f"prior bound worker {pid} terminal fence unresolved; replacement spawn held"
    from hermes_cli.kanban_db_jobs import settle_jobs
    left = settle_jobs(conn, task_id, fences, reason="kanban_respawn")
    if left:
        return f"background processes {left} of a stopped run are still running; replacement spawn held"
    # Admission is about to hand this card to a successor run. Any bound session of
    # a superseded run whose fence just closed is the t_96759dd4 zombie: it has
    # already lost its terminal surface and can no longer make an accepted board
    # transition, so end it at the earliest safe instant rather than letting it
    # outlive the successor.
    _terminate_bound_worker_sessions(
        conn, task_id, fences,
        run_id=fences[-1][0] if fences else _kb._current_run_id(conn, task_id),
        reason="kanban_respawn",
    )
    return None


def _gateway_drain_kill(dead: _DeadWorker) -> bool:
    """True when this dead worker was killed by a gateway drain/restart, not by its payload.

    Two producer-side evidences qualify, both written by components that *know*
    they are draining (no guessing from generic exit codes — EOFError and 130 are
    ambiguous on their own):

    1. The owner's own ``worker_lost`` event carrying ``draining: true`` —
       recorded by ``gateway/session_kanban.record_worker_loss`` when the runner
       was draining at the moment it lost the worker (the EOFError class: the
       stdio link died under the drain).
    2. The worker client's refusal trailer — ``Kanban owner refused: ...
       Gateway draining: not_ready`` on stderr (the silent-owner class: the
       admission handshake was refused mid-drain and the owner died before it
       could record anything itself).

    Anything else stays on the honest crash path; a false negative costs one
    retry, a false positive must not be able to mask a real payload failure.
    """
    lost = dead.event_payload.get("worker_lost")
    if isinstance(lost, dict) and lost.get("draining"):
        return True
    text = dead.error_text or ""
    output = dead.event_payload.get("worker_output") or ""
    haystack = f"{text}\n{output}"
    return (
        "Gateway draining" in haystack
        and ("Kanban owner refused:" in haystack or "Kanban owner silent for" in haystack)
    )


def _reclaim_dead_workers(conn: sqlite3.Connection, board: Optional[str] = None) -> _CrashSweep:
    """Release every host-local ``running`` task whose worker PID is dead."""
    sweep = _CrashSweep()
    crash_events: dict[str, int] = {}
    deferred_by_orphan_fence = _fence_dead_worker_orphans(conn, board=board)
    with _kb.write_txn(conn):
        rows = conn.execute(
            "SELECT id, worker_pid, worker_started_at, claim_lock, started_at, assignee, no_fallback "
            "FROM tasks "
            "WHERE status = 'running' AND worker_pid IS NOT NULL"
        ).fetchall()
        host_prefix = _kb._host_prefix()
        from hermes_cli.kanban_owner_recovery import apply_attempt_note, managed_run_exit_code, owner_reclaim_blocked
        for row in rows:
            if row["id"] in deferred_by_orphan_fence:
                continue
            lock = row["claim_lock"] or ""
            if not lock.startswith(host_prefix):
                continue
            # Launch-window grace so a freshly-spawned worker isn't reclaimed
            # before its PID is visible on /proc.
            started_at = _kb._to_epoch(_kb._row_get(row, "started_at"))
            if started_at is not None and time.time() - started_at < _kb._resolve_crash_grace_seconds():
                continue
            if _worker_alive(row["worker_pid"], _kb._row_get(row, "worker_started_at")):
                continue
            # An ambiguous receipt holds the card while the attempt may still run; once nothing
            # can be executing it (a dead bound interpreter, or a run that never bound one): crash.
            if owner_reclaim_blocked(conn, row["id"], crash_sweep=True):
                continue

            pid = int(row["worker_pid"])
            # A managed run's authority-recorded exit (its bound interpreter's, under this claim).
            exit_code = managed_run_exit_code(conn, row["id"], pid, row["claim_lock"])
            dead = _classify_dead_worker(pid, row["claim_lock"], exit_code, task_id=row["id"], board=board,
                                         conn=conn, no_fallback=bool(_kb._row_get(row, "no_fallback") or 0))
            apply_attempt_note(conn, row["id"], pid, dead)
            # Harness-interruption class: the worker's bound gateway was draining
            # (restart/stop/update handoff) when it died, with the payload still
            # valid. Booked like rate_limited — requeued, failure budget untouched
            # (2026-12-17 22:17: one raw gateway stop killed 8 bound workers and
            # tripped 5 cards into gave_up at limit 1). Payload-level classes win
            # when both appear; a non-drain death keeps the crash booking.
            if not (dead.rate_limited or dead.terminal_provider
                    or dead.content_policy_blocked) and _gateway_drain_kill(dead):
                dead.harness_interrupted = True
                dead.event_kind = "harness_interrupted"
            retry_status = _kb._retry_status_for_run(conn, row["id"])
            dead.event_payload["retry_status"] = retry_status
            cur = conn.execute(
                "UPDATE tasks SET status = ?, claim_lock = NULL, "
                "claim_expires = NULL, worker_pid = NULL, worker_started_at = NULL "
                "WHERE id = ? AND status = 'running' "
                "  AND worker_pid = ? AND claim_lock IS ?",
                (retry_status, row["id"], pid, row["claim_lock"]),
            )
            if cur.rowcount != 1:
                continue
            run_id = _kb._end_run(
                conn, row["id"],
                outcome=dead.run_outcome, status=dead.run_outcome,
                error=dead.error_text,
                metadata=dict(dead.event_payload),
            )
            event_id = _kb._append_event(conn, row["id"], dead.event_kind, dead.event_payload, run_id=run_id)
            sweep.exited_hook_payloads.append({
                "task_id": row["id"],
                "assignee": row["assignee"],
                "run_id": run_id,
                "worker_pid": pid,
                "exit_kind": dead.kind,
                "exit_code": dead.code,
                "outcome": dead.run_outcome,
                "retry_status": retry_status,
            })
            if (dead.rate_limited or dead.protocol_violation
                    or dead.harness_interrupted):
                # Stamp last_failure_error WITHOUT touching ``consecutive_failures``
                # for the board UI and the retry worker (``check_respawn_guard``
                # judges a rate-limited run by its outcome, not this text); a
                # below-budget protocol violation never reaches
                # ``_record_task_failure``, which stamps this column otherwise.
                conn.execute(
                    "UPDATE tasks SET last_failure_error = ? WHERE id = ?",
                    (dead.error_text[:500], row["id"]),
                )
            if dead.rate_limited:
                sweep.rate_limited.append(row["id"])
            elif dead.harness_interrupted:
                # Booked like a quota wall: requeued above, failure budget
                # untouched, breaker not charged. The run already carries the
                # ``harness_interrupted`` outcome with the drain evidence.
                sweep.harness_interrupted.append(row["id"])
            else:
                sweep.crashed.append(row["id"])
                sweep.crash_details.append((row["id"], pid, row["claim_lock"], dead))
                crash_events[row["id"]] = event_id
        # Charge the breaker before this commits, so each event says whether a retry follows:
        # the notifier reads an event the moment it is visible.
        sweep.auto_blocked = _account_crashes(conn, sweep.crash_details)
        for task_id, _pid, _claimer, dead in sweep.crash_details:
            payload = {**dead.event_payload, "will_retry": task_id not in sweep.auto_blocked}
            conn.execute("UPDATE task_events SET payload = ? WHERE id = ?",
                         (_kb._json_or_null(payload), crash_events[task_id]))
    return sweep


def _account_crashes(conn: sqlite3.Connection, crash_details: list) -> list[str]:
    """Count each crash against the breaker; returns the task ids it tripped.

    Protocol violations get a BOUNDED violation-only budget independent of
    ``consecutive_failures`` (per-task ``max_retries`` takes precedence);
    systemic same-error crashes (>= 3 identical fingerprints this tick) and
    terminal provider errors (credential revoked, model gone — a retry cannot
    heal them) trip immediately.
    """
    auto_blocked: list[str] = []
    fp_counts: dict[str, int] = {}
    for _, _, _, dead in crash_details:
        fp = _error_fingerprint(dead.error_text)
        fp_counts[fp] = fp_counts.get(fp, 0) + 1
    for tid, pid, claimer, dead in crash_details:
        error_text = dead.error_text
        if dead.protocol_violation:
            streak = _protocol_violation_streak(conn, tid)
            trow = conn.execute("SELECT max_retries FROM tasks WHERE id = ?", (tid,)).fetchone()
            if trow is None:
                continue  # task deleted mid-loop
            task_override = _kb._row_get(trow, "max_retries")
            violation_limit = (
                int(task_override) if task_override is not None else _PROTOCOL_VIOLATION_FAILURE_LIMIT
            )
            if streak < violation_limit:
                # Below budget: already back at ``ready`` with the error stamped.
                # No ``_record_task_failure`` — must not consume the unified budget.
                continue
            # ``force_trip``: the decision (incl. per-task ``max_retries``) was
            # already made against the violation streak above.
            tripped = _record_task_failure(
                conn, tid,
                error=error_text,
                outcome="crashed",
                failure_limit=violation_limit,
                force_trip=True,
                release_claim=False,
                end_run=False,
                event_payload_extra={
                    "pid": pid,
                    "claimer": claimer,
                    "protocol_violations": streak,
                    "protocol_violation_limit": violation_limit,
                },
            )
        elif dead.content_policy_blocked:
            tripped = _record_task_failure(
                conn, tid,
                error=error_text,
                outcome="content_policy_blocked",
                force_trip=True,
                release_claim=False,
                end_run=False,
                event_payload_extra={
                    "pid": pid,
                    "claimer": claimer,
                    "content_policy_blocked": True,
                },
            )
        elif dead.terminal_provider:
            # A retry cannot heal a revoked credential or a missing model, so
            # the whole ``failure_limit`` budget would be spent on identical
            # failures. ``force_trip`` blocks now, sticky: ``recompute_ready``
            # must not auto-resume it before the operator fixes the provider.
            tripped = _record_task_failure(
                conn, tid,
                error=error_text,
                outcome="crashed",
                force_trip=True,
                release_claim=False,
                end_run=False,
                event_payload_extra={"pid": pid, "claimer": claimer, "terminal_provider": True},
            )
        else:
            is_systemic = fp_counts.get(_error_fingerprint(error_text), 0) >= 3
            extra = {"pid": pid, "claimer": claimer}
            if is_systemic:
                # Trips at 1, below any ``failure_limit``: hold it for an operator.
                extra["sticky"] = True
            tripped = _record_task_failure(
                conn, tid,
                error=error_text,
                outcome="crashed",
                failure_limit=1 if is_systemic else None,
                release_claim=False,
                end_run=False,
                event_payload_extra=extra,
            )
        if tripped:
            auto_blocked.append(tid)
    return auto_blocked


def detect_crashed_workers(conn: sqlite3.Connection, board: Optional[str] = None) -> list[str]:
    """Reclaim ``running`` tasks whose worker PID is no longer alive.

    Restores the source phase immediately (no waiting for the claim TTL), for
    tasks claimed by *this host* only — other hosts' PIDs are meaningless.
    Clean exit while ``running`` is a protocol violation with a bounded
    violation-only retry budget; ``KANBAN_RATE_LIMIT_EXIT_CODE`` is a quota
    wall, released WITHOUT counting a failure and surfaced via the
    ``_last_rate_limited`` attribute (the return stays crashed-only).
    """
    sweep = _reclaim_dead_workers(conn, board=board)
    # Side-channel attributes keep the public ``list[str]`` return stable;
    # ``dispatch_once`` reads them to populate ``DispatchResult``. Rate-limited
    # requeues did NOT count a failure and are NOT crashes.
    detect_crashed_workers._last_auto_blocked = sweep.auto_blocked  # type: ignore[attr-defined]
    detect_crashed_workers._last_rate_limited = sweep.rate_limited  # type: ignore[attr-defined]
    # Drain-killed workers: requeued WITHOUT counting a failure (harness-side
    # interruption, not a payload outcome). Neither crashed nor rate_limited.
    detect_crashed_workers._last_harness_interrupted = sweep.harness_interrupted  # type: ignore[attr-defined]
    # Fired only now, after the reclaim txn AND breaker accounting have
    # committed, so subscribers always observe fully durable board state.
    if sweep.exited_hook_payloads and _kb._kanban_observer_consumed("on_kanban_worker_exited"):
        _board = _kb.get_current_board()
        for hook_fields in sweep.exited_hook_payloads:
            hook_fields = dict(hook_fields)
            _kb._fire_kanban_lifecycle_hook(
                # Kanban worker-lifecycle, task-mutation, and dispatcher-tick observers (RFC #58548,
                # accepted as the design basis in the #64231 batch disposition; on_kanban_dispatch_tick is
                # the re-port of PR #56066). All five are observers only: return values are ignored, and
                # every fire site is fully best-effort, so a broken callback can never break dispatch or a
                # task mutation. Cost rule: every call site short-circuits on has_hook(), so when nothing
                # subscribes no payload is built and the hot paths (each dispatcher tick, each task write)
                # pay one dict probe. WHICH PROCESS: worker spawn/exit/stale-claim and the dispatch tick
                # fire in the DISPATCHER process (gateway-embedded dispatcher or ``hermes kanban
                # dispatch``); on_kanban_task_updated fires in whichever process committed the mutation
                # (CLI, worker, or the gateway-embedded dashboard API). Common kwargs (task-scoped hooks):
                # task_id: str, profile_name: str, board: str | None, assignee: str | None, run_id: int |
                # None. on_kanban_worker_spawned fires after ``spawn_fn`` returns AND the worker PID (when
                # one was reported) is durably persisted, per the RFC timing contract; like
                # kanban_task_claimed it runs inside the board's dispatch lock, so callbacks must stay fast.
                # Adds: worker_pid: int | None, workspace_path: str. Privacy: workspace_path is a filesystem
                # path and may reveal project layout or usernames.
                "on_kanban_worker_exited",
                hook_fields.pop("task_id"),
                board=_board,
                **hook_fields,
            )
    return sweep.crashed


def _record_task_failure(
    conn: sqlite3.Connection,
    task_id: str,
    error: str,
    *,
    outcome: str,
    failure_limit: int | None = None,
    force_trip: bool = False,
    release_claim: bool = False,
    end_run: bool = False,
    event_payload_extra: Optional[dict] = None,
    infrastructure: bool = False,
) -> bool:
    """Record a non-success outcome and maybe trip the circuit breaker; every
    non-success path funnels through here so ``consecutive_failures`` stays
    consistent. Returns True when the task was auto-blocked.

    ``release_claim=True, end_run=True``: spawn-failure path (task still
    running with an open run — restore source phase or ``blocked``, release
    claim, close run). Both False: timeout/crash path (caller already restored
    the phase and closed the run; only the counter moves, a trip flips to
    ``blocked`` + ``gave_up``). Threshold: per-task ``max_retries`` >
    ``failure_limit`` > ``DEFAULT_FAILURE_LIMIT``. ``force_trip`` trips
    unconditionally (caller applied its own bounded-retry policy).

    ``infrastructure=True``: the host refused the spawn (no restart-safe scope,
    #114720) — nothing about the card ran, so the run and event are recorded
    with ``infrastructure: true`` but ``consecutive_failures`` is left alone and
    the breaker never trips; the card stays retryable and
    :func:`check_respawn_guard` spaces the retries.
    """
    if failure_limit is None:
        failure_limit = DEFAULT_FAILURE_LIMIT
    error = error[:500]
    # Nested under the crash sweep, whose event must say whether this trips. No post-commit effects.
    with _kb.write_txn(conn, allow_nested=True):
        row = conn.execute(
            "SELECT consecutive_failures, status, max_retries, current_run_id "
            "FROM tasks WHERE id = ?", (task_id,),
        ).fetchone()
        if row is None:
            return False
        retry_status = (
            _kb._retry_status_for_run(conn, task_id, row["current_run_id"])
            if release_claim
            else ("review" if row["status"] == "review" else "ready")
        )
        failures = int(row["consecutive_failures"]) + (0 if infrastructure else 1)

        # Per-task override wins over caller-supplied and default thresholds.
        task_override = _kb._row_get(row, "max_retries")
        if task_override is not None:
            effective_limit, limit_source = int(task_override), "task"
        else:
            effective_limit, limit_source = int(failure_limit), "dispatcher"

        if infrastructure or not (force_trip or failures >= effective_limit):
            if release_claim:
                # Spawn path: restore the claimed source phase + clear claim.
                conn.execute(
                    "UPDATE tasks SET status = ?, claim_lock = NULL, "
                    "claim_expires = NULL, worker_pid = NULL, worker_started_at = NULL, "
                    "consecutive_failures = ?, last_failure_error = ? "
                    "WHERE id = ? AND status = 'running'",
                    (retry_status, failures, error, task_id),
                )
            else:
                conn.execute(
                    "UPDATE tasks SET consecutive_failures = ?, "
                    "last_failure_error = ? WHERE id = ?",
                    (failures, error, task_id),
                )
            # Timeout/crash path's caller already emitted its own event.
            if end_run:
                detail = {"failures": failures, "retry_status": retry_status}
                if infrastructure:
                    detail["infrastructure"] = True
                run_id = _kb._end_run(
                    conn, task_id, outcome=outcome, status=outcome, error=error, metadata=detail,
                )
                _kb._append_event(
                    conn, task_id, outcome, {"error": error, "will_retry": True, **detail}, run_id=run_id)
            return False

        # Spawn path (release_claim) is still running and also clears claim
        # state; the timeout/crash path already did.
        conn.execute(
            "UPDATE tasks SET status = 'blocked', "
            + ("claim_lock = NULL, claim_expires = NULL, worker_pid = NULL, worker_started_at = NULL, "
               if release_claim else "")
            + "consecutive_failures = ?, last_failure_error = ? "
            "WHERE id = ? AND status IN ('running', 'ready', 'review')",
            (failures, error, task_id),
        )
        payload = {
            "failures": failures,
            "effective_limit": effective_limit,
            "limit_source": limit_source,
            "error": error,
            "trigger_outcome": outcome,
            "retry_status": retry_status,
        }
        run_id = None
        if end_run:
            # Only the spawn path has an open run to close.
            run_id = _kb._end_run(
                conn, task_id, outcome="gave_up", status="gave_up", error=error,
                metadata={
                    "failures": failures,
                    "trigger_outcome": outcome,
                    "effective_limit": effective_limit,
                    "limit_source": limit_source,
                    "retry_status": retry_status,
                },
            )
        if force_trip:
            # The caller applied its own bounded policy, so the counter cannot
            # judge this block: ``recompute_ready`` holds it for an operator.
            payload["sticky"] = True
        if event_payload_extra:
            payload.update(event_payload_extra)
        _kb._append_event(conn, task_id, "gave_up", payload, run_id=run_id)
        return True


def _set_worker_pid(
    conn: sqlite3.Connection, task_id: str, pid: int, *,
    run_id=None, claim_lock=None, log_offset: Optional[int] = None,
) -> None:
    """Publish launcher PID, restart-stable fingerprint, and optional log offset on ``spawned``."""
    started_at = _process_fingerprint(int(pid)) or UNVERIFIED_WORKER_FINGERPRINT
    with _kb.write_txn(conn):
        if run_id is None:
            run_id = _kb._current_run_id(conn, task_id)
        cur = conn.execute(
            "UPDATE tasks SET worker_pid = ?, worker_started_at = ? WHERE id = ? AND status = 'running' "
            "AND current_run_id IS ? AND worker_pid IS NULL "
            "AND (? IS NULL OR claim_lock = ?)",
            (int(pid), started_at, task_id, run_id, claim_lock, claim_lock))
        if cur.rowcount:
            conn.execute("UPDATE task_runs SET worker_pid = ?, worker_started_at = ? WHERE id = ?",
                         (int(pid), started_at, run_id))
        payload = {"pid": int(pid), "started_at": started_at}
        if log_offset is not None:
            payload["log_offset"] = int(log_offset)
        _kb._append_event(conn, task_id, "spawned", payload, run_id=run_id)


def adopt_worker_pid(conn: sqlite3.Connection, task_id: str, run_id: int, pid: int, *, claim_lock: Optional[str] = None) -> bool:
    """Worker-side half of ``_set_worker_pid``: fill a missing pid on a live run, or return False if reclaimed."""
    sel = "SELECT status, current_run_id, worker_pid, claim_lock FROM tasks WHERE id = ?"
    def _live(r) -> bool:
        return (r is not None and r["status"] == "running" and r["current_run_id"] == int(run_id)
                and (claim_lock is None or r["claim_lock"] == claim_lock))
    row = conn.execute(sel, (task_id,)).fetchone()
    if not _live(row):
        return False
    host = _kb._host_prefix()
    if row["worker_pid"] is not None or not (row["claim_lock"] or "").startswith(host):
        return True
    started_at = _process_fingerprint(int(pid)) or UNVERIFIED_WORKER_FINGERPRINT
    with _kb.write_txn(conn):
        row = conn.execute(sel, (task_id,)).fetchone()
        if not _live(row):
            return False
        if row["worker_pid"] is None and (row["claim_lock"] or "").startswith(host):
            conn.execute("UPDATE tasks SET worker_pid = ?, worker_started_at = ? WHERE id = ?", (int(pid), started_at, task_id))
            conn.execute("UPDATE task_runs SET worker_pid = ?, worker_started_at = ? WHERE id = ?", (int(pid), started_at, int(run_id)))
            _kb._append_event(conn, task_id, "worker_registered", {"pid": int(pid), "started_at": started_at}, run_id=int(run_id))
    return True


def _clear_failure_counter(conn: sqlite3.Connection, task_id: str) -> None:
    """Reset the unified consecutive-failures counter.

    Called from ``complete_task`` on success. NOT called on spawn success: a
    spawn proves the worker could start, not that the run will succeed, so
    timeouts and crashes must accumulate across spawn boundaries.
    """
    with _kb.write_txn(conn):
        conn.execute(
            "UPDATE tasks SET consecutive_failures = 0, "
            "last_failure_error = NULL WHERE id = ?",
            (task_id,),
        )


def _profile_exists_fn() -> Optional[Callable[[str], bool]]:
    """``profile_exists_here``; ``None`` when unimportable and no allowlist is set (callers then trust the assignee).

    With ``kanban.dispatch_profiles`` set (#110995) the predicate also requires the
    assignee to be listed, fail-closed: a ``default`` card is only claimable by homes that
    opted in, and a set allowlist whose gate cannot be built claims nothing (#147531)."""
    try:
        from hermes_cli.profiles import normalize_profile_name
        from hermes_cli.profiles_run_elsewhere import profile_exists_here as profile_exists
    except Exception:
        if _dispatch_profile_allowlist(str) is None:
            return None
        _kb._log.warning("kanban: hermes_cli.profiles unimportable — claiming no cards", exc_info=True)
        return lambda _name: False
    allowlist = _dispatch_profile_allowlist(normalize_profile_name)
    if allowlist is None:
        return profile_exists

    def _gated(name: str) -> bool:
        try:
            canon = normalize_profile_name(name)
        except ValueError:
            return False
        return canon in allowlist and bool(profile_exists(name))

    return _gated


def _dispatch_profile_allowlist(normalize_profile_name) -> Optional[frozenset]:
    """Per-home claim allowlist ``kanban.dispatch_profiles`` (#110995).

    On a shared board (one ``kanban.db`` mounted across several Hermes homes),
    every home's ``profile_exists`` returns True for ``default`` — the root
    profile every home has — so a card assigned to ``default`` is claimable by
    every home's dispatcher. A home opts out of foreign claims by declaring
    which assignees it may claim::

        kanban:
          dispatch_profiles: ["sage", "researcher"]   # or "sage,researcher"

    Returns ``None`` only when the key is absent from the user config (upstream
    behavior: any existing profile is claimable). A present value is fail-closed:
    an empty list, ``null`` or a bare ``dispatch_profiles:`` claims nothing, and
    so does a non-mapping ``kanban`` section (a bare ``kanban:`` is absent) or an
    unreadable config (#113620, #147532) — the user layer is read without the
    ``DEFAULT_CONFIG`` merge, whose ``None`` placeholder fakes the key's presence.
    """
    try:
        from hermes_cli.config_effective import load_user_config_effective
        kanban = (load_user_config_effective(fail_closed=True) or {}).get("kanban")
        if kanban is not None and not isinstance(kanban, Mapping):
            raise TypeError(f"the `kanban` section is {type(kanban).__name__}, not a mapping")
    except Exception as exc:
        _kb._log.warning(
            "kanban: kanban.dispatch_profiles cannot be resolved (%s: %s) — this home claims no cards",
            type(exc).__name__, exc,
        )
        return frozenset()
    if not isinstance(kanban, dict) or "dispatch_profiles" not in kanban:
        return None
    raw = kanban["dispatch_profiles"]
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        _kb._log.warning(
            "kanban: kanban.dispatch_profiles is present but empty — this home "
            "claims no cards; omit the key to allow any existing profile"
        )
        return frozenset()
    names = [str(n) for n in raw] if isinstance(raw, (list, tuple)) else str(raw).split(",")
    allowed = set()
    for n in names:
        try:
            allowed.add(normalize_profile_name(n))
        except ValueError:
            continue
    return frozenset(allowed)


def dispatch_profile_allowlist_summary() -> str:
    """What this home may claim, for ``hermes kanban diagnostics`` (#113620): ``any``
    (key absent; also when profiles cannot import, as the gate then stays open too),
    the sorted allowed names, or ``none (fail-closed: ...)``, as `_profile_exists_fn`."""
    try:
        from hermes_cli.profiles import normalize_profile_name
    except Exception as exc:
        if _dispatch_profile_allowlist(str) is None:
            return "any"
        return f"none (fail-closed: profiles unavailable: {exc})"
    allowlist = _dispatch_profile_allowlist(normalize_profile_name)
    if allowlist is None:
        return "any"
    if allowlist:
        return ", ".join(sorted(allowlist))
    return ("none (fail-closed: kanban.dispatch_profiles is present but names no valid "
            "profile, or the config could not be read — omit the key to allow any)")


def _has_spawnable(conn: sqlite3.Connection, status: str) -> bool:
    rows = conn.execute(
        "SELECT DISTINCT assignee FROM tasks "
        "WHERE status = ? AND assignee IS NOT NULL AND claim_lock IS NULL",
        (status,),
    ).fetchall()
    if not rows:
        return False
    profile_exists = _profile_exists_fn()
    if profile_exists is None:
        # Can't introspect — assume spawnable, preserve legacy behavior.
        return True
    return any(profile_exists(row["assignee"]) for row in rows)


def has_spawnable_ready(conn: sqlite3.Connection) -> bool:
    """True iff a ready+assigned+unclaimed task maps to a real Hermes profile.

    Lets health telemetry tell "stuck" (``0 spawned`` with spawnable work) from
    "correctly idle" (only control-plane lanes waiting on ``claim_task``). Falls
    back to "any assigned" when profiles cannot import and no allowlist is set.
    """
    return _has_spawnable(conn, "ready")


def has_spawnable_review(conn: sqlite3.Connection) -> bool:
    """:func:`has_spawnable_ready` for the review column."""
    return _has_spawnable(conn, "review")


def review_dispatch_enabled() -> bool:
    """Whether review tasks dispatch automatically. Default true (Hermes ships
    ``sdlc-review``); operators disable it for human-only review boards.
    """
    try:
        from hermes_cli.config import load_config
        return bool((load_config() or {}).get("kanban", {}).get("review_dispatch", True))
    except Exception:
        return True


# Memory-aware dispatch guard: an uncapped board once OOM'd a 1 GiB host. Two
# safeguards — a memory-DERIVED default cap when none is configured
# (``resolve_max_in_progress``) and a live memory-PRESSURE guard inside the
# tick (``_memory_pressure_level``) because a static cap can't see other
# tenants. Both fail open: non-Linux / read error → no cap / "unknown".

# Assumed per-worker footprint for the derived cap; deliberately conservative
# so the cap errs toward fewer workers on small VMs.
MEMORY_GUARD_MB_PER_WORKER = 512

# Derived default bounds: never below 2 (smallest VM must still progress),
# never above 8 (more fan-out must be explicit in config).
DERIVED_MAX_IN_PROGRESS_FLOOR = 2
DERIVED_MAX_IN_PROGRESS_CEILING = 8


def _system_memory_sample() -> dict:
    """Best-effort system memory snapshot (KiB values), ``{}`` when unknown.

    Local import keeps ``kanban_db`` importable without the gateway package.
    Module-level indirection is also the test seam — conftest patches this to
    ``{}`` so results don't depend on the CI runner's live memory.
    """
    try:
        from gateway.lifecycle_ledger import sample_memory
        return sample_memory() or {}
    except Exception:
        return {}


def derive_default_max_in_progress(sample: Optional[Mapping[str, Any]] = None) -> Optional[int]:
    """Memory-derived default for ``kanban.max_in_progress`` when unset:
    ``clamp(MemTotal / MEMORY_GUARD_MB_PER_WORKER, FLOOR, CEILING)``. Returns
    ``None`` (no cap) when total memory is unknown, so macOS/Windows dev
    machines are unaffected.
    """
    if sample is None:
        sample = _system_memory_sample()
    total_kib = sample.get("mem_total_kib")
    if isinstance(total_kib, bool) or not isinstance(total_kib, int) or total_kib <= 0:
        return None
    workers = (total_kib // 1024) // MEMORY_GUARD_MB_PER_WORKER
    return max(DERIVED_MAX_IN_PROGRESS_FLOOR, min(workers, DERIVED_MAX_IN_PROGRESS_CEILING))


def resolve_max_in_progress(configured: Optional[int]) -> Optional[int]:
    """Effective global concurrency cap: explicit config wins, else the
    memory-derived default. All config-parsing callers route through this so
    both paths agree.
    """
    if configured is not None:
        return configured
    return derive_default_max_in_progress()


def _bus_kanban_section() -> Optional[dict]:
    """``kanban.*`` resolved for the shared board bus, or None when unresolvable.

    The dispatch caps (``max_in_progress``, ``max_in_progress_per_profile`` and its
    ``*_overrides``) are properties of the shared board and the host, not of the
    process that happens to run a tick. A profile-scoped caller (a bot terminal
    running ``hermes kanban …``, whose ``HERMES_HOME`` is its profile dir) must not
    resolve them from ITS profile config: t_4f08cced, 2026-12-28 08:37:28 — a
    one-shot ``hermes kanban --board default dispatch`` from the live worker's own
    profile saw ``max_in_progress_per_profile_overrides={}`` (the key exists only
    in the bus config), read the profile's uniform cap instead, and admitted a
    second live worker into the cap-1 lane the resident gateway tick was correctly
    holding.

    The bus root is the account-default Hermes root whenever the process home IS
    that root or a profile under it; any other explicit root (e.g. a staging home)
    stays authoritative for itself. Returns the bus config's kanban section
    (default-overlaid so unset keys behave as the merged reader's do), or None
    when the bus config does not exist or cannot be read/parsed.
    """
    try:
        import os
        from pathlib import Path

        from hermes_constants import account_default_hermes_home

        account_root = account_default_hermes_home()
        bus_root = account_root
        current_raw = os.environ.get("HERMES_HOME", "").strip()
        if current_raw:
            cur = Path(current_raw).expanduser()
            try:
                cur_r, acct_r = cur.resolve(), account_root.resolve()
                if cur_r != acct_r and (acct_r / "profiles").resolve() not in cur_r.parents:
                    bus_root = cur  # an unrelated explicit root (e.g. a staging home)
            except OSError:
                bus_root = cur
        cfg_path = bus_root / "config.yaml"
        if not cfg_path.is_file():
            return None
        text = cfg_path.read_text(encoding="utf-8")
        try:
            import hermes_yaml

            data = hermes_yaml.safe_load(text)
        except ImportError:
            import yaml

            data = yaml.safe_load(text)
        file_section = data.get("kanban") if isinstance(data, dict) else None
        if file_section is not None and not isinstance(file_section, dict):
            file_section = None
        try:
            from hermes_cli.config_defaults import DEFAULT_CONFIG

            merged = dict(DEFAULT_CONFIG.get("kanban") or {})
        except Exception:  # health: allow BLE001 -- defaults are a convenience, not a requirement
            merged = {}
        if file_section:
            merged.update(file_section)
        return merged
    except Exception:  # health: allow BLE001 -- an unreadable bus config falls back to the process config
        return None


def _kanban_config() -> dict:
    """The ``kanban`` section that governs dispatch on the shared board bus.

    A process running at the bus root (the gateway, a global-HOME dashboard) keeps
    the exact merged read it always had — unchanged bytes, unchanged semantics,
    including env expansion and managed scope. A process running *elsewhere* (a
    profile home, a per-run caller) resolves the caps from the bus config first
    (:func:`_bus_kanban_section`) and only falls back to its own merged config when
    the bus config is absent or unreadable — a profile must never dispatch a shared
    board with caps the shared dispatcher does not use (t_4f08cced).
    """
    try:
        from hermes_cli.config import load_config_readonly
        local_section = (load_config_readonly() or {}).get("kanban")
        local_section = local_section if isinstance(local_section, dict) else {}
    except Exception:  # health: allow BLE001 -- an unreadable config must not stop a dispatch tick
        local_section = {}
    try:
        from hermes_constants import account_default_hermes_home

        account_root = account_default_hermes_home()
        current_raw = os.environ.get("HERMES_HOME", "").strip()
        at_bus_root = True
        if current_raw:
            from pathlib import Path

            at_bus_root = Path(current_raw).expanduser().resolve() == account_root.resolve()
    except Exception:  # health: allow BLE001 -- cannot tell where we run -> behave as before
        at_bus_root = True
    if at_bus_root:
        return local_section
    bus_section = _bus_kanban_section()
    return bus_section if bus_section is not None else local_section


def resolve_dispatch_caps(max_spawn: Optional[int] = None) -> dict:
    """Configured ``dispatch_once`` caps (``None`` = uncapped) for every manual entry point (#143222)."""
    cfg = _kanban_config()  # explicit max_spawn (--max / ?max=) replaces kanban.max_spawn only
    if max_spawn is None and type(raw_spawn := cfg.get("max_spawn")) is int:
        max_spawn = raw_spawn  # 0 pauses spawning, as the gateway reads it; a bool is a typo, not a cap
    return {"max_spawn": max_spawn,
            "max_in_progress": resolve_max_in_progress(_positive_int(cfg.get("max_in_progress"), 0) or None),
            "max_in_progress_per_profile": _positive_int(cfg.get("max_in_progress_per_profile"), 0) or None,
            "default_assignee": a.strip() or None if isinstance(a := cfg.get("default_assignee"), str) else None}


def count_running_tasks(conn: sqlite3.Connection) -> int:
    """Number of tasks in ``status='running'``.

    Used by the multi-board sweep to count OTHER boards' workers against the
    host-level budget — the memory-derived cap bounds the machine, not the
    board. Fails open to 0 so a broken board doesn't brick dispatch on healthy ones.
    """
    try:
        return int(
            conn.execute(
                "SELECT COUNT(*) FROM tasks WHERE status = 'running'"
            ).fetchone()[0]
        )
    except Exception:
        return 0


def count_running_tasks_other_boards(board: Optional[str] = None) -> int:
    """Total ``running`` tasks across every board EXCEPT ``board``.

    Caps bound the HOST, but each board's tick only sees its own DB; without
    this a derived cap of N gets multiplied by the number of active boards.
    Boards are matched by resolved DB path, so ``HERMES_KANBAN_DB`` (pins every
    board to one file) yields 0. Fails open per board.
    """
    total = 0
    for other in _iter_other_board_conns(board):
        try:
            total += count_running_tasks(other)
        except Exception:
            continue
        finally:
            with contextlib.suppress(Exception):
                other.close()
    return total


def _iter_other_board_conns(board: Optional[str] = None):
    """Yield one open connection per live board EXCEPT ``board`` (caller closes each).

    The shared enumeration behind every cross-board host measurement: matched by
    resolved DB path so ``HERMES_KANBAN_DB`` (pins every board to one file)
    yields nothing, and fails open per board so one damaged store cannot blank
    the host census.
    """
    try:
        current_path = str(_kb.kanban_db_path(board=board).expanduser().resolve())
    except Exception:
        current_path = None
    try:
        boards = _kb.list_boards(include_archived=False)
    except Exception:
        return
    for meta in boards:
        slug = meta.get("slug") or _kb.DEFAULT_BOARD
        try:
            path = _kb.kanban_db_path(board=slug).expanduser()
            resolved = str(path.resolve())
            if current_path is not None and resolved == current_path:
                continue
            if not path.exists():
                continue
            yield _kbc.connect(board=slug)
        except Exception:
            continue


def ready_queue_backlog_cross_boards(
    conn: sqlite3.Connection, board: Optional[str] = None,
) -> tuple[Optional[int], Optional[int]]:
    """``(ready_depth, oldest_ready_age_seconds)`` summed across every board.

    A ``host`` or ``lane`` hold bounds work across ALL boards (their running
    census is summed the same way), so the queue such a hold blocks is also
    cross-board. Board-scoped depth alone printed "0 ready waiting" on 699
    consecutive capacity lines while 10+ cards waited on another board
    (t_2c3f46a3 leg e, 2026-12-18) — the cap and the queue it held were read
    from different stores, and a reader could not tell a frozen slot from an
    idle board. Fails open per foreign board, exactly like the running census.
    """
    depth, oldest = _ready_queue_backlog(conn)
    for other in _iter_other_board_conns(board):
        try:
            other_depth, other_oldest = _ready_queue_backlog(other)
        except Exception:
            continue
        finally:
            with contextlib.suppress(Exception):
                other.close()
        depth += other_depth
        if other_oldest is not None:
            oldest = other_oldest if oldest is None else min(oldest, other_oldest)
    return depth, oldest


def _slot_liveness(
    pid: Optional[int],
    worker_started_at: Any = None,
    claim_lock: Optional[str] = None,
) -> str:
    """Measured liveness of one slot holder — never an inference, and never a
    local answer about a remote process.

    ``no-pid`` is its own answer (a claim row with no worker is a different
    fault from a dead one). A claim issued by ANOTHER HOST is ``FOREIGN-HOST``:
    its pid means nothing here, and reading it with a local probe would call a
    stranger's recycled number "alive" and mute the warning this line exists to
    keep — the same host predicate ``_reclaim_dead_workers`` uses, so the page
    also says which reclaim leg cannot free the slot. A probe that could not
    run is ``UNCHECKED``: silence proves QUIET, not GONE, and a capacity line
    that guessed healthy would recreate the exact blind spot it replaced
    (t_568f2370).

    Liveness asks :func:`_worker_alive`, not bare pid existence: after a reboot
    or any PID recycle an unrelated process owns the number, and a holder whose
    pid got recycled is precisely the wedge that must still page.
    """
    if not pid:
        return LIVENESS_NO_PID
    if claim_lock:
        try:
            if not str(claim_lock).startswith(_kb._host_prefix()):
                return LIVENESS_FOREIGN
        except Exception:
            return LIVENESS_UNCHECKED
    try:
        return LIVENESS_ALIVE if _worker_alive(int(pid), worker_started_at) else LIVENESS_DEAD
    except Exception:
        return LIVENESS_UNCHECKED


def _holder_age_s(last_heartbeat_at: Any) -> Optional[int]:
    """Seconds since the row's own heartbeat, or ``None`` when it never had one."""
    if isinstance(last_heartbeat_at, (int, float)):
        return max(0, int(time.time() - last_heartbeat_at))
    return None


def _board_holder_rows(
    conn: sqlite3.Connection,
    board_label: str,
    limit: int,
) -> list[SlotHolder]:
    """``SlotHolder`` rows for ``running`` tasks in one board DB, liveness measured.

    The heartbeat column is optional on purpose: a board whose schema predates
    it (or a partial migration) must still yield its holders rather than an
    empty list, which would silently read as "cap full, holders unknown".
    """
    if limit <= 0:
        return []
    rows: list[SlotHolder] = []
    sql = ("SELECT id, assignee, worker_pid, last_heartbeat_at, worker_started_at, claim_lock "
           "FROM tasks WHERE status = 'running' ORDER BY priority DESC, started_at ASC")
    try:
        fetched = list(conn.execute(sql))
    except Exception:
        try:
            fetched = [(r[0], r[1], r[2], None, None, None) for r in conn.execute(
                "SELECT id, assignee, worker_pid FROM tasks WHERE status = 'running'")]
        except Exception:
            return rows
    for row in fetched[:limit]:
        rows.append(SlotHolder(
            task_id=str(row[0]), board=board_label, assignee=row[1],
            pid=int(row[2]) if row[2] else None,
            liveness=_slot_liveness(row[2], row[4], row[5]),
            heartbeat_age_s=_holder_age_s(row[3]),
        ))
    return rows


def running_slot_holders(
    conn: sqlite3.Connection,
    board: Optional[str] = None,
    *,
    limit: int = _MAX_CAPACITY_HOLDER_ROWS,
) -> list[SlotHolder]:
    """Every task row holding a slot against this tick's budget, with liveness.

    Same cross-board walk as :func:`count_running_tasks_other_boards` (boards
    matched by resolved DB path, fails open per board), because the host cap is
    a HOST number: naming only this board's rows would hide the holder that is
    actually standing in the slot. Ordered with any non-alive holder first so
    truncation can never drop the actionable row.
    """
    holders = _board_holder_rows(conn, str(board or _kb.DEFAULT_BOARD), limit)
    if len(holders) >= limit:
        return holders
    try:
        current_path = str(_kb.kanban_db_path(board=board).expanduser().resolve())
    except Exception:
        current_path = None
    try:
        boards = _kb.list_boards(include_archived=False)
    except Exception:
        boards = []
    for meta in boards:
        slug = meta.get("slug") or _kb.DEFAULT_BOARD
        try:
            path = _kb.kanban_db_path(board=slug).expanduser()
            if current_path is not None and str(path.resolve()) == current_path:
                continue
            if not path.exists():
                continue
            other = _kbc.connect(board=slug)
            try:
                holders.extend(_board_holder_rows(other, slug, limit - len(holders)))
            finally:
                with contextlib.suppress(Exception):
                    other.close()
        except Exception:
            continue
        if len(holders) >= limit:
            break
    holders.sort(key=lambda h: (h.liveness == LIVENESS_ALIVE, h.task_id))
    return holders


def _memory_pressure_level(sample: Optional[Mapping[str, Any]] = None) -> str:
    """Classify system memory pressure: ok/elevated/critical/unknown.

    Reuses :func:`gateway.memory_status.classify_pressure` so "critical" matches
    the dashboard banner and lifecycle-ledger OOM heuristics. ``unknown``
    (non-Linux, read failure) imposes no restriction — never brick dispatch
    where /proc is unavailable.
    """
    if sample is None:
        sample = _system_memory_sample()
    if not sample:
        return "unknown"
    try:
        from gateway.memory_status import classify_pressure
        return classify_pressure(sample.get("mem_available_kib"), sample.get("mem_total_kib"))
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Bounded urgent admission lane (t_4600783e)
#
# Why a lane and not a bigger cap: raising kanban.max_in_progress to unblock one
# urgent card removes the ceiling that protects the host, and it does it for
# every card. The lane spends a *bounded* number of slots above the cap, only
# for work an author explicitly marked urgent, and it never preempts or kills a
# running worker — a long run keeps its slot and the urgent card starts beside
# it. Observed cost of not having it (12-09): a pri-100 "delete the
# employee-facing Slack post" card sat ready unclaimed for 24 minutes behind
# runs 3-6 h long, and the deletion only landed because a cron messaged the
# owner directly. The card is the mechanism that stops the dispatcher depending
# on a creator who remembers that workaround.
# ---------------------------------------------------------------------------

#: Extra slots above ``kanban.max_in_progress`` urgent work may occupy.
#: Deliberately small: the lane is for a card with a minutes-scale deadline,
#: not a parallel pool. ``kanban.urgent_burst = 0`` disables the lane (the
#: pre-lane behaviour, and the documented off switch).
DEFAULT_URGENT_BURST = 1

#: Hard ceiling on ``kanban.urgent_burst`` however it is configured, so a
#: fat-fingered ``urgent_burst: 500`` cannot quietly mean "no cap at all".
URGENT_BURST_MAX = 4

#: Priority fallback for authors that cannot set the explicit mark. Shipped
#: default ``0`` = fallback OFF, explicit mark only. Census that decided it
#: (default board, read-only, 2026-12-13): 353 cards — 22 at exactly 100 (6 %),
#: 9 above 100 (110…300); of the 31 at >=100, 28 were done and 0 were waiting.
#: ``priority`` is a casual author knob (``hermes kanban create/edit --priority``
#: and the dashboard's set-priority are the only writers; the dispatcher never
#: rewrites it), and 100 is used for deliberate escalations *and* for routine
#: review work, so any numeric threshold silently hands the above-cap lane to
#: whatever an orchestrator happened to type weeks ago. An operator who wants a
#: band admitted sets ``kanban.urgent_priority`` explicitly (e.g. 200).
DEFAULT_URGENT_PRIORITY = 0


def _kanban_section(cfg: Optional[Mapping[str, Any]] = None) -> dict:
    """The ``kanban`` section from a full config, a section, or live config.

    Accepts a whole config (``{"kanban": {...}}``), an already-extracted section,
    or nothing — in which case live config is read read-only. Never raises: an
    unreadable config must resolve to the documented defaults, not stop a tick.
    """
    if cfg is None:
        try:
            import hermes_cli.config as _cfgmod

            cfg = _cfgmod.load_config_readonly() or {}
        except Exception:
            return {}
    if isinstance(cfg, Mapping) and isinstance(cfg.get("kanban"), Mapping):
        return dict(cfg["kanban"])
    return dict(cfg) if isinstance(cfg, Mapping) else {}


def _non_negative_int_knob(section: Mapping[str, Any], key: str) -> Optional[int]:
    """A config knob as a non-negative int, or None when unset/not a number.

    Negative clamps to 0 so an explicit "off" always wins; anything that is not a
    number returns None so the caller falls back to the documented default
    instead of inheriting a typo as a value.
    """
    raw = section.get(key)
    if raw is None:
        return None
    try:
        return max(0, int(raw))
    except (TypeError, ValueError):
        return None


def configured_urgent_burst(cfg: Optional[Mapping[str, Any]] = None) -> Optional[int]:
    """``kanban.urgent_burst`` as a non-negative int; None when unset or unusable."""
    return _non_negative_int_knob(_kanban_section(cfg), "urgent_burst")


def configured_urgent_priority(cfg: Optional[Mapping[str, Any]] = None) -> Optional[int]:
    """``kanban.urgent_priority`` as a non-negative int; None when unusable.

    ``0`` is a real value here, not "unset": it means the priority fallback is
    off and only the explicit ``urgent`` mark buys a burst slot.
    """
    return _non_negative_int_knob(_kanban_section(cfg), "urgent_priority")


def resolve_urgent_burst(cfg: Optional[Mapping[str, Any]] = None) -> int:
    """Effective ``kanban.urgent_burst`` with the shipped default applied.

    Default 1: nothing is flagged urgent and no priority band is set out of the
    box, so the lane is dormant on upgrade and an existing board's behavior does
    not change until someone opts in.
    """
    raw = configured_urgent_burst(cfg)
    return DEFAULT_URGENT_BURST if raw is None else min(raw, URGENT_BURST_MAX)


def resolve_urgent_priority(cfg: Optional[Mapping[str, Any]] = None) -> int:
    """Effective ``kanban.urgent_priority`` with the shipped default applied.

    ``0`` is the default and means the numeric fallback is off: only the explicit
    ``urgent`` mark buys a burst slot. Set it above the ordinary band to opt in.
    """
    raw = configured_urgent_priority(cfg)
    return DEFAULT_URGENT_PRIORITY if raw is None else raw


def urgent_lane_available(cfg: Optional[dict], mem_level: str) -> bool:
    """Fail-closed gate for the urgent lane (memory pressure first).

    The memory guard outranks urgency by design: an urgent card is still a whole
    worker process (RAM, a model route, maybe a browser), and spawning it into
    an exhausted host would trade a minutes-scale delay for an OOM of the
    workers already holding slots. Refusal matches the stock guard's own
    threshold (``critical``), so the lane never blocks where normal spawning is
    allowed and never spends into a state normal spawning refuses.
    ``kanban.urgent_burst = 0`` is honoured ahead of everything else.
    """
    cfg = cfg or {}
    burst = cfg.get("urgent_burst")
    if burst is not None:
        try:
            if int(burst) <= 0:
                return False
        except (TypeError, ValueError):
            return False  # unparseable knob = no lane, never an accident
    if mem_level == "critical":
        return False
    return True


def urgent_burst_slots(cfg: Optional[dict], mem_level: str) -> int:
    """Resolved burst ceiling for this tick. ``0`` means the lane is closed."""
    if not urgent_lane_available(cfg, mem_level):
        return 0
    return resolve_urgent_burst(cfg)


def urgent_priority_threshold(cfg: Optional[dict]) -> int:
    """Priority at or above which a card counts as urgent without the mark.

    ``0`` (the default) turns the numeric fallback off — see
    ``resolve_urgent_priority``.
    """
    return resolve_urgent_priority(cfg)


def urgency_sql_predicate(threshold: int) -> str:
    """SQL fragment selecting urgent work: the explicit mark OR the fallback.

    Centralised because the burst enumeration, the lane-state demand probe and
    the worker-context block must all agree on what "urgent" means — a
    divergence would either spend burst slots on non-urgent work or hide the
    lane from the operator.

    Portable SQLite only: ``priority`` is an untyped/legacy column, so the
    fallback requires ``priority GLOB '[0-9]*'`` (a value that actually renders
    as a number) before ``CAST(priority AS INTEGER)``. SQLite has no
    ``TRY_CAST`` — it is a *syntax* error there, and a syntax error inside this
    fragment used to be swallowed by the callers' legacy-board handler, which
    silently disabled the lane while reporting "no urgent work".

    ``threshold <= 0`` turns the numeric fallback OFF (explicit mark only). That
    is the shipped default: ``priority`` is a casual author knob and a live
    threshold of 0 would make every ordinary card urgent, handing the above-cap
    lane to whatever an orchestrator happened to type weeks ago.
    """
    if int(threshold) <= 0:
        return "COALESCE(urgent, 0) = 1"
    return (f"(COALESCE(urgent, 0) = 1 OR (priority IS NOT NULL AND "
            f"priority GLOB '[0-9]*' AND CAST(priority AS INTEGER) >= {int(threshold)}))")


def urgency_fallback_label(threshold: int) -> str:
    """How the operator-facing lines describe what qualifies as urgent."""
    if int(threshold) <= 0:
        return "the explicit urgent mark only (kanban.urgent_priority fallback is off)"
    return f"urgent mark, or priority >= {int(threshold)}"


def _urgent_column_missing(exc: sqlite3.OperationalError) -> bool:
    """True only for the one OperationalError allowed to close the lane.

    A board written before the ``urgent`` column existed and never opened for
    write has no such column; every other operational error (bad SQL, a locked
    or corrupt store) must surface rather than be mistaken for "no urgent work",
    because a swallowed error here reads as a healthy lane with no demand.
    """
    return "no such column" in str(exc).lower()


def _has_urgent_demand(conn: sqlite3.Connection, threshold: int) -> bool:
    """True when unclaimed urgent work is waiting in either lane.

    Read-only, one row. A board that predates the ``urgent`` column and was
    never opened for write has no such column: that is treated as "no urgent
    work", failing closed to the pre-lane behaviour. Any other
    ``sqlite3.OperationalError`` is raised — an admission decision must not be
    built on a query that failed for a different reason.
    """
    try:
        row = conn.execute(
            "SELECT 1 FROM tasks WHERE status IN ('ready', 'review') "
            "AND claim_lock IS NULL AND "
            + urgency_sql_predicate(threshold) + " LIMIT 1"
        ).fetchone()
    except sqlite3.OperationalError as exc:
        if _urgent_column_missing(exc):
            return False
        raise
    return row is not None


def _urgent_row_ids(
    conn: sqlite3.Connection, threshold: int, status: str,
) -> list[str]:
    """Ids in ``status`` that the lane may admit, in dispatch order."""
    try:
        rows = conn.execute(
            "SELECT id FROM tasks WHERE status = ? AND claim_lock IS NULL AND "
            + urgency_sql_predicate(threshold)
            + " ORDER BY priority DESC, created_at ASC",
            (status,),
        ).fetchall()
    except sqlite3.OperationalError:
        return []
    return [row[0] for row in rows]


def _urgency_evidence(conn: sqlite3.Connection, task_id: str, threshold: int) -> dict:
    """Why this card counted as urgent, for the burst event payload.

    ``via = "mark"`` means the author set the explicit ``urgent`` flag;
    ``"priority"`` means it cleared the priority fallback. The distinction
    matters when auditing abuse of the lane: a mark is a deliberate claim on
    above-cap capacity, a priority match is an inherited one.
    """
    try:
        row = conn.execute(
            "SELECT priority, COALESCE(urgent, 0) AS urgent FROM tasks WHERE id = ?",
            (task_id,),
        ).fetchone()
    except sqlite3.OperationalError:
        row = None
    if row is None:
        return {"urgent_via": "unknown", "priority": None, "urgent": None,
                "urgent_threshold": int(threshold)}
    raw_priority = row["priority"]
    try:
        priority: Optional[int] = int(raw_priority)
    except (TypeError, ValueError):
        priority = None
    marked = bool(row["urgent"])
    if marked:
        via = "mark"
    elif priority is not None and priority >= int(threshold):
        via = "priority"
    else:
        via = "unknown"
    return {"urgent_via": via, "priority": priority, "urgent": marked,
            "urgent_threshold": int(threshold)}


def _urgent_burst_state(
    conn: sqlite3.Connection,
    *,
    running: int,
    cap: int,
    burst: int,
    threshold: int,
    board_budget: Optional[int] = None,
) -> Optional[UrgentBurst]:
    """Lane state at the moment the host cap bound the tick, or ``None``.

    ``None`` when the lane is closed (``urgent_burst = 0``, memory pressure, or
    a legacy board): then the host cap means exactly what it meant before this
    lane existed, and the summary line stays as it was.

    ``used`` is how far the *measured* running count already sits above the cap.
    It is derived, not stored: a worker that dies without a terminal board call
    stops being counted the moment it stops being running, so the burst can never
    be leaked by a crash (the failure mode a stored burst counter would have).
    ``board_budget`` is the board's own remaining ``max_spawn`` room — a guard
    that outranks the lane, because that cap is the board's declared concurrency
    contract and the lane buys host room, not permission to break it.
    """
    ceiling = int(burst) if burst and int(burst) > 0 else 0
    if ceiling <= 0:
        return None
    used = max(0, int(running) - int(cap))
    free = max(0, ceiling - used)
    urgent_running: Optional[int] = None
    if used > 0:
        # Best-effort attribution for the operator line: how much of the
        # overage is plausibly urgent work. The same guarded predicate the
        # queue and the worker context use. A failure here leaves None
        # (unknown), never a false zero.
        try:
            urgent_running = int(conn.execute(
                "SELECT COUNT(*) FROM tasks WHERE status = 'running' AND ("
                + urgency_sql_predicate(int(threshold)) + ")"
            ).fetchone()[0])
        except Exception:  # attribution only (BLE001): never sink the tick for a label
            urgent_running = None
    state = UrgentBurst(
        burst=ceiling,
        used=used,
        free=free,
        threshold=int(threshold),
        urgent_running=urgent_running,
        demand=_has_urgent_demand(conn, int(threshold)) if free > 0 else False,
        board_budget=None if board_budget is None else int(board_budget),
    )
    if free > 0 and board_budget is not None and board_budget <= 0:
        state.free = 0
        state.suppressed_by = "the board's own max_spawn cap"
    return state


def _urgent_lane_rows(
    conn: sqlite3.Connection, threshold: int, status: str,
) -> list[sqlite3.Row]:
    """Unclaimed rows of one lane eligible for the burst, in dispatch order.

    Same ordering as :func:`_lane_rows` (priority first, then oldest) so a burst
    slot goes to the card the normal lane would have started first, and the same
    guarded predicate as :func:`_has_urgent_demand` — one definition of "urgent"
    for the queue, the lane state and the worker context.
    """
    try:
        return conn.execute(
            "SELECT id, assignee, priority, urgent FROM tasks "
            "WHERE status = ? AND claim_lock IS NULL AND "
            + urgency_sql_predicate(threshold) + " "
            "ORDER BY priority DESC, created_at ASC",
            (status,),
        ).fetchall()
    except sqlite3.OperationalError:
        return []


def per_profile_cap_overrides() -> dict[str, int]:
    """``kanban.max_in_progress_per_profile_overrides`` as ``{profile: cap}``; bad entries are skipped with a warning.

    Same key and meaning as upstream PR #121098: a named profile uses its own cap, everyone else keeps
    ``max_in_progress_per_profile``. Read here, not in each caller, so the gateway, ``kanban daemon`` and the
    dashboard's dispatch all enforce it. Resolved from the shared bus config, never from a profile's own
    section (t_4f08cced): the override population is a property of the board, not of the caller. Drop
    this once upstream ships the key.
    """
    section = _kanban_config()
    raw = section.get("max_in_progress_per_profile_overrides")
    if not isinstance(raw, dict):
        return {}
    caps = {}
    for name, cap in raw.items():
        if type(cap) is int and cap >= 1:
            caps[str(name)] = cap
        else:
            logging.getLogger(__name__).warning(
                "kanban.max_in_progress_per_profile_overrides.%s=%r ignored: need an integer >= 1", name, cap)
    return caps


class ProfileCaps(dict):
    """Per-profile caps for one tick; ``default`` is the uniform cap or ``None``."""

    default: Optional[int] = None

    def at_cap(self, assignee: str, running: dict[str, int]) -> bool:
        cap = self.get(assignee, self.default)
        return cap is not None and running.get(assignee, 0) >= cap


def _running_on_other_boards(
    assignees: set[str], board: Optional[str], *, exclude_path: Optional[str] = None,
) -> dict[str, int]:
    """Running tasks per assignee on every board except ``board``, so an override holds across the host.

    ``exclude_path`` (a resolved kanban.db path) is also excluded — the authoritative
    identity of "the board I am already counting via my own connection", since the
    caller's env board slug can disagree with the connection it holds (t_4f08cced:
    the claim seam double-counted its own board when ``HERMES_KANBAN_BOARD`` named a
    different board than the connection under the tick)."""
    counts: dict[str, int] = {}
    try:
        current = str(_kb.kanban_db_path(board=board).expanduser().resolve())
        boards = _kb.list_boards(include_archived=False)
    except Exception:
        return counts
    seen = {current}
    if exclude_path:
        seen.add(str(exclude_path))
    for meta in boards:
        try:
            path = _kb.kanban_db_path(board=meta.get("slug") or _kb.DEFAULT_BOARD).expanduser().resolve()
            if str(path) in seen or not path.exists():
                continue
            seen.add(str(path))
            other = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=2)
            try:
                for name, n in other.execute(
                    "SELECT assignee, COUNT(*) FROM tasks WHERE status = 'running' GROUP BY assignee"):
                    if name in assignees:
                        counts[name] = counts.get(name, 0) + int(n)
            finally:
                other.close()
        except Exception:
            continue
    return counts


def _per_profile_admission_state(
    conn: sqlite3.Connection, max_in_progress_per_profile: Optional[int], board: Optional[str] = None,
) -> tuple[Optional[ProfileCaps], dict[str, int]]:
    """``(per_profile_cap, running per assignee)`` for this tick.

    Per-profile concurrency cap (#21582): when set, track how many workers each
    assignee already has in flight and refuse to spawn when that would push the
    assignee past the cap — otherwise fan-out workloads melt one profile's local
    model / API quota / browser pool while other profiles sit idle. Shared by the
    normal loop and the urgent burst lane so the cap cannot be enforced
    differently on the two admission paths.
    """
    caps = ProfileCaps(per_profile_cap_overrides())
    if isinstance(max_in_progress_per_profile, int) and max_in_progress_per_profile > 0:
        caps.default = max_in_progress_per_profile
    per_profile_cap = caps if caps or caps.default is not None else None
    per_profile_running: dict[str, int] = {}
    if per_profile_cap is not None:
        for prow in conn.execute(
            "SELECT assignee, COUNT(*) AS n FROM tasks "
            "WHERE status = 'running' AND assignee IS NOT NULL GROUP BY assignee"
        ):
            per_profile_running[prow["assignee"]] = int(prow["n"])
        for name, n in (_running_on_other_boards(set(caps), board) if caps else {}).items():
            per_profile_running[name] = per_profile_running.get(name, 0) + n
    return per_profile_cap, per_profile_running


def lane_admission_verdict(
    conn: sqlite3.Connection, *, task_id: str, assignee: str,
) -> Optional[dict]:
    """CAP_NOT_HOLDING verdict for one explicit (unticked) claim (t_4f08cced).

    Lane caps are enforced at tick selection; explicit claim entry points — the
    ``hermes kanban claim`` CLI, library callers, or any dispatcher run whose
    process resolved a different config than the gateway's bus config — reach
    ``claim_task`` with no census at all, so a cap-1 lane can hold two live
    workers. This is the admission-leg seam check, and it is idempotent for the
    ticked claim: it counts the lane's OTHER running rows (the claiming task is
    not ``running`` yet, so the tick's own claim never counts itself), and admits
    exactly when the tick's own selection would have.

    Occupancy is the same population the tick census uses: ``running`` rows for
    this assignee on the ticking board, plus the same assignee's ``running`` rows
    on every other board (an override holds across the host). Control-plane
    assignees the tick cannot spawn (not a profile) were never cap-checked on the
    tick path either, so they are not capped here either. The urgent lane's burst
    buys slots above the HOST cap but never above a per-profile cap
    (``test_burst_still_respects_the_per_profile_cap``), so urgency does not open
    this seam.

    Fails CLOSED on census read errors: an unprovable lane is not an empty lane.
    Returns None to admit, else the refusal payload (recorded verbatim as the
    ``claim_rejected`` event).
    """
    try:
        caps = per_profile_cap_overrides()
        default = _positive_int(_kanban_config().get("max_in_progress_per_profile"), 0) or None
        cap = caps.get(assignee, default)
        if cap is None:
            return None
        exists = _profile_exists_fn()
        if exists is not None and not exists(assignee):
            return None  # control-plane lane: the tick neither spawns nor caps it
        try:
            occupants = [
                {"task": r["id"], "run": r["current_run_id"]}
                for r in conn.execute(
                    "SELECT id, current_run_id FROM tasks "
                    "WHERE status = 'running' AND assignee = ? AND id != ?",
                    (assignee, task_id),
                )
            ]
            live = len(occupants)
            own_path = ""
            try:
                for _row in conn.execute("PRAGMA database_list"):
                    if _row[2]:
                        from pathlib import Path

                        own_path = str(Path(_row[2]).expanduser().resolve())
                        break
            except Exception:  # health: allow BLE001 -- without the path fall back to the slug census
                own_path = ""
            if own_path:
                extra = _running_on_other_boards({assignee}, None, exclude_path=own_path)
            else:
                try:
                    board = _kb.get_current_board()
                except Exception:  # health: allow BLE001 -- fall back to the default-board census
                    board = None
                extra = _running_on_other_boards({assignee}, board)
            for name, n in extra.items():
                if name == assignee:
                    live += int(n)
        except Exception as exc:
            return {"reason": "CENSUS_ERROR", "lane": assignee, "cap": cap,
                    "error": str(exc)[:200]}
        if live >= cap:
            return {"reason": "CAP_NOT_HOLDING", "lane": assignee, "cap": cap,
                    "live": live, "occupants": occupants[:50]}
        return None
    except Exception as exc:  # health: allow BLE001 -- fail CLOSED: an unprovable lane is not empty
        return {"reason": "CENSUS_ERROR", "lane": assignee, "error": str(exc)[:200]}


def _urgent_burst_admissions(
    conn: sqlite3.Connection,
    result: DispatchResult,
    lane: UrgentBurst,
    *,
    dry_run: bool,
    ttl_seconds: Optional[int],
    board: Optional[str],
    failure_limit: int,
    spawn_fn,
    per_profile_cap: Optional[ProfileCaps],
    per_profile_running: dict[str, int],
    default_assignee: Optional[str],
    max_in_progress: Optional[int],
) -> int:
    """Spend the lane's free burst slot(s); return how many cards started.

    Reached only when :func:`_tick_spawn_budget` bound the tick on the HOST cap
    with an open lane — the only state where room exists *above*
    ``kanban.max_in_progress``. Every guard that holds the normal lane holds this
    one too: control-plane assignees, the per-profile cap, the respawn guards,
    terminal-retry backoff, and the board's own ``max_spawn`` (a guard that
    outranks the lane is recorded on ``lane.suppressed_by`` so the summary names
    the reason instead of leaving an unexplained empty slot). Running workers are
    never touched: this admits, it does not preempt.
    """
    admitted = 0
    board_room = lane.board_budget
    lanes: list[tuple[str, list[sqlite3.Row]]] = [
        ("ready", _urgent_lane_rows(conn, lane.threshold, "ready")),
    ]
    if review_dispatch_enabled():
        lanes.append(("review", _urgent_lane_rows(conn, lane.threshold, "review")))
    for status, rows in lanes:
        if rows:
            lane.demand = True
        for row in rows:
            if lane.free - admitted <= 0:
                break
            if board_room is not None and admitted >= board_room:
                lane.suppressed_by = "the board's own max_spawn cap"
                break
            assignee = row["assignee"]
            if not assignee:
                if status != "ready":
                    result.skipped_unassigned.append(row["id"])
                    continue
                assignee = _kbda.fill_default_assignee(
                    conn, row["id"], default_assignee, result, dry_run=dry_run,
                )
                if not assignee:
                    continue
            if _dispatch_lane_task(
                conn, row, assignee, result, lane=status,
                dry_run=dry_run, ttl_seconds=ttl_seconds, board=board,
                failure_limit=failure_limit, spawn_fn=spawn_fn,
                per_profile_cap=per_profile_cap,
                per_profile_running=per_profile_running,
                urgent_lane={
                    "priority": row["priority"],
                    "urgent": bool(row["urgent"]),
                    "max_in_progress": max_in_progress,
                    "used": lane.used + admitted,
                    "threshold": lane.threshold,
                },
            ):
                admitted += 1
                lane.admitted.append(row["id"])
    if admitted:
        lane.used += admitted
        lane.free = max(0, lane.burst - lane.used)
    return admitted


def gateway_admission_hold() -> Optional[str]:
    """Why this tick must not claim or spawn, or ``None`` when admission is open.

    While the host's gateway owner drains, every new Kanban admission is refused
    (``runtime_draining`` on the socket; ``draining``/``update_paused`` from
    ``ensure_gateway_runtime``). Claiming into that state cannot produce a running worker:
    it spends the card's crash budget on a refusal known in advance and keeps the
    zero-worker census above zero, which is exactly what a checked restart waits to clear
    (INC-ONEUP-UPDATE-PAUSED-20261202). Two host-level conditions, judged with the same
    lenient verdicts the launchers and ``ensure`` give, so a killed update's dead marker or
    a leaked drain marker never strands dispatch on its own:

    * the update owns the install (live fence marker, or a dead one over a held checkout
      lock) — the state clients answer with ``update_paused``;
    * an active drain-request marker (stale or other-epoch markers read as absent).

    A drain with no marker (SIGTERM/checked restart) is invisible from here; the embedded
    loop holds those ticks itself via
    :func:`gateway.kanban_watchers_common.runner_dispatch_hold`. Fails open: a broken
    instrument must never strand dispatch by itself.
    """
    try:
        from gateway.drain_control import drain_requested
        from hermes_cli.gateway_runtime import _update_fenced
        from hermes_constants import get_default_hermes_root, get_process_hermes_home

        homes = {get_process_hermes_home(), get_default_hermes_root()}
        if _update_fenced(homes):
            return "update_paused"
        if any(drain_requested(home=h) for h in homes):
            return "draining"
    except Exception:
        pass  # fail open: a broken probe must never strand dispatch on its own
    return None


def dispatch_once(
    conn: sqlite3.Connection,
    *,
    spawn_fn=None,
    ttl_seconds: Optional[int] = None,
    dry_run: bool = False,
    max_spawn: Optional[int] = None,
    max_in_progress: Optional[int] = None,
    failure_limit: int = DEFAULT_FAILURE_LIMIT,
    stale_timeout_seconds: int = 0,
    board: Optional[str] = None,
    default_assignee: Optional[str] = None,
    max_in_progress_per_profile: Optional[int] = None,
    reconcile_orphans: bool = True,
    urgent_burst: Optional[int] = None,
    urgent_priority: Optional[int] = None,
) -> DispatchResult:
    """Run one dispatcher tick under the board's single-writer lock.

    Wraps :func:`_dispatch_once_locked` in the non-blocking :func:`_dispatch_tick_lock`
    so two dispatchers on one ``kanban.db`` never race a write tick on WAL
    frames. The loser returns an empty ``DispatchResult`` with
    ``skipped_locked=True`` and writes nothing; the lock is keyed on the
    resolved DB path so unrelated boards tick in parallel.

    ``urgent_burst`` / ``urgent_priority`` are the bounded urgent lane knobs the
    caller resolved from ``kanban.urgent_burst`` / ``kanban.urgent_priority``
    (see :func:`urgent_burst_slots` and :func:`urgent_priority_threshold`).
    ``None`` means the caller did not specify them, which resolves to the
    documented defaults — and the default burst is ``0``, so the lane is
    **opt-in**: an unconfigured dispatcher admits exactly what it always did and
    a code merge alone changes no admission behaviour. ``kanban.urgent_burst: 1``
    opens one slot above the cap; a caller wanting the stock single-cap
    behaviour passes ``urgent_burst=0`` explicitly.
    """
    urgent_cfg = {"urgent_burst": urgent_burst, "urgent_priority": urgent_priority}

    def _locked_tick() -> DispatchResult:
        return _dispatch_once_locked(
            conn,
            spawn_fn=spawn_fn,
            ttl_seconds=ttl_seconds,
            dry_run=dry_run,
            max_spawn=max_spawn,
            max_in_progress=max_in_progress,
            failure_limit=failure_limit,
            stale_timeout_seconds=stale_timeout_seconds,
            board=board,
            default_assignee=default_assignee,
            max_in_progress_per_profile=max_in_progress_per_profile,
            reconcile_orphans=reconcile_orphans,
            urgent_cfg=urgent_cfg,
        )

    try:
        db_path = _kb.kanban_db_path(board=board)
    except Exception:
        # Must not lose the tick — fall through to an unguarded dispatch.
        result = _locked_tick()
        _kb._fire_dispatch_tick_hook(result, board=board, dry_run=dry_run)
        return result
    with _kbc._dispatch_tick_lock(db_path) as held:
        if not held:
            result = DispatchResult(skipped_locked=True)
        else:
            result = _locked_tick()
            # Still under the dispatch lock: periodic PASSIVE WAL checkpoint.
            _kbc._maybe_checkpoint_wal(conn, db_path)
    # Lock released. Fire the tick observer strictly OUTSIDE the critical
    # section: a slow subscriber must never stall a sibling dispatcher's tick.
    _kb._fire_dispatch_tick_hook(result, board=board, dry_run=dry_run)
    return result


def _call_spawn_fn(spawn_fn, task: Task, workspace: str, board: Optional[str]) -> Optional[int]:
    """Back-compat: older spawn_fn signatures (and test stubs) accept only
    ``(task, workspace)``; pass ``board`` only when the callable supports it."""
    import inspect
    try:
        sig = inspect.signature(spawn_fn)
        if "board" in sig.parameters:
            return spawn_fn(task, workspace, board=board)
        return spawn_fn(task, workspace)
    except (TypeError, ValueError):
        return spawn_fn(task, workspace)


def _record_terminal_orphan_guard(
    conn: sqlite3.Connection,
    task_id: str,
    orphan_reason: str,
    result: DispatchResult,
) -> None:
    """Record the terminal-orphan spawn gate decision as one guarded event.

    Idempotent per decision: a repeat of the same guarded reason for the same
    task does not append a second ``respawn_guarded`` row (the newest-event
    check mirrors the dispatcher's other guarded-reason receipts).
    """
    result.respawn_guarded.append((task_id, orphan_reason))
    payload = {"reason": orphan_reason, "guard": "terminal_orphan_fence"}
    with _kb.write_txn(conn):
        last = conn.execute(
            "SELECT kind, payload FROM task_events WHERE task_id = ? "
            "ORDER BY created_at DESC, id DESC LIMIT 1", (task_id,),
        ).fetchone()
        if (last is None or last["kind"] != "respawn_guarded"
                or last["payload"] != _kb._json_or_null(payload)):
            _kb._append_event(conn, task_id, "respawn_guarded", payload)


def _dispatch_lane_task(
    conn: sqlite3.Connection,
    row: sqlite3.Row,
    assignee: str,
    result: DispatchResult,
    *,
    lane: str,
    dry_run: bool,
    ttl_seconds: Optional[int],
    board: Optional[str],
    failure_limit: int,
    spawn_fn,
    per_profile_cap: Optional[ProfileCaps],
    per_profile_running: dict[str, int],
    urgent_lane: Optional[dict] = None,
) -> bool:
    """Guard, claim, resolve the workspace and spawn one ready/review row.
    Returns True when a spawn slot was consumed (real or ``dry_run``); every
    skip is recorded on ``result``.

    ``urgent_lane`` (t_4600783e) is set when this row is being admitted through
    the bounded urgent lane — i.e. above ``kanban.max_in_progress``. It carries
    the lane evidence recorded on the ``urgent_burst_admitted`` board event, so
    a card's history shows *why* it started while the host cap was full instead
    of leaving that to the dispatcher log.
    """
    task_id = row["id"]
    # Non-profile assignees (control-plane lanes that pull via ``claim_task``)
    # would fail ``hermes -p <assignee>`` at startup and loop ready→crash→ready
    # forever. Bucketed apart from skipped_unassigned: the operator cannot fix
    # it by assigning a profile, and health telemetry suppresses "stuck" for it.
    profile_exists = _profile_exists_fn()
    if profile_exists is not None and not profile_exists(assignee):
        result.skipped_nonspawnable.append(task_id)
        # Per-task diagnostic so ``show``/``tail`` name the missing profile instead of leaving
        # the card in ``ready`` with zero board evidence (#122422). Unlike a respawn guard the
        # condition never expires on its own, so write it once: a repeat only when something
        # else happened on the card since (reassign, comment) — not one row per tick forever,
        # and not one row per foreign home per tick on a shared board (#101015).
        if not dry_run:
            with _kb.write_txn(conn):
                last = conn.execute(
                    "SELECT kind, payload FROM task_events WHERE task_id = ? "
                    "ORDER BY created_at DESC, id DESC LIMIT 1", (task_id,)).fetchone()
                if (last is None or last["kind"] != "skipped_nonspawnable"
                        or last["payload"] != _kb._json_or_null({"assignee": assignee})):
                    _kb._append_event(conn, task_id, "skipped_nonspawnable", {"assignee": assignee})
        return False
    # Per-profile cap: one profile's local model / API quota / browser pool
    # must not be overwhelmed by a fan-out even with global headroom.
    if per_profile_cap is not None:
        current = per_profile_running.get(assignee, 0)
        if per_profile_cap.at_cap(assignee, per_profile_running):
            result.skipped_per_profile_capped.append((task_id, assignee, current))
            return False
    guard_reason = check_respawn_guard(conn, task_id, lane=lane, board=board)
    if guard_reason is not None:
        result.respawn_guarded.append((task_id, guard_reason))
        # Event so ``hermes kanban tail`` shows why the task looks stuck.
        # Honour kanban.default_assignee: when the dispatcher hits an unassigned ready task and an
        # operator-configured fallback exists, persist the assignment and proceed. This removes the
        # dashboard footgun where a task created without an assignee parks in 'ready' forever even though
        # the operator's intent ("default") was perfectly clear (#27145). Mutating the row (not just the
        # in-memory view) keeps diagnostics and the board state consistent: the task is now legitimately
        # owned by ``kanban.default_assignee``, not "unassigned but secretly routed".
        if not dry_run:
            with _kb.write_txn(conn):
                _kb._append_event(conn, task_id, "respawn_guarded", {"reason": guard_reason})
        return False

    def _count_spawn(name: str) -> None:
        # Later rows in this tick respect the per-profile cap; subsequent
        # ticks re-query from the DB.
        if per_profile_cap is not None and name:
            per_profile_running[name] = per_profile_running.get(name, 0) + 1

    if dry_run:
        result.spawned.append((task_id, assignee, ""))
        _count_spawn(assignee)
        return True
    orphan_reason = _orphan_spawn_gate(conn, task_id)
    if orphan_reason is not None:
        _record_terminal_orphan_guard(conn, task_id, orphan_reason, result)
        return False
    claim = _kb.claim_review_task if lane == "review" else _kb.claim_task  # reassigned since the gates: CAS loses (#147534)
    # Lock the spawn lane as a PROCESS even when this tick inherits a session
    # env (a dispatcher launched from a session terminal): a session lock
    # would make the reclaim path treat the shared gateway host as the
    # killable worker and never signal the worker we actually spawned
    # (t_3ac9eb79).
    claimed = claim(conn, task_id, ttl_seconds=ttl_seconds, expect_assignee=assignee,
                    claimer=_kb.pid_claimer_id())
    if claimed is None:
        return False
    try:
        resolved_branch_name = None
        if claimed.workspace_kind == "worktree":
            workspace, resolved_branch_name = _kbw._resolve_worktree_workspace(claimed, board=board)
        else:
            workspace = _kbw.resolve_workspace(claimed, board=board)
    except Exception as exc:
        if _record_task_failure(
            conn, claimed.id, f"workspace: {exc}",
            outcome="spawn_failed", failure_limit=failure_limit, release_claim=True, end_run=True,
        ):
            result.auto_blocked.append(claimed.id)
        return False
    _kbw.set_workspace_path(conn, claimed.id, str(workspace))
    if claimed.workspace_kind == "worktree":
        _kbw.set_branch_name(conn, claimed.id, resolved_branch_name or (claimed.branch_name or "").strip() or f"wt/{claimed.id}")
    _kbw._maybe_emit_scratch_tip(conn, claimed.id, claimed.workspace_kind)
    if lane == "review":
        # Force-load sdlc-review; the kanban lifecycle is already in every
        # worker's system prompt via KANBAN_GUIDANCE.
        claimed.skills = list(dict.fromkeys([*(claimed.skills or []), "sdlc-review"]))
    try:
        from hermes_cli import kanban_worker_log as _kwl
        pre_log_size = _kwl.worker_log_size(claimed.id, board=board)
        pid = (spawn_fn if spawn_fn is not None else _default_spawn)(claimed, str(workspace), board=board)
        if pid:
            _set_worker_pid(
                conn, claimed.id, int(pid), run_id=claimed.current_run_id, claim_lock=claimed.claim_lock,
                log_offset=_kwl.consume_spawn_log_offset(claimed.id, board, fallback=pre_log_size),
            )
        # Fires AFTER the PID (when reported) is durably persisted. Best-effort.
        _kb._fire_worker_spawned_hook(conn, claimed, str(workspace), pid, board=board)
        result.spawned.append((claimed.id, claimed.assignee or "", str(workspace)))
        if urgent_lane and not dry_run:
            # A distinct event kind, not a flag on ``dispatch_spawned``: an
            # above-cap admission has to be attributable on the card itself
            # (``hermes kanban show``) so "why did this start with the host
            # full?" is answerable from board evidence, not just the log.
            payload = dict(urgent_lane)
            payload["assignee"] = claimed.assignee or ""
            payload.update(_urgency_evidence(conn, claimed.id, int(payload.get("threshold") or 0)))
            with _kb.write_txn(conn):
                _kb._append_event(conn, claimed.id, "urgent_burst_admitted", payload)
        _count_spawn(claimed.assignee)
        return True
    except Exception as exc:
        from hermes_cli.kanban_worker_preflight import ProfileConfigUnavailable
        from gateway.systemd_scope import RestartSafeScopeUnavailable

        # The host refused the spawn (no restart-safe scope) or the config backend could not serve
        # the profile: nothing about the card ran, so it must not spend its retry budget (#114720).
        infrastructure = isinstance(exc, (RestartSafeScopeUnavailable, ProfileConfigUnavailable))
        if infrastructure:
            _kb._log.warning("kanban dispatcher: spawn of %s deferred, host cannot place the worker: %s", claimed.id, exc)
        if _record_task_failure(
            conn, claimed.id, str(exc),
            outcome="spawn_failed", failure_limit=failure_limit, release_claim=True, end_run=True,
            infrastructure=infrastructure,
        ):
            result.auto_blocked.append(claimed.id)
        return False


def _run_reclaim_phase(
    conn: sqlite3.Connection,
    result: DispatchResult,
    *,
    stale_timeout_seconds: int,
    failure_limit: int,
    reconcile_orphans: bool,
    board: Optional[str] = None,
) -> None:
    """Reclaim stale/orphaned/crashed/timed-out running tasks, then promote."""
    reap_worker_zombies()
    result.reaped_terminal_workers = reap_terminal_workers(conn)
    result.reclaimed = _kb.release_stale_claims(conn, failure_limit=failure_limit)
    if reconcile_orphans:
        result.reconciled_orphans = reconcile_orphaned_running(conn)
    result.stale = detect_stale_running(conn, stale_timeout_seconds=stale_timeout_seconds)
    result.crashed = detect_crashed_workers(conn, board=board)
    # Side-channel attributes (see detect_crashed_workers); rate-limited tasks
    # went back to ``ready`` and the respawn guard defers them until quota clears.
    result.auto_blocked.extend(getattr(detect_crashed_workers, "_last_auto_blocked", []))
    result.rate_limited.extend(getattr(detect_crashed_workers, "_last_rate_limited", []))
    result.harness_interrupted.extend(
        getattr(detect_crashed_workers, "_last_harness_interrupted", [])
    )
    result.timed_out = enforce_max_runtime(conn)
    from hermes_cli.kanban_db_jobs import settle_stopped_runs
    settle_stopped_runs(conn)
    result.promoted = _kb.recompute_ready(conn, failure_limit=failure_limit)


def _tick_spawn_budget(
    conn: sqlite3.Connection,
    result: DispatchResult,
    *,
    max_spawn: Optional[int],
    max_in_progress: Optional[int],
    board: Optional[str],
    urgent_cfg: Optional[dict] = None,
) -> tuple[bool, Optional[int]]:
    """``(may_spawn, spawn_budget)`` for this tick; ``budget None`` = uncapped.

    ``max_spawn`` is a live per-board concurrency cap (running + this tick's
    spawns), not a per-tick budget — a per-tick reading would grow concurrency
    by N every tick. ``max_in_progress`` is a HOST-level cap: running workers on
    every other board count against the same budget, else N boards multiply the
    cap by N — exactly the fan-out the memory-derived default exists to prevent.

    ``urgent_cfg`` is the ``{"urgent_burst", "urgent_priority"}`` knob pair for
    the bounded urgent lane (resolved by the caller from
    ``kanban.urgent_burst`` / ``kanban.urgent_priority``). It binds ONLY the
    host-cap branch: the lane is by definition the headroom *above*
    ``max_in_progress``, so a board cap or a memory-pressure stop holds normal
    and urgent work alike and reports no lane state at all.
    """
    # Count already-running tasks so max_spawn enforces concurrency, not a
    # per-tick budget: "running" tasks stay running until the worker makes a terminal
    # board call (kanban_complete/kanban_block/kanban_request_review) or the TTL reclaims them.
    running_count = 0
    spawn_budget: Optional[int] = None
    if max_spawn is not None or max_in_progress is not None:
        running_count = count_running_tasks(conn)

    # Both ready and review loops consume from the same budget.
    if max_spawn is not None:
        if running_count >= max_spawn:
            depth, oldest = _ready_queue_backlog(conn)
            result.capacity_hold = CapacityHold(
                scope="board", running=running_count, cap=int(max_spawn),
                holders=running_slot_holders(conn, board),
                ready_depth=depth, ready_oldest_age_s=oldest,
            )
            return False, None
        spawn_budget = max_spawn - running_count

    # Sampled once per tick: it gates the urgent lane below and the spawn
    # budget further down, and the two verdicts must be the same verdict.
    pressure = _memory_pressure_level()

    if max_in_progress is not None:
        total_running = running_count + count_running_tasks_other_boards(board)
        if total_running >= max_in_progress:
            depth, oldest = ready_queue_backlog_cross_boards(conn, board)
            result.capacity_hold = CapacityHold(
                scope="host", running=total_running, cap=int(max_in_progress),
                holders=running_slot_holders(conn, board),
                ready_depth=depth, ready_oldest_age_s=oldest,
                urgent_lane=_urgent_burst_state(
                    conn, running=total_running, cap=int(max_in_progress),
                    burst=urgent_burst_slots(urgent_cfg or {}, pressure),
                    threshold=urgent_priority_threshold(urgent_cfg or {}),
                    board_budget=None if max_spawn is None
                    else max(0, int(max_spawn) - running_count),
                ),
            )
            # The memory guard below is never reached from here, so carry the
            # deferral reason onto the result: with the pool full AND the host
            # critical, an operator must see that a freed slot would not spawn
            # anything either.
            if pressure == "critical":
                result.memory_pressure = pressure
            return False, None
        remaining = max_in_progress - total_running
        if spawn_budget is None or spawn_budget > remaining:
            spawn_budget = remaining

    # Memory-pressure guard: a static cap can't see the host's actual state.
    # critical -> spawn nothing this tick; elevated -> at most one new worker.
    # Reclaim/promotion already ran, so bookkeeping stays live; deferred tasks
    # wait for a later tick. "unknown" imposes no restriction.
    if pressure == "critical":
        result.memory_pressure = pressure
        _kb._log.warning(
            "kanban dispatch: system memory pressure is critical; "
            "spawning no new workers this tick (deferred, not dropped)"
        )
        return False, None
    if pressure == "elevated":
        result.memory_pressure = pressure
        if spawn_budget is None or spawn_budget > 1:
            _kb._log.warning(
                "kanban dispatch: system memory pressure is elevated; "
                "limiting to at most 1 new worker this tick"
            )
            spawn_budget = 1
    return True, spawn_budget


def _lane_rows(conn: sqlite3.Connection, status: str) -> list[sqlite3.Row]:
    """Unclaimed rows of one lane in dispatch order."""
    return conn.execute(
        "SELECT id, assignee FROM tasks "
        f"WHERE status = '{status}' AND claim_lock IS NULL "
        "ORDER BY priority DESC, created_at ASC"
    ).fetchall()


def _any_spawnable_review(
    conn: sqlite3.Connection,
    review_rows: list[sqlite3.Row],
    *,
    board: Optional[str] = None,
    per_profile_cap: Optional[ProfileCaps] = None,
    per_profile_running: Optional[dict[str, int]] = None,
) -> bool:
    """Mirror review dispatch gates before reserving ready-lane capacity.

    Unimportable profiles fail open only when no allowlist is set. A
    review row that :func:`_dispatch_lane_task` would refuse this tick — its
    assignee already at the per-profile cap, or respawn-guarded — cannot
    consume the reservation, so it must not withhold capacity from an
    otherwise ready task (one such row would pin ``ready_budget`` to 0).
    """
    if not review_rows:
        return False
    profile_exists = _profile_exists_fn()
    running = per_profile_running or {}
    for row in review_rows:
        assignee = row["assignee"]
        if not assignee:
            continue
        if profile_exists is not None and not profile_exists(assignee):
            continue
        if per_profile_cap is not None and per_profile_cap.at_cap(assignee, running):
            continue
        if check_respawn_guard(conn, row["id"], lane="review", board=board) is None:
            return True
    return False


def _resolve_default_assignee(default_assignee: Optional[str]) -> Optional[str]:
    """``kanban.default_assignee`` when it names a real profile this home may
    claim (``kanban.dispatch_profiles`` gated, same predicate as the spawn
    gate). Otherwise ``None`` so an unassigned shared-board card is never
    written to. Profiles unimportable: trust the config if no allowlist is set
    (the downstream check still buckets a missing profile as nonspawnable),
    else ``None`` — the fail-closed gate claims nothing (#147531)."""
    name = (default_assignee or "").strip() or None
    if name:
        profile_exists = _profile_exists_fn()
        if profile_exists is not None and not profile_exists(name):
            return None
    return name


# The dispatch lock has been released here. Fire the tick observer strictly OUTSIDE the single-writer
# critical section (#56066 sweeper finding / #64231 disposition): a slow subscriber must never extend the
# lock hold and stall a sibling dispatcher's tick.
def _dispatch_once_locked(
    conn: sqlite3.Connection,
    *,
    spawn_fn=None,
    ttl_seconds: Optional[int] = None,
    dry_run: bool = False,
    max_spawn: Optional[int] = None,
    max_in_progress: Optional[int] = None,
    failure_limit: int = DEFAULT_FAILURE_LIMIT,
    stale_timeout_seconds: int = 0,
    board: Optional[str] = None,
    default_assignee: Optional[str] = None,
    max_in_progress_per_profile: Optional[int] = None,
    reconcile_orphans: bool = True,
    urgent_cfg: Optional[dict] = None,
) -> DispatchResult:
    """One dispatcher tick: reclaim stale/crashed running tasks, promote
    todo -> ready, then atomically claim each spawnable ready/review row and
    call ``spawn_fn(task, workspace_path, board=board) -> Optional[int]``, recording
    the PID so later ticks catch crashes before the TTL. Cap semantics:
    :func:`_tick_spawn_budget`."""
    result = DispatchResult()
    _run_reclaim_phase(
        conn, result, stale_timeout_seconds=stale_timeout_seconds,
        failure_limit=failure_limit, reconcile_orphans=reconcile_orphans, board=board,
    )
    # Admission gate (:func:`gateway_admission_hold`): the owner currently refuses every
    # new Kanban admission, so bookkeeping above still ran but nothing is claimed or
    # spawned — the work stays ready and the next attachable tick takes it.
    hold = gateway_admission_hold()
    if hold:
        result.admission_hold = hold
        return result
    may_spawn, spawn_budget = _tick_spawn_budget(
        conn, result, max_spawn=max_spawn, max_in_progress=max_in_progress, board=board,
        urgent_cfg=urgent_cfg,
    )
    if not may_spawn:
        # The tick is bound by a cap. Mirror the lane state onto the result, then
        # give the urgent lane its one chance to be spent: it is the only path
        # that admits ABOVE kanban.max_in_progress, and by construction it can
        # only be reached when the host cap is what stopped the normal lane.
        lane = result.capacity_hold.urgent_lane if result.capacity_hold is not None else None
        result.urgent_lane = lane
        if lane is not None and lane.free > 0:
            per_profile_cap, per_profile_running = _per_profile_admission_state(
                conn, max_in_progress_per_profile, board,
            )
            admitted = _urgent_burst_admissions(
                conn, result, lane,
                dry_run=dry_run, ttl_seconds=ttl_seconds, board=board,
                failure_limit=failure_limit, spawn_fn=spawn_fn,
                per_profile_cap=per_profile_cap,
                per_profile_running=per_profile_running,
                default_assignee=_resolve_default_assignee(default_assignee),
                max_in_progress=max_in_progress,
            )
            if admitted:
                # This tick DID spawn, so the host hold no longer describes what
                # stopped the dispatcher — leaving it set would make a productive
                # tick read as silent in describe_suppression() and to the stall
                # detector. The lane record on result.urgent_lane is where the
                # burst admission stays visible.
                result.capacity_hold = None
        return result

    ready_rows = _lane_rows(conn, "ready")
    # Review rows are enumerated up front so the budget split can see whether
    # review work exists at all.
    review_rows = _lane_rows(conn, "review") if review_dispatch_enabled() else []
    # Per-profile cap. Deferred tasks go to skipped_per_profile_capped, not
    # skipped_unassigned — "busy, retry later" differs from "needs routing".
    # Resolved BEFORE the review reservation so the reservation can see which
    # review rows the lane loop would refuse this tick. Same helper the urgent
    # lane uses, so the cap cannot be enforced differently on the two paths.
    # ``board`` is load-bearing (t_02893014): without it "other boards"
    # resolves against the DEFAULT board, so a non-default tick was blind to
    # default-board claims and double-counted its own running rows — the
    # 2026-12-25 2/1 over-admission. The claim that occupies the lane slot is
    # a synchronous ``ready -> running`` write, so the next board's census in
    # the same serial tick sees it the moment the ``board`` argument is right.
    per_profile_cap, per_profile_running = _per_profile_admission_state(
        conn, max_in_progress_per_profile, board,
    )
    # Review-lane reservation: the ready loop runs first and would otherwise
    # consume the ENTIRE shared budget, starving reviews under a sustained ready
    # backlog. When spawnable review work exists and there is any budget, hold
    # one slot back.
    ready_budget = spawn_budget
    if spawn_budget is not None and spawn_budget > 0 and _any_spawnable_review(
        conn, review_rows, board=board,
        per_profile_cap=per_profile_cap, per_profile_running=per_profile_running,
    ):
        ready_budget = max(spawn_budget - 1, 0)
    lane_kwargs: dict[str, Any] = dict(
        dry_run=dry_run, ttl_seconds=ttl_seconds, board=board,
        failure_limit=failure_limit, spawn_fn=spawn_fn,
        per_profile_cap=per_profile_cap, per_profile_running=per_profile_running,
    )
    default_assignee = _resolve_default_assignee(default_assignee)
    spawned = 0
    for row in ready_rows:
        if ready_budget is not None and spawned >= ready_budget:
            break
        row_assignee = row["assignee"]
        if not row_assignee:
            row_assignee = _kbda.fill_default_assignee(conn, row["id"], default_assignee, result, dry_run=dry_run)
            if not row_assignee:
                continue
        if _dispatch_lane_task(conn, row, row_assignee, result, lane="ready", **lane_kwargs):
            spawned += 1

    # A review agent (sdlc-review) approves (→ done) or requests changes
    # (→ ready/todo). Review spawns share max_spawn with ready tasks. The loop
    # checks the FULL shared ``spawn_budget`` — the reservation above caps the
    # ready lane, it grants no extra capacity here.
    for row in review_rows:
        if spawn_budget is not None and spawned >= spawn_budget:
            break
        if not row["assignee"]:
            result.skipped_unassigned.append(row["id"])
            continue
        if _dispatch_lane_task(conn, row, row["assignee"], result, lane="review", **lane_kwargs):
            spawned += 1
    if not spawned and per_profile_cap is not None and result.skipped_per_profile_capped:
        # Every spawnable card was deferred by the per-profile lane cap: the same
        # BUSY_HOST shape as a full host cap, reached through the LANE predicate
        # of ``scripts/kanban-dispatcher-liveness.sh`` instead of the host
        # counter. Name those lanes' own holders, so "at capacity" stays a
        # measurement here too and a dead lane holder is still visible.
        capped_lanes = {lane for (_tid, lane, _n) in result.skipped_per_profile_capped}
        # The lane cap counts running workers across every board, so the queue it
        # blocks is cross-board too (t_2c3f46a3 leg e).
        depth, oldest = ready_queue_backlog_cross_boards(conn, board)
        result.capacity_hold = CapacityHold(
            scope="lane",
            running=max(int(n) for (_tid, _lane, n) in result.skipped_per_profile_capped),
            cap=max(per_profile_cap.get(who, per_profile_cap.default) or 0
                    for (_tid, who, _n) in result.skipped_per_profile_capped),
            holders=[h for h in running_slot_holders(conn, board) if h.assignee in capped_lanes],
            ready_depth=depth, ready_oldest_age_s=oldest,
        )
    return result


def _positive_int(value: Any, default: int, *, minimum: int = 1) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed >= minimum else default


def _module_hermes_argv() -> list[str]:
    """Interpreter-bound Hermes CLI invocation (``hermes_cli.main`` is the
    console-script target — there is no top-level ``hermes`` package)."""
    return [sys.executable, "-m", "hermes_cli.main"]


def _absolute_hermes_path(path: str) -> str:
    """Return an absolute filesystem path for a resolved Hermes shim."""
    expanded = os.path.expanduser(path)
    return expanded if os.path.isabs(expanded) else os.path.abspath(expanded)


def _looks_like_path(value: str) -> bool:
    """Return true when a command override is an explicit path, not a name."""
    expanded = os.path.expanduser(value)
    return (
        expanded.startswith("~")
        or os.path.isabs(expanded)
        or bool(os.path.dirname(expanded))
        or "\\" in expanded
        or bool(re.match(r"^[A-Za-z]:", expanded))
    )


def _is_windows_batch_shim(path: str) -> bool:
    """Return true for Windows shell/batch shims that should not be argv[0]."""
    return path.lower().endswith((".cmd", ".bat"))


def _path_search_names(command: str) -> list[str]:
    """Return executable names to try for an unqualified command."""
    if not _kb._IS_WINDOWS or os.path.splitext(command)[1]:
        return [command]
    raw = os.environ.get("PATHEXT") or ".COM;.EXE;.BAT;.CMD"
    return [command + ext for ext in raw.split(";") if ext]


def _safe_which_no_cwd(command: str) -> Optional[str]:
    """Resolve a bare command from PATH without implicit current-dir search.

    On Windows ``shutil.which`` may search the current directory before PATH
    for bare names — unsafe for a dispatcher. Only explicit PATH entries are
    considered; empty / ``.`` entries are skipped.
    """
    for raw_dir in os.environ.get("PATH", "").split(os.pathsep):
        if not raw_dir or raw_dir == ".":
            continue
        directory = os.path.expanduser(raw_dir)
        for name in _path_search_names(command):
            candidate = os.path.join(directory, name)
            if os.path.isfile(candidate) and (_kb._IS_WINDOWS or os.access(candidate, os.X_OK)):
                return candidate
    return None


def _hermes_path_argv(path: str) -> list[str]:
    """argv for a resolved Hermes executable path. Windows batch shims
    (``.cmd``/``.bat``) are unsafe as argv[0] because the argument vector
    includes task-derived values; prefer the module form."""
    if _kb._IS_WINDOWS and _is_windows_batch_shim(path):
        return _module_hermes_argv()
    return [_absolute_hermes_path(path)]


def _resolve_hermes_argv() -> list[str]:
    """Resolve the ``hermes`` invocation as argv for ``Popen``: ``$HERMES_BIN``
    (path-like -> absolute; bare names keep PATH semantics, never a
    same-directory file), then the running interpreter's ``sys.executable -m
    hermes_cli.main`` (exactly this install; also covers shim-less cron,
    systemd ``User=``, launchd), then ``which("hermes")`` (Windows: safe PATH
    search, batch shims fall back to the module form) only when ``hermes_cli``
    is not importable. The module argv must win over PATH: a PATH-first lookup
    lets an attacker-planted ``hermes`` shadow the running install (#111569).
    Mirrors ``gateway.run._resolve_hermes_bin``; local because ``hermes_cli``
    sits below ``gateway`` in the dependency order.
    """
    import importlib.util
    import shutil

    env_bin = os.environ.get("HERMES_BIN", "").strip()
    if env_bin:
        if _looks_like_path(env_bin):
            return _hermes_path_argv(env_bin)
        resolved_env_bin = _safe_which_no_cwd(env_bin)
        if resolved_env_bin:
            return _hermes_path_argv(resolved_env_bin)
        return _module_hermes_argv()

    try:
        if importlib.util.find_spec("hermes_cli") is not None:
            return _module_hermes_argv()
    except Exception:
        pass

    hermes_bin = _safe_which_no_cwd("hermes") if _kb._IS_WINDOWS else shutil.which("hermes")
    if hermes_bin:
        return _hermes_path_argv(hermes_bin)
    return _module_hermes_argv()


def _worker_terminal_timeout_env(
    max_runtime_seconds: Optional[int],
    current_timeout: Optional[str],
) -> Optional[str]:
    """Return a worker-scoped TERMINAL_TIMEOUT override, if needed.

    When ``max_runtime_seconds`` exceeds the terminal tool's default timeout,
    raise only the child's default so a long command isn't killed by the
    generic terminal default first.
    """
    if max_runtime_seconds is None:
        return None
    try:
        runtime = int(max_runtime_seconds)
    except (TypeError, ValueError):
        return None
    if runtime <= 0:
        return None

    desired = max(1, runtime - KANBAN_TERMINAL_TIMEOUT_GRACE_SECONDS)
    try:
        existing = int(str(current_timeout).strip()) if current_timeout else 0
    except (TypeError, ValueError):
        existing = 0
    if existing >= desired:
        return None
    return str(desired)


@contextlib.contextmanager
def _worker_profile_scope(hermes_home: str):
    """Bind an assigned profile's whole runtime scope (home, secrets, terminal policy) for one
    dispatch-side read or spawn-env build.

    The dispatcher runs detached from any turn, so nothing binds a profile for it: ``load_config``,
    the toolset probes' ``get_secret`` reads and ``build_subprocess_env``'s passthrough resolution
    all fall back to the LAUNCH profile's ambient ``os.environ`` / ``TERMINAL_*``. Binding was
    previously conditional on ``is_multiplex_active()``, so on a single-profile host a worker for
    profile B was built entirely from the dispatcher's own environment.

    Home, secrets and terminal policy always move together: the spawned child only submits the
    claim to the assignee's own gateway, which runs the turn (and, if the child starts it, gets
    the assignee's own secrets from ``served_profile_child_env``).

    The secret mapping is never widened: a profile that is not this process's own home gets its own
    ``.env`` + external sources ONLY, while the launch home keeps its established
    env-over-``.env`` precedence (``launch_secret_scope``) so systemd / ``op run`` injection still
    resolves for a standalone dispatcher.
    """
    from agent.runtime_scope import bind_profile_scope
    with bind_profile_scope(hermes_home, hydrate_secrets=False):
        yield


def _resolve_worker_cli_toolsets(hermes_home: Optional[str]) -> Optional[list[str]]:
    """Return the assigned profile's effective CLI toolsets for a worker.

    Resolved at dispatch time and passed as an explicit ``--toolsets`` pin so
    worker startup cannot fall back to a stale root/active-profile config or a
    profile whose top-level ``toolsets`` is only the kanban orchestrator
    surface. ``model_tools`` still appends the task-scoped kanban lifecycle
    tools when ``HERMES_KANBAN_TASK`` is set.
    """
    if not hermes_home:
        return None
    try:
        from hermes_cli.config import load_config
        from tools.toolsets import _get_platform_tools

        with _worker_profile_scope(hermes_home):
            cfg = load_config()
            toolsets = sorted(_get_platform_tools(cfg, "cli"))
        return toolsets or None
    except Exception as exc:
        _kb._log.debug(
            "kanban worker: could not resolve CLI toolsets for HERMES_HOME=%r (%s)",
            hermes_home,
            exc,
        )
        return None


_retagged_workspace_roots: set[str] = set()

def _retag_legacy_worker_sessions(workspaces_root_path: str) -> None:
    """Reclaim pre-tag worker rows in state.db so they leave the session lists.

    Best-effort: the durable gate is ``state_meta`` in
    ``retag_worker_sessions``; the in-process set avoids reopening
    state.db on every spawn. A tick must never fail because a session DB was
    busy or missing.
    """
    if workspaces_root_path in _retagged_workspace_roots:
        return
    try:
        from persistence_assembly import open_persistence, profile_scope

        # Inside the gateway the dispatcher shares the process's store for the profile, not one more
        # writer connection on the same state.db (#100896).
        store = open_persistence(profile_scope())
        try:
            store.sessions.retag_worker_sessions(workspaces_root_path)
        finally:
            store.close()
        _retagged_workspace_roots.add(workspaces_root_path)
    except Exception as exc:
        _kb._log.debug("kanban worker: legacy session retag skipped (%s)", exc)


def _worker_argv(task: Task, profile_arg: str, hermes_home: Optional[str]) -> list[str]:
    """The profile owner executes; this subprocess only waits for its receipt. ``-P``: cwd is the
    task workspace, and a Hermes worktree there must not shadow the tree pinned on PYTHONPATH."""
    return [sys.executable, "-P", "-m", "hermes_cli.kanban_worker_client"]


def _restart_safe_worker_argv(task: Task, command: list[str]) -> list[str]:
    """Wrap a systemd-hosted dispatcher's worker in the shared restart-safe scope.

    Kanban workers are long-lived agentic runs that outlive the dispatcher
    tick, so they never take cron's degraded mode under the managed gateway:
    ``require_restart_safe_scope=True`` makes the helper raise
    ``RestartSafeScopeUnavailable`` there (an infrastructure spawn failure the
    dispatcher does not charge to the card). Under any other systemd unit
    (``Type=oneshot`` dispatch timers, #113612) ``outlives_parent=True`` gets the
    worker its own scope so the unit's cgroup teardown cannot kill it.
    """
    from gateway.systemd_scope import restart_safe_gateway_child_argv

    if task.current_run_id is None:
        # Outside managed systemd this is harmless, but a managed dispatch must
        # never mint an untraceable worker.  Check topology through the shared
        # helper first, using a placeholder suffix that cannot be launched.
        dispatch = restart_safe_gateway_child_argv(
            command,
            unit_suffix=f"kanban-{task.id}-run-missing",
            require_restart_safe_scope=True,
            outlives_parent=True,
        )
        if dispatch.mode != "in_process":
            raise RuntimeError(
                "cannot create restart-safe systemd scope for Kanban worker: "
                "the claimed task has no current run id"
            )
        return command

    return restart_safe_gateway_child_argv(
        command,
        unit_suffix=f"kanban-{task.id}-run-{task.current_run_id}",
        require_restart_safe_scope=True,
        outlives_parent=True,
    ).argv


def _default_spawn(task: Task, workspace: str, *, board: Optional[str] = None) -> Optional[int]:
    """Fire-and-forget worker client (``-m hermes_cli.kanban_worker_client``) for the claim.

    Returns the child's PID so the dispatcher can detect crashes before the
    claim TTL expires; completion is still observed via the worker's own
    ``complete`` / ``block`` transitions. ``board`` pins the child's
    ``HERMES_KANBAN_DB`` / ``HERMES_KANBAN_BOARD`` / workspaces_root to the
    board the task was claimed from, so workers cannot see other boards.
    """
    if not task.assignee:
        raise ValueError(f"task {task.id} has no assignee")
    from hermes_cli.kanban_worker_preflight import refuse_unresolved_model
    refuse_unresolved_model(task, workspace, board)  # raises before a worker exists when no model can

    from hermes_cli.profiles import normalize_profile_name, resolve_profile_env

    profile_arg = normalize_profile_name(task.assignee)

    from agent.secret_scope import is_multiplex_active
    from hermes_cli.kanban_worker_env import worker_client_env
    from terminal_backends.local import _is_routed_home, build_subprocess_env

    try:
        profile_home = resolve_profile_env(profile_arg)
    except FileNotFoundError:
        # No profile dir (isolated test fixtures) — the CLI resolves it from
        # HERMES_PROFILE (set below) instead.
        profile_home = None

    # Scrub for a ROUTED home, not only under multiplex: the authority test is "does this worker act
    # for another profile", exactly as served_profile_child_env decides it (terminal_backends/local.py).
    # Gating on the gateway-wide flag left B's worker inheriting the dispatcher's own OPENAI_API_KEY and
    # systemd-injected tokens on every single-profile host.
    routed = bool(profile_home) and _is_routed_home(profile_home)
    # build_subprocess_env's secret scrub resolves terminal.env_passthrough vars through get_secret(),
    # which without a bound scope reads the LAUNCH profile's ambient environment for a worker spawned
    # on B's behalf (and raises under multiplex) — so bind B's whole scope around the build.
    with (_worker_profile_scope(profile_home) if profile_home
          else contextlib.nullcontext()):
        env = build_subprocess_env(
            scrub_secrets=is_multiplex_active() or routed,
            inherit_profile_home=True,
        )
    # For another profile, host plumbing only: a gateway the client cold-starts gets this env plus the
    # assignee's secrets, which replace values but never remove one (kanban_worker_env).
    if routed:
        env = worker_client_env(env, profile_home)
    # The dispatcher is detached from every conversation; its worker must never
    # inherit routing mirrored by a previous gateway turn.
    from gateway.session_context import _VAR_MAP
    for key in _VAR_MAP:
        env.pop(key, None)

    # Inject HERMES_HOME so the worker reads the profile-scoped config.yaml:
    # without it the child's get_hermes_home() falls back to the DEFAULT
    # profile root because `hermes -p` applies its override before
    # hermes_constants is imported.
    if profile_home:
        env["HERMES_HOME"] = profile_home
    if task.tenant:
        env["HERMES_TENANT"] = task.tenant
    env["HERMES_KANBAN_TASK"] = task.id
    env["HERMES_KANBAN_WORKSPACE"] = workspace
    # Tag the session `kanban` so session-browsing surfaces filter it out by
    # source instead of rendering one sidebar row per attempt.
    env["HERMES_SESSION_SOURCE"] = "kanban"
    # TERMINAL_CWD takes precedence over process cwd in file_tools and
    # build_context_files_prompt; without it relative writes land in the gateway
    # user's home and workers load the gateway's AGENTS.md. file_tools rejects
    # relative / sentinel values, so only set a real absolute directory.
    # Pin TERMINAL_CWD to the task's workspace so the worker's file tools and context-file loader anchor on
    # the workspace, not whatever cwd the dispatching gateway happened to export. The worker subprocess is
    # already launched with cwd=workspace, but TERMINAL_CWD takes precedence over the process cwd in both
    # file_tools._resolve_base_dir (#41312 — relative write_file paths were landing in the gateway user's
    # home) and build_context_files_prompt (#34619 — workers loaded the dispatching gateway's AGENTS.md
    # instead of the task's). Setting it to the workspace fixes both: the workspace is where the task's work
    # actually happens.
    if workspace and os.path.isabs(workspace) and os.path.isdir(workspace):
        env["TERMINAL_CWD"] = workspace
    if task.branch_name:
        env["HERMES_KANBAN_BRANCH"] = task.branch_name
    if task.current_run_id is not None:
        env["HERMES_KANBAN_RUN_ID"] = str(task.current_run_id)
    if task.claim_lock:
        env["HERMES_KANBAN_CLAIM_LOCK"] = task.claim_lock
    # Goal-loop mode (Ralph-style /goal judge loop in cli.py quiet-mode path).
    # Only set when enabled so non-goal tasks keep a clean env.
    if task.goal_mode:
        env["HERMES_KANBAN_GOAL_MODE"] = "1"
        if task.goal_max_turns is not None:
            env["HERMES_KANBAN_GOAL_MAX_TURNS"] = str(int(task.goal_max_turns))
    for var in ("TERMINAL_TIMEOUT", "TERMINAL_MAX_FOREGROUND_TIMEOUT"):
        override = _worker_terminal_timeout_env(task.max_runtime_seconds, env.get(var))
        if override is not None:
            env[var] = override
    # Pin the board DB + workspaces root so the worker's kanban paths still
    # match after `hermes -p` rewrites HERMES_HOME (symlink / Docker layouts).
    env["HERMES_KANBAN_DB"] = str(_kb.kanban_db_path(board=board))
    env["HERMES_KANBAN_WORKSPACES_ROOT"] = str(_kb.workspaces_root(board=board))
    # Board slug — defense-in-depth pin if a path is resolved without the
    # DB / workspaces env vars.
    env["HERMES_KANBAN_BOARD"] = _kb._normalize_board_slug(board) or _kb.get_current_board()
    # kanban_comment reads HERMES_PROFILE for its default author; `-p` alone
    # doesn't set the env var.
    env["HERMES_PROFILE"] = profile_arg
    # This is the grant boundary: the dispatcher assigned this new worker's task. HERMES_TUI: older
    # hermes builds on PATH predate `--cli`'s precedence.
    from agent.delegation_context import DELEGATED_CHILD_ENV_MARKER
    env.pop(DELEGATED_CHILD_ENV_MARKER, None)
    env.pop("HERMES_TUI", None)

    cmd = _worker_argv(task, profile_arg, env.get("HERMES_HOME"))
    # The worker is `-m hermes_cli.kanban_worker_client` with no console-script bootstrap, and the scrub
    # above strips our PYTHONPATH entries, so a PYTHONPATH-launched dispatcher's child died on
    # `No module named 'hermes_cli'` (#112729). Pinned last, after every other env decision.
    from cron.scheduler_worker_env import anchor_pythonpath, pin_hermes_tree_on_pythonpath
    env = anchor_pythonpath(pin_hermes_tree_on_pythonpath(env, Path(project_root_str())))
    # A worker spawned by a managed systemd gateway must leave the gateway's cgroup before startup, or
    # restarting the service kills it mid-handoff. Assignee's scope: its .env may lower the memory limit.
    with (_worker_profile_scope(profile_home) if profile_home else contextlib.nullcontext()):
        cmd = _restart_safe_worker_argv(task, cmd)
    from gateway.systemd_scope import systemd_user_bus_env
    env = systemd_user_bus_env(env)
    log_f = _open_worker_log(task, board)
    from hermes_cli.kanban_worker_log import record_spawn_log_offset
    record_spawn_log_offset(task.id, board, os.fstat(log_f.fileno()).st_size)
    try:
        proc = subprocess.Popen(
            cmd, cwd=workspace if os.path.isdir(workspace) else None,
            stdin=subprocess.DEVNULL, stdout=log_f, stderr=subprocess.STDOUT, env=env,
            start_new_session=True,  # detached-spawn: ok — restart-safe kanban worker, must survive the dispatcher
            creationflags=subprocess.CREATE_NO_WINDOW if _kb._IS_WINDOWS else 0,
        )
    except FileNotFoundError:
        log_f.close()
        raise RuntimeError(
            "`hermes` executable not found on PATH. "
            "Install Hermes Agent or activate its venv before running the kanban dispatcher."
        )
    # Intentionally NOT closing log_f: the child keeps writing after return;
    # the OS-level FD stays open in the child until it exits.
    if _kb._IS_WINDOWS:
        _live_worker_procs[proc.pid] = proc
    return proc.pid


# ---------------------------------------------------------------------------
# Long-lived dispatcher daemon
# ---------------------------------------------------------------------------

def run_daemon(
    *,
    interval: float = 60.0,
    max_spawn: Optional[int] = None,
    failure_limit: int = DEFAULT_FAILURE_LIMIT,
    stop_event=None,
    on_tick=None,
) -> None:
    """Run the dispatcher in a loop until interrupted.

    Calls :func:`dispatch_once` every ``interval`` seconds; exits cleanly on
    SIGINT / SIGTERM so it is systemd-friendly. ``stop_event`` and ``on_tick``
    are test hooks. Each tick resolves every ``kanban.*`` cap exactly like
    the gateway dispatcher and ``hermes kanban dispatch`` — the standalone
    daemon must not be the one uncapped entry point.
    """
    import threading

    if stop_event is None:
        stop_event = threading.Event()

    def _handle(_signum, _frame):
        stop_event.set()

    # Install handlers only on the main thread — tests call this inline from
    # worker threads and signal() would raise there.
    if threading.current_thread() is threading.main_thread():
        for sig_name in ("SIGINT", "SIGTERM"):
            sig = getattr(signal, sig_name, None)
            if sig is not None:
                with contextlib.suppress(ValueError, OSError):
                    signal.signal(sig, _handle)

    while not stop_event.is_set():
        try:
            # Re-resolved every tick (config load is mtime-cached) so operator
            # edits apply without a restart.
            caps = resolve_dispatch_caps(max_spawn)
            with contextlib.closing(_kbc.connect()) as conn:
                res = dispatch_once(conn, failure_limit=failure_limit, **caps)
            if on_tick is not None:
                with contextlib.suppress(Exception):
                    on_tick(res)
        except Exception:
            # Don't let any single tick kill the daemon.
            import traceback
            traceback.print_exc()
        stop_event.wait(timeout=interval)


# Late-bound origin namespace (see module docstring); imported LAST so this
# module is fully populated before ``kanban_db`` imports from it.
from hermes_cli import kanban_db as _kb
from hermes_cli import kanban_db_connect as _kbc
from hermes_cli import kanban_db_default_assignee as _kbda
from hermes_cli import kanban_db_workspace as _kbw
# Sibling import is last too: ``kanban_db_respawn_guard`` defers its own
# ``_kb`` import, so this binds even while ``kanban_db`` is mid-import, and it
# keeps ``kanban_db_dispatch.check_respawn_guard`` patchable for tests.
from hermes_cli.kanban_db_respawn_guard import _record_rate_limit_reset, check_respawn_guard
