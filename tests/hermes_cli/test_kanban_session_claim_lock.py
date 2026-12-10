"""In-session claims bind a stable ``host:session:<sid>`` lock, not a transient CLI pid.

A card claimed from inside an agent session (``HERMES_SESSION_ID`` + the
``HERMES_SESSION_OWNER_PID`` the agent host publishes for its child processes)
used to lock to ``host:<cli-pid>``: the CLI exits at once, so every later
heartbeat or completion comes from a different pid, can never match the lock,
and is refused (``heartbeat`` False, ``complete`` stale). With no
``worker_pid`` either, ``release_stale_claims`` cannot take the
``_extend_live_stale_claim`` path and always reclaims at TTL, re-dispatching a
card that is actively being worked.

The fix (decision of 2026-12-09, t_3ac9eb79):
* in-session claims record ``host:session:<session_id>`` + the owner process
  (gateway / CLI chat) as ``worker_pid`` with its start-time fingerprint;
* heartbeat/complete from the SAME session present the same lock and succeed;
* a completion from a DIFFERENT session is still refused, with an actionable
  error naming the current lock, the run that holds it and the recovery;
* claims outside a session (dispatcher, raw shell, host-context claims where
  the owner pid IS this process) keep the historical ``host:pid`` behaviour.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc


@pytest.fixture
def conn(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    for var in ("HERMES_SESSION_ID", "HERMES_SESSION_OWNER_PID",
                "HERMES_KANBAN_TASK", "HERMES_KANBAN_RUN_ID", "HERMES_KANBAN_CLAIM_LOCK"):
        monkeypatch.delenv(var, raising=False)
    db_path = kb.kanban_db_path(board="default")
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))
    kb.init_db()
    with kbc.connect() as c:
        yield c


@pytest.fixture
def owner_proc():
    """A live, kill-safe stand-in for the session's owner process.

    PID 2 (kthreadd): always alive, kernel-owned (signals from us are
    ineffective), and readable by psutil for a start-time fingerprint. A real
    ``subprocess.Popen`` can't be used here — the repo's live-system guard
    inspects every Popen and trips the home-I/O tripwire.
    """
    assert kb._pid_alive(2), "expected PID 2 (kthreadd) alive on Linux"
    return 2


@pytest.fixture
def dead_pid():
    """A currently-unallocated pid — guaranteed dead (no spawn, guard-safe)."""
    with open("/proc/sys/kernel/pid_max") as f:
        pid_max = int(f.read().strip())
    for cand in range(pid_max - 1, pid_max - 200, -1):
        if not kb._pid_alive(cand):
            return cand
    pytest.skip("no free pid slot found near pid_max")


def _in_session(monkeypatch, sid: str, owner_pid: int) -> None:
    """Simulate a fresh ``hermes kanban`` CLI subprocess of session ``sid``.

    The transient-CLI session bridge only engages when the owner pid differs
    from this process (inside the owner host itself a leftover
    HERMES_SESSION_ID must NOT produce session claims — the dispatcher lives
    there), so every test claims a pid that is not ours via ``_not_this_pid``.
    """
    monkeypatch.setenv("HERMES_SESSION_ID", sid)
    monkeypatch.setenv("HERMES_SESSION_OWNER_PID", str(owner_pid))


def _not_this_pid(monkeypatch, offset: int = 1000) -> int:
    """Pretend this call comes from a transient CLI, not the owner host.

    Patches ``os.getpid`` with a captured real pid (never a self-referential
    lambda) for the remainder of the test.
    """
    real = os.getpid()
    monkeypatch.setattr(kb.os, "getpid", lambda: real + offset)
    return real


def _expire_claim(conn, tid: str) -> None:
    """Deterministically push the claim's TTL into the past (int-second clock)."""
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET claim_expires = ? WHERE id = ?",
                     (int(time.time()) - 5, tid))


def test_in_session_claim_records_session_lock_and_owner(conn, monkeypatch, owner_proc):
    _in_session(monkeypatch, "sess-A", owner_proc)
    _not_this_pid(monkeypatch)
    tid = kb.create_task(conn, title="in-session", assignee="coder")
    task = kb.claim_task(conn, tid)
    assert task is not None
    assert task.claim_lock == f"{kb._host_prefix()}session:sess-A"
    row = conn.execute("SELECT worker_pid, worker_started_at FROM tasks WHERE id = ?",
                       (tid,)).fetchone()
    assert row["worker_pid"] == owner_proc
    assert row["worker_started_at"]  # start-time fingerprint recorded
    kinds = [r["kind"] for r in conn.execute(
        "SELECT kind FROM task_events WHERE task_id = ? ORDER BY id", (tid,))]
    assert "session_owner_bound" in kinds


def test_in_session_claim_survives_past_ttl_while_owner_alive_and_active(conn, monkeypatch, owner_proc):
    _in_session(monkeypatch, "sess-A", owner_proc)
    _not_this_pid(monkeypatch)
    tid = kb.create_task(conn, title="survivor", assignee="coder")
    assert kb.claim_task(conn, tid) is not None
    _expire_claim(conn, tid)
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET last_heartbeat_at = ? WHERE id = ?",
                     (int(time.time()), tid))
    assert kb.release_stale_claims(conn) == 0
    row = conn.execute("SELECT status, claim_lock FROM tasks WHERE id = ?", (tid,)).fetchone()
    assert row["status"] == "running"
    assert row["claim_lock"] == f"{kb._host_prefix()}session:sess-A"
    kinds = [r["kind"] for r in conn.execute(
        "SELECT kind FROM task_events WHERE task_id = ? ORDER BY id", (tid,))]
    assert "claim_extended" in kinds
    assert "reclaimed" not in kinds


def test_in_session_claim_reclaimed_when_owner_dead(conn, monkeypatch, dead_pid):
    _in_session(monkeypatch, "sess-A", dead_pid)
    _not_this_pid(monkeypatch)
    tid = kb.create_task(conn, title="owner-gone", assignee="coder")
    assert kb.claim_task(conn, tid) is not None
    _expire_claim(conn, tid)
    assert kb.release_stale_claims(conn) == 1
    reclaimed = kb.get_task(conn, tid)
    assert reclaimed is not None and reclaimed.status == "ready"


def test_in_session_claim_reclaimed_after_heartbeat_backstop(conn, monkeypatch, owner_proc):
    _in_session(monkeypatch, "sess-A", owner_proc)
    _not_this_pid(monkeypatch)
    tid = kb.create_task(conn, title="wedged-session", assignee="coder")
    assert kb.claim_task(conn, tid) is not None
    _expire_claim(conn, tid)
    stale_hb = int(time.time()) - kb.DEFAULT_CLAIM_HEARTBEAT_MAX_STALE_SECONDS - 60
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET last_heartbeat_at = ? WHERE id = ?", (stale_hb, tid))
    assert kb.release_stale_claims(conn) == 1
    reclaimed = kb.get_task(conn, tid)
    assert reclaimed is not None and reclaimed.status == "ready"
    # The sacrificial owner survived — reclaim SIGTERMs tracked workers, and a
    # session owner is reclaimed through the same path, so it may be gone by
    # the time we look; killing it here is teardown's job either way.


def test_same_session_heartbeat_and_complete_succeed(conn, monkeypatch, owner_proc):
    _in_session(monkeypatch, "sess-A", owner_proc)
    _not_this_pid(monkeypatch)
    tid = kb.create_task(conn, title="same-session", assignee="coder")
    assert kb.claim_task(conn, tid) is not None
    # A later CLI invocation of the SAME session runs under yet another pid —
    # the original defect: the heartbeat could never match the stored lock.
    prev = os.getpid()  # the transient-CLI pid installed by _not_this_pid
    monkeypatch.setattr(kb.os, "getpid", lambda: prev + 2000)
    assert kb.heartbeat_claim(conn, tid) is True
    # ...and the completion is ownership-proved by the session lock, closing
    # the session's own run rather than refusing under the live owner pid.
    assert kb.complete_task(conn, tid, result="done from the owning session") is True
    task = kb.get_task(conn, tid)
    assert task is not None and task.status == "done"


def test_same_session_request_review_succeeds(conn, monkeypatch, owner_proc):
    _in_session(monkeypatch, "sess-A", owner_proc)
    _not_this_pid(monkeypatch)
    tid = kb.create_task(conn, title="review-me", assignee="coder")
    assert kb.claim_task(conn, tid) is not None
    prev = os.getpid()  # the transient-CLI pid installed by _not_this_pid
    monkeypatch.setattr(kb.os, "getpid", lambda: prev + 2000)
    assert kb.request_review(conn, tid, summary="needs eyes") is True
    task = kb.get_task(conn, tid)
    assert task is not None and task.status == "review"


def test_other_session_complete_refused_with_actionable_error(conn, monkeypatch, owner_proc):
    _in_session(monkeypatch, "sess-A", owner_proc)
    _not_this_pid(monkeypatch)
    tid = kb.create_task(conn, title="foreign", assignee="coder")
    assert kb.claim_task(conn, tid) is not None
    run_id = kb._current_run_id(conn, tid)
    assert run_id is not None
    _in_session(monkeypatch, "sess-B", owner_proc)
    with pytest.raises(kb.LiveClaimError) as exc:
        kb.complete_task(conn, tid, result="wrong session")
    msg = str(exc.value)
    assert "session:sess-A" in msg          # the lock that currently holds the card
    assert f"run {run_id}" in msg           # the run that holds it
    assert "reclaim" in msg                 # the recovery command
    task = kb.get_task(conn, tid)
    assert task is not None and task.status == "running"


def test_no_session_claim_lock_unchanged(conn):
    """Raw shell / dashboard claims keep the historical host:pid lock with no owner pid."""
    tid = kb.create_task(conn, title="plain", assignee="coder")
    task = kb.claim_task(conn, tid)
    assert task is not None
    assert task.claim_lock == f"{kb._host_prefix()}{os.getpid()}"
    assert task.worker_pid is None
    assert kb.heartbeat_claim(conn, tid) is True


def test_host_context_claim_is_not_a_session_claim(conn, monkeypatch):
    """A claim made inside the host process (dispatcher tick in the gateway)
    must keep host:pid even though the host's own env carries a leftover
    HERMES_SESSION_ID + HERMES_SESSION_OWNER_PID == its own pid."""
    monkeypatch.setenv("HERMES_SESSION_ID", "sess-leftover")
    monkeypatch.setenv("HERMES_SESSION_OWNER_PID", str(os.getpid()))
    tid = kb.create_task(conn, title="dispatcher-like", assignee="coder")
    task = kb.claim_task(conn, tid)
    assert task is not None
    assert task.claim_lock == f"{kb._host_prefix()}{os.getpid()}"
    assert task.worker_pid is None


def test_foreign_completion_proceeds_once_session_claim_is_stale(conn, monkeypatch, dead_pid):
    """Owner vanished -> the session claim protects nothing (same semantics as
    a dead dispatcher worker): a foreign completion is allowed, not refused."""
    _in_session(monkeypatch, "sess-A", dead_pid)
    _not_this_pid(monkeypatch)
    tid = kb.create_task(conn, title="dead-own", assignee="coder")
    assert kb.claim_task(conn, tid) is not None
    _in_session(monkeypatch, "sess-B", dead_pid)
    assert kb.complete_task(conn, tid, result="recovered") is True
    task = kb.get_task(conn, tid)
    assert task is not None and task.status == "done"


def test_dispatcher_tick_in_session_env_locks_as_process(conn, monkeypatch, dead_pid,
                                                         all_assignees_spawnable):
    """A dispatcher tick launched from a session terminal inherits the session
    env, but the worker it spawns must be locked as a PROCESS: the reclaim
    kill then signals the spawned worker, never the shared session host
    (t_3ac9eb79, spawn-lane regression)."""
    from hermes_cli import kanban_db_dispatch as kbd
    _in_session(monkeypatch, "sess-dispatch", dead_pid)  # env the tick inherited
    tick_pid = _not_this_pid(monkeypatch) + 1000          # transient CLI tick
    tid = kb.create_task(conn, title="dispatched", assignee="coder")
    claimed = kbd.dispatch_once(conn, spawn_fn=lambda task, ws, board: dead_pid, board=None)
    assert tid in [t for t, _a, _w in claimed.spawned]
    task = kb.get_task(conn, tid)
    assert task is not None and task.claim_lock == f"{kb._host_prefix()}{tick_pid}"
    assert not kb.is_session_claim(task.claim_lock)
    assert task.worker_pid == dead_pid
    # And the reclaim of that dispatched worker goes down the WORKER path
    # (dead worker reclaimed cleanly) — the session-owner kill guard must not
    # swallow spawned-worker kills. Proven directly at the guard:
    _expire_claim(conn, tid)
    assert kb.release_stale_claims(conn) == 1
    reclaimed = kb.get_task(conn, tid)
    assert reclaimed is not None and reclaimed.status == "ready"
    signalled: list[int] = []
    spy = lambda pid, sig: signalled.append(pid)
    fp = kbd._process_fingerprint(2)  # live, fingerprintable, signal-harmless
    info = kbd._terminate_reclaimed_worker(
        2, f"{kb._host_prefix()}999999", signal_fn=spy, started_at=fp)
    assert 2 in signalled and info.get("host_local") and not info.get("session_owner")
    signalled.clear()
    info = kbd._terminate_reclaimed_worker(
        2, f"{kb._host_prefix()}session:sess-X", signal_fn=spy, started_at=fp)
    assert signalled == [] and info.get("session_owner") is True


# ---------------------------------------------------------------------------
# Max-runtime enforcement must never signal a session claim's owner
# (t_3e31d272, review verdict on 0a8abcc7f1).
#
# ``enforce_max_runtime`` selects running cards with ``max_runtime_seconds``
# and a ``worker_pid`` filtered only by the host prefix: a session claim
# ``host:session:<sid>`` passes, and its worker_pid is the session's HOST
# process — the gateway itself, or the operator's CLI chat. Pre-fix the
# enforcer SIGTERM'd it, waited 5 s, then SIGKILL'd it: the whole gateway
# died (48 of 161 default-board cards in the prior 7 days carry
# ``max_runtime_seconds``).
# ---------------------------------------------------------------------------

def _backdate_run(conn, tid: str, seconds: int = 3600) -> None:
    """Push both start stamps into the past so elapsed > max_runtime_seconds
    under the per-attempt runtime model (active run row, else tasks.started_at)."""
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET started_at = started_at - ? WHERE id = ?",
                     (seconds, tid))
        conn.execute("UPDATE task_runs SET started_at = started_at - ? WHERE task_id = ?",
                     (seconds, tid))


def test_max_runtime_never_signals_session_owner(conn, monkeypatch, owner_proc):
    """@hermes's review probe, made permanent.

    RED on 0a8abcc7f1: ``session owner signalled: [(2, SIGTERM), (2, SIGKILL)]``.
    """
    from hermes_cli import kanban_db_dispatch as kd
    _in_session(monkeypatch, "probe-sess", owner_proc)
    _not_this_pid(monkeypatch)
    sent: list[tuple[int, int]] = []
    tid = kb.create_task(conn, title="probe", assignee="x", max_runtime_seconds=1)
    assert kb.claim_task(conn, tid) is not None
    row = conn.execute("SELECT claim_lock, worker_pid FROM tasks WHERE id=?", (tid,)).fetchone()
    assert ":session:" in row["claim_lock"], row["claim_lock"]
    assert int(row["worker_pid"]) == owner_proc
    _backdate_run(conn, tid)
    timed_out = kd.enforce_max_runtime(conn, signal_fn=lambda pid, sig: sent.append((pid, sig)))
    assert not [s for s in sent if s[0] == owner_proc], f"session owner signalled: {sent}"
    # The card still books timed_out and returns to its source phase — only the
    # signal is gone. A late completion from the surviving session is fenced by
    # the stale-lock refusal shipped with 0a8abcc7f1.
    assert tid in timed_out
    task = kb.get_task(conn, tid)
    assert task is not None and task.status == "ready"
    kinds = [r["kind"] for r in conn.execute(
        "SELECT kind FROM task_events WHERE task_id = ? ORDER BY id", (tid,))]
    assert "timed_out" in kinds


def test_max_runtime_dead_session_owner_reclaims_without_signal(conn, monkeypatch, dead_pid):
    """Sibling: owner already DEAD when max runtime hits. Nothing may be signalled
    — not even the dead pid (the crash sweep normally reclaims first; if the
    enforcer wins the race it must still lay no hand on the owner)."""
    from hermes_cli import kanban_db_dispatch as kd
    _in_session(monkeypatch, "sess-dead", dead_pid)
    _not_this_pid(monkeypatch)
    sent: list[tuple[int, int]] = []
    tid = kb.create_task(conn, title="dead-owner", assignee="x", max_runtime_seconds=1)
    assert kb.claim_task(conn, tid) is not None
    row = conn.execute("SELECT claim_lock, worker_pid FROM tasks WHERE id=?", (tid,)).fetchone()
    assert ":session:" in row["claim_lock"] and int(row["worker_pid"]) == dead_pid
    _backdate_run(conn, tid)
    timed_out = kd.enforce_max_runtime(conn, signal_fn=lambda pid, sig: sent.append((pid, sig)))
    assert sent == [], f"dead session owner signalled: {sent}"
    assert tid in timed_out
    task = kb.get_task(conn, tid)
    assert task is not None and task.status == "ready"


def test_max_runtime_pid_worker_still_sigterm_then_sigkill(conn, monkeypatch, owner_proc):
    """Neighbor regression: the fix may NOT blunt the real worker kill. A
    dispatcher-shaped claim (``host:pid`` lock, live bound pid, matching
    fingerprint) past max runtime is still SIGTERM'd and, when the TERM does not
    win the grace poll, SIGKILL'd. Green on base by contract."""
    from hermes_cli import kanban_db_dispatch as kd
    tid = kb.create_task(conn, title="worker", assignee="coder", max_runtime_seconds=1)
    task = kb.claim_task(conn, tid)  # raw-shell claim: host:pid lock, no session env
    assert task is not None and not kb.is_session_claim(task.claim_lock)
    fp = kd._process_fingerprint(owner_proc)
    with kb.write_txn(conn):
        conn.execute(
            "UPDATE tasks SET worker_pid = ?, worker_started_at = ? WHERE id = ?",
            (owner_proc, fp, tid))
    _backdate_run(conn, tid)
    monkeypatch.setattr(kd.time, "sleep", lambda s: None)  # grace poll must not stall the suite
    sent: list[tuple[int, int]] = []
    timed_out = kd.enforce_max_runtime(conn, signal_fn=lambda pid, sig: sent.append((pid, sig)))
    assert sent == [(owner_proc, signal.SIGTERM), (owner_proc, signal.SIGKILL)]
    assert tid in timed_out
    task = kb.get_task(conn, tid)
    assert task is not None and task.status == "ready"


# ---------------------------------------------------------------------------
# Mixed-version fence (t_3e31d272): NEW session claims are only written while
# the dispatcher that reclaims this board provably runs session-guarded code.
#
# Session claims outlive the CLI that writes them, but enforcement runs in the
# long-lived dispatcher — the gateway's resident loop, which keeps the module
# versions loaded at boot. While a gateway that predates the guard is live, an
# unguarded ``enforce_max_runtime``/reclaim in it SIGTERM+SIGKILLs any session
# claim's owner pid it finds (the gateway itself or an operator CLI chat). The
# fence therefore refuses to WRITE session claims until the live gateway's
# boot-stamped ``code_sha`` (gateway_state.json) equals this process's own code
# identity — self-healing at the restart that adopts the guard. It gates NEW
# claims only: heartbeat/completion of an already-held session claim ignore it.
# ---------------------------------------------------------------------------

def _gateway_state(tmp_path, *, pid: int = 2, code_sha: str | None = "0" * 40) -> None:
    """Write a ``gateway_state.json`` into the fixture home (what the gateway
    stamps at boot: pid + the code identity it loaded)."""
    payload: dict = {"pid": pid, "kind": "hermes-gateway"}
    if code_sha is not None:
        payload["code_sha"] = code_sha
    (tmp_path / ".hermes" / "gateway_state.json").write_text(
        json.dumps(payload), encoding="utf-8")


def _own_identity(monkeypatch, sha: str) -> None:
    monkeypatch.setattr(
        "hermes_cli.version_info.get_code_identity",
        lambda refresh=False: {"sha": sha, "short_sha": sha[:8], "version": "test"},
    )


def test_fence_legacy_claim_while_live_gateway_predates_guard(conn, monkeypatch, tmp_path,
                                                              owner_proc):
    _in_session(monkeypatch, "sess-A", owner_proc)
    _not_this_pid(monkeypatch)
    _gateway_state(tmp_path, pid=2, code_sha="0" * 40)
    _own_identity(monkeypatch, "f" * 40)  # this code carries the guard; the gateway does not
    tid = kb.create_task(conn, title="fenced", assignee="coder")
    task = kb.claim_task(conn, tid)
    assert task is not None
    assert not kb.is_session_claim(task.claim_lock), task.claim_lock
    row = conn.execute("SELECT worker_pid FROM tasks WHERE id=?", (tid,)).fetchone()
    assert row["worker_pid"] is None  # pure legacy host:pid shape


def test_fence_allows_session_claim_when_gateway_identity_matches(conn, monkeypatch, tmp_path,
                                                                  owner_proc):
    _in_session(monkeypatch, "sess-A", owner_proc)
    _not_this_pid(monkeypatch)
    _gateway_state(tmp_path, pid=2, code_sha="a" * 40)
    _own_identity(monkeypatch, "a" * 40)  # post-restart steady state
    tid = kb.create_task(conn, title="guarded", assignee="coder")
    task = kb.claim_task(conn, tid)
    assert task is not None and kb.is_session_claim(task.claim_lock)


def test_fence_allows_session_claim_with_no_live_gateway(conn, monkeypatch, tmp_path, owner_proc):
    """No gateway_state.json: the board is dispatched standalone from THIS
    checkout — the claiming code itself, which carries the guard."""
    _in_session(monkeypatch, "sess-A", owner_proc)
    _not_this_pid(monkeypatch)
    tid = kb.create_task(conn, title="standalone", assignee="coder")
    task = kb.claim_task(conn, tid)
    assert task is not None and kb.is_session_claim(task.claim_lock)


def test_fence_stale_gateway_pid_allows_session_claim(conn, monkeypatch, tmp_path, owner_proc,
                                                      dead_pid):
    _in_session(monkeypatch, "sess-A", owner_proc)
    _not_this_pid(monkeypatch)
    _gateway_state(tmp_path, pid=dead_pid, code_sha="0" * 40)
    _own_identity(monkeypatch, "f" * 40)
    tid = kb.create_task(conn, title="stale-gw", assignee="coder")
    task = kb.claim_task(conn, tid)
    assert task is not None and kb.is_session_claim(task.claim_lock)


def test_fence_unstampable_gateway_fails_closed(conn, monkeypatch, tmp_path, owner_proc):
    """A live gateway whose state file carries no code_sha cannot be proven
    guarded: fall back to the legacy claim."""
    _in_session(monkeypatch, "sess-A", owner_proc)
    _not_this_pid(monkeypatch)
    _gateway_state(tmp_path, pid=2, code_sha=None)
    tid = kb.create_task(conn, title="unstampable", assignee="coder")
    task = kb.claim_task(conn, tid)
    assert task is not None and not kb.is_session_claim(task.claim_lock)


def test_session_claims_kill_switch_overrides_both_ways(conn, monkeypatch, tmp_path, owner_proc):
    """``HERMES_KANBAN_SESSION_CLAIMS`` is the operator kill-switch: 0/off forces
    the legacy claim even when the fence is open; 1/on forces the session claim
    even when the auto fence is closed (and lifecycle then works — see next test)."""
    monkeypatch.setattr("hermes_cli.version_info.get_code_identity",
                        lambda refresh=False: {"sha": "f" * 40})
    _gateway_state(tmp_path, pid=2, code_sha="0" * 40)  # auto fence closed
    _in_session(monkeypatch, "sess-on", owner_proc)
    _not_this_pid(monkeypatch)
    monkeypatch.setenv("HERMES_KANBAN_SESSION_CLAIMS", "1")
    tid_on = kb.create_task(conn, title="forced-on", assignee="coder")
    task_on = kb.claim_task(conn, tid_on)
    assert task_on is not None and kb.is_session_claim(task_on.claim_lock)

    monkeypatch.setenv("HERMES_KANBAN_SESSION_CLAIMS", "0")
    (tmp_path / ".hermes" / "gateway_state.json").unlink()  # fence open by absence...
    tid_off = kb.create_task(conn, title="forced-off", assignee="coder")
    task_off = kb.claim_task(conn, tid_off)
    assert task_off is not None and not kb.is_session_claim(task_off.claim_lock)


def test_fence_never_orphans_a_held_session_claim(conn, monkeypatch, owner_proc):
    """Lifecycle of a claim taken while the fence was OPEN keeps working after the
    fence CLOSES (disk moved past the running gateway, or an operator flipped the
    switch). The fence gates claim-time identity selection only — it can never
    strand a held claim: the session's liveness heartbeat is keyed to the session
    id directly (``heartbeat_session_claims``) and completion is matched through
    the fence-free session-run matcher. Green on base by contract (the invariant
    must hold regardless of the fence)."""
    monkeypatch.setenv("HERMES_KANBAN_SESSION_CLAIMS", "1")
    _in_session(monkeypatch, "sess-A", owner_proc)
    _not_this_pid(monkeypatch)
    tid = kb.create_task(conn, title="orphan-proof", assignee="coder")
    task = kb.claim_task(conn, tid)
    assert task is not None and kb.is_session_claim(task.claim_lock)
    # Fence closes for NEW claims; this held claim keeps beating and closes.
    monkeypatch.setenv("HERMES_KANBAN_SESSION_CLAIMS", "0")
    prev = os.getpid()  # yet another transient CLI of the same session
    monkeypatch.setattr(kb.os, "getpid", lambda: prev + 2000)
    assert kb.heartbeat_session_claims(conn, session_id="sess-A") == 1
    assert kb.complete_task(conn, tid, result="closed under a closed fence") is True
    task = kb.get_task(conn, tid)
    assert task is not None and task.status == "done"
