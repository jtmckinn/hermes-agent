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

import os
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
