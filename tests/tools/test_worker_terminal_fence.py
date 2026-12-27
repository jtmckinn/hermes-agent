"""Tests: the managed-worker terminal loss fence (t_3008e21d / t_0853337e).

A lost worker's foreground terminal children must be reaped before its admission
settles unknown / its claim is reclaimed / a retry spawns; deliberate survivors
(background, persist_on_release, handed-off, durable) must live on. Every signal
is identity-verified so a recycled PID is never killed.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
import time
from pathlib import Path

import pytest

from tools import worker_terminal_fence as wtf

# Warm the payload-manifest lookup during collection (t_96759dd4 verification).
# On a host whose checkout lives inside the real Hermes home — the fleet main host
# (/home/justin/.hermes/hermes-agent) — the live-system guard's Popen wrapper calls
# gateway.status.gateway_spawn_intent_subcommand → pm.environments.cli_launcher_names()
# → _payload_manifest(), which reads <home>/manifest.json. Uncached, that read lands
# inside the guarded phase and the home-I/O guard refuses it, so every test in this
# file that spawns a subprocess fails standalone with "TEST BUG: file I/O against the
# REAL hermes home"; a full-suite parent masks it because an earlier import warmed the
# cache. Proven pre-existing (28 failed / 9 passed with this file at HEAD, standalone,
# same command). Same cold-cache chain the update family was fixed for in 7d2dad4c96.
try:
    from pm.environments import cli_launcher_names as _warm_cli_launcher_names

    _warm_cli_launcher_names()
except Exception:  # pragma: no cover - warming is best-effort, never a test dependency
    pass


@pytest.fixture(autouse=True)
def fence_home(tmp_path, monkeypatch):
    """Isolated fence dir + clean worker-side state per test."""
    root = tmp_path / "fence"
    root.mkdir()
    monkeypatch.setattr(wtf, "_fence_dir", lambda: root)
    monkeypatch.setattr(wtf, "_state", None)
    yield root
    wtf._state = None


def _spawn_sleep(seconds: float = 30) -> subprocess.Popen:
    return subprocess.Popen(["sleep", str(seconds)], start_new_session=True,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _ticks(pid: int):
    from gateway.status import get_process_start_time
    return get_process_start_time(pid)


def _bind(scope=None):
    assert wtf.bind_worker_fence(scope or {"session_id": "s-test", "execution_id": "e-test"},
                                 home=str(Path.home()))


def _alive(pid: int) -> bool:
    """Zombie-aware, same semantics as the fence: a zombie can no longer mutate."""
    try:
        import psutil
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except Exception:
        return False


def _wait_dead(pid: int, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _alive(pid):
            return True
        time.sleep(0.05)
    return not _alive(pid)


def test_bind_register_unregister_release_lifecycle(fence_home):
    _bind()
    files = list(fence_home.glob("*.json"))
    assert len(files) == 1
    proc = _spawn_sleep()
    try:
        wtf.register_terminal(proc.pid, kind="foreground", pgid=proc.pid,
                              start_ticks=_ticks(proc.pid), command="sleep 30")
        data = json.loads(files[0].read_text())
        assert str(proc.pid) in data["entries"]
        assert data["entries"][str(proc.pid)]["kind"] == "foreground"
        wtf.unregister_terminal(proc.pid)
        data = json.loads(files[0].read_text())
        assert data["entries"] == {}
    finally:
        proc.kill()
        proc.wait()
    wtf.release_worker_fence()
    assert not files[0].exists()


def test_unbound_calls_are_noops(fence_home):
    wtf.register_terminal(os.getpid(), kind="foreground")
    wtf.unregister_terminal(os.getpid())
    wtf.mark_background(os.getpid())
    wtf.release_worker_fence()
    assert list(fence_home.glob("*.json")) == []


def test_fence_kills_live_foreground_orphan(fence_home):
    _bind()
    proc = _spawn_sleep()
    wtf.register_terminal(proc.pid, kind="foreground", pgid=proc.pid,
                          start_ticks=_ticks(proc.pid), command="sleep 30")
    result = wtf.fence_lost_worker(os.getpid(), **_worker_identity(), reason="test_loss")
    assert [e["pid"] for e in result["fenced"]] == [proc.pid]
    assert result["survivors"] == []
    assert _wait_dead(proc.pid)
    proc.wait()
    # No fenceable work left: the file is gone.
    assert list(fence_home.glob(f"{os.getpid()}-*.json")) == []
    assert (fence_home / wtf.FENCE_LOG_FILENAME).exists()


def test_fence_preserves_deliberate_survivors(fence_home):
    _bind()
    bg = _spawn_sleep()
    persisted = _spawn_sleep()
    handed = _spawn_sleep()
    doomed = _spawn_sleep()
    try:
        wtf.register_terminal(bg.pid, kind="background", pgid=bg.pid, start_ticks=_ticks(bg.pid))
        assert wtf.mark_background(bg.pid)
        wtf.register_terminal(persisted.pid, kind="foreground", pgid=persisted.pid,
                              start_ticks=_ticks(persisted.pid), persist_on_release=True)
        assert wtf.mark_background(persisted.pid, persist_on_release=True)
        wtf.register_terminal(handed.pid, kind="background", pgid=handed.pid, start_ticks=_ticks(handed.pid))
        assert wtf.mark_background(handed.pid)
        assert wtf.mark_handed_off(handed.pid)
        wtf.register_terminal(doomed.pid, kind="foreground", pgid=doomed.pid, start_ticks=_ticks(doomed.pid))
        result = wtf.fence_lost_worker(os.getpid(), **_worker_identity(), reason="test_loss")
        assert [e["pid"] for e in result["fenced"]] == [doomed.pid]
        assert {e["pid"] for e in result["preserved"]} == {bg.pid, persisted.pid, handed.pid}
        assert _wait_dead(doomed.pid)
        doomed.wait()
        # Survivors are untouched.
        assert _alive(bg.pid) and _alive(persisted.pid) and _alive(handed.pid)
    finally:
        for p in (bg, persisted, handed, doomed):
            p.kill()
            p.wait()


def test_durable_registration_flag_cannot_bypass_checkpoint_commit(fence_home):
    _bind()
    proc = _spawn_sleep()
    try:
        wtf.register_terminal(
            proc.pid, kind="foreground", pgid=proc.pid,
            start_ticks=_ticks(proc.pid), durable=True,
        )
        result = wtf.fence_lost_worker(os.getpid(), **_worker_identity(), reason="test_loss")
        assert [e["pid"] for e in result["fenced"]] == [proc.pid]
        assert result["preserved"] == []
        assert _wait_dead(proc.pid)
    finally:
        proc.kill()
        proc.wait()


def test_fence_never_signals_recycled_pid(fence_home):
    _bind()
    proc = _spawn_sleep()
    try:
        wrong_ticks = (_ticks(proc.pid) or 0) + 10_000_000
        assert not wtf.register_terminal(
            proc.pid, kind="foreground", pgid=proc.pid, start_ticks=wrong_ticks,
        )
        result = wtf.fence_lost_worker(os.getpid(), **_worker_identity(), reason="test_loss")
        assert result["fenced"] == []
        assert result.get("receipt") == "fenced"
        assert _alive(proc.pid)
    finally:
        proc.kill()
        proc.wait()


def test_fence_skips_fingerprint_mismatch(fence_home):
    _bind()
    proc = _spawn_sleep()
    try:
        wtf.register_terminal(proc.pid, kind="foreground", pgid=proc.pid, start_ticks=_ticks(proc.pid))
        other_ticks = (_ticks(os.getpid()) or 0) + 10_000_000
        result = wtf.fence_lost_worker(os.getpid(), fingerprint=f"123|{other_ticks}", reason="test_loss")
        assert result["fenced"] == [] and result["files"] == []
        assert _alive(proc.pid)
    finally:
        proc.kill()
        proc.wait()


def test_fence_drops_stale_boot_file_without_signal(fence_home):
    proc = _spawn_sleep()
    try:
        path = fence_home / f"{os.getpid()}-1.json"
        path.write_text(json.dumps({
            "version": 2, "state": "active", "worker_pid": os.getpid(),
            "worker_start_ticks": 1, "boot_id": "previous-boot",
            "clock_ticks_per_second": os.sysconf("SC_CLK_TCK"), "entries": {
                str(proc.pid): {"pid": proc.pid, "pgid": proc.pid, "start_ticks": _ticks(proc.pid),
                                "kind": "foreground"}},
        }))
        result = wtf.fence_lost_worker(
            os.getpid(), start_ticks=1, boot_id="previous-boot",
            clock_ticks_per_second=os.sysconf("SC_CLK_TCK"), reason="test_loss",
        )
        assert result["fenced"] == []
        assert result.get("receipt") == "fenced"
        assert not path.exists()
        assert _alive(proc.pid)
    finally:
        proc.kill()
        proc.wait()


def test_fence_missing_file_without_receipt_blocks(fence_home):
    result = wtf.fence_lost_worker(
        99999999, start_ticks=1, boot_id=wtf._live_boot_id(),
        clock_ticks_per_second=os.sysconf("SC_CLK_TCK"), reason="test_loss",
    )
    assert result.get("error") == "worker terminal fence missing without terminal receipt"


def test_fence_fails_closed_on_matching_corrupt_registry(fence_home):
    birth = _ticks(os.getpid())
    path = fence_home / f"{os.getpid()}-{birth}.json"
    path.write_text("{not-json", encoding="utf-8")
    result = wtf.fence_lost_worker(os.getpid(), **_worker_identity(), reason="test_loss")
    assert result.get("error") == f"unreadable worker terminal fence: {path}"
    assert path.exists(), "uncertain evidence must remain for a later retry"


def test_release_keeps_file_while_foreground_remains(fence_home):
    _bind()
    proc = _spawn_sleep()
    try:
        wtf.register_terminal(proc.pid, kind="foreground", pgid=proc.pid, start_ticks=_ticks(proc.pid))
        wtf.release_worker_fence()  # anomalous clean exit with a live foreground entry
        files = list(fence_home.glob(f"{os.getpid()}-*.json"))
        assert len(files) == 1
        # The owner/dispatcher fence still reaches it.
        result = wtf.fence_lost_worker(os.getpid(), **_worker_identity(), reason="test_loss")
        assert [e["pid"] for e in result["fenced"]] == [proc.pid]
        assert _wait_dead(proc.pid)
        proc.wait()
    finally:
        if _alive(proc.pid):
            proc.kill()
            proc.wait()


def test_fence_reaches_setsid_descendant_while_leader_lives(fence_home):
    _bind()
    # The leader stays alive (wait), so the escaping child is still in its tree.
    leader = subprocess.Popen(["bash", "-c", "setsid sleep 30 & wait"],
                              start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(0.5)  # let the setsid child spawn  # health: allow HX013 -- give the setsid grandchild time to appear before the descendant snapshot
        import psutil
        kids = [c.pid for c in psutil.Process(leader.pid).children(recursive=True)]
        assert kids, "fixture must have a session-escaping descendant"
        wtf.register_terminal(leader.pid, kind="foreground", pgid=leader.pid, start_ticks=_ticks(leader.pid))
        result = wtf.fence_lost_worker(os.getpid(), **_worker_identity(), reason="test_loss")
        assert result["survivors"] == []
        assert _wait_dead(leader.pid)
        leader.wait()
        for kpid in kids:
            assert _wait_dead(kpid), f"setsid descendant {kpid} survived the fence"
    finally:
        if _alive(leader.pid):
            leader.kill()
            leader.wait()


def test_fence_holds_when_systemd_scope_stop_is_unproven(fence_home, monkeypatch):
    from gateway import systemd_scope

    _bind()
    proc = _spawn_sleep()
    try:
        monkeypatch.setattr(systemd_scope, "_stop_systemd_unit", lambda _unit: False)
        wtf.register_terminal(
            proc.pid, kind="foreground", pgid=proc.pid, start_ticks=_ticks(proc.pid),
            systemd_unit="hermes-test.scope",
        )
        result = wtf.fence_lost_worker(os.getpid(), **_worker_identity(), reason="test_loss")
        assert [entry["pid"] for entry in result["survivors"]] == [proc.pid]
        assert result["fenced"] == []
        assert _wait_dead(proc.pid), "PID tree should still be signalled"
        proc.wait()
        path = next(fence_home.glob(f"{os.getpid()}-*.json"))
        assert str(proc.pid) in json.loads(path.read_text())["entries"]
    finally:
        if _alive(proc.pid):
            proc.kill()
            proc.wait()


# ---------------------------------------------------------------------------
# Dispatcher integration: reclaim gating + spawn gating on a real kanban DB
# ---------------------------------------------------------------------------

@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    from hermes_cli import kanban_db as kb
    db_path = kb.kanban_db_path(board="default")
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))
    kb.init_db()
    return home


@pytest.fixture
def conn(kanban_home):
    from hermes_cli import kanban_db_connect as kbc
    with kbc.connect() as c:
        yield c


def _dead_worker_with_fence(kbd, conn, task_id, fence_home, orphan: subprocess.Popen):
    """Publish distinct submitter/bound workers, let both die, and leave an orphan."""
    from hermes_cli import kanban_db as kb
    submitter = subprocess.Popen(["sleep", "0.2"])
    bound = subprocess.Popen(["sleep", "0.2"])
    from gateway.status import get_process_start_time
    ticks = get_process_start_time(bound.pid)
    assert ticks is not None
    path = fence_home / f"{bound.pid}-{int(ticks)}.json"
    path.write_text(json.dumps({
        "version": 2, "state": "active", "worker_pid": bound.pid,
        "worker_start_ticks": int(ticks), "boot_id": wtf._live_boot_id(),
        "clock_ticks_per_second": os.sysconf("SC_CLK_TCK"), "entries": {
            str(orphan.pid): {
                "pid": orphan.pid, "pgid": orphan.pid, "start_ticks": _ticks(orphan.pid),
                "boot_id": wtf._live_boot_id(),
                "clock_ticks_per_second": os.sysconf("SC_CLK_TCK"),
                "kind": "foreground", "durable": False,
            }},
    }))
    # Capture a verified dispatcher fingerprint before modelling worker death.
    kbd._set_worker_pid(conn, task_id, submitter.pid)
    run_id = conn.execute("SELECT current_run_id FROM tasks WHERE id=?", (task_id,)).fetchone()[0]
    kb._append_event(conn, task_id, "worker_bound", {
        "pid": bound.pid, "fence_version": 2, "start_ticks": int(ticks),
        "boot_id": wtf._live_boot_id(),
        "clock_ticks_per_second": os.sysconf("SC_CLK_TCK"),
    }, run_id=run_id)
    submitter.wait()
    bound.wait()
    return bound.pid


def test_reclaim_fences_orphan_before_release(conn, fence_home):
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_dispatch as kbd
    host = kb._claimer_id().split(":", 1)[0]
    tid = kb.create_task(conn, title="orphan-fence", assignee="w")
    kb.claim_task(conn, tid, claimer=f"{host}:A")
    orphan = _spawn_sleep()
    try:
        _dead_worker_with_fence(kbd, conn, tid, fence_home, orphan)
        kbd.detect_crashed_workers(conn)
        row = conn.execute("SELECT status, worker_pid FROM tasks WHERE id=?", (tid,)).fetchone()
        assert row["status"] == "ready"  # reclaimed only after the orphan was fenced
        assert row["worker_pid"] is None
        assert _wait_dead(orphan.pid), "orphan must be dead before reclaim releases the claim"
        orphan.wait()
        kinds = [r["kind"] for r in conn.execute(
            "SELECT kind FROM task_events WHERE task_id=? ORDER BY id", (tid,))]
        assert "orphan_scopes_fenced" in kinds
    finally:
        if _alive(orphan.pid):
            orphan.kill()
            orphan.wait()


def test_reclaim_defers_when_fence_unproven(conn, fence_home, monkeypatch):
    """Fresh-heartbeat deferral: a worker that touched its heartbeat seconds
    before the fence came up indeterminate may still be mid-syscall; hold this
    one tick. Without a fresh heartbeat a proven-dead holder is released on the
    same sweep instead (``test_reclaim_releases_a_dead_holder...``)."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_dispatch as kbd
    host = kb._claimer_id().split(":", 1)[0]
    tid = kb.create_task(conn, title="orphan-hold", assignee="w")
    kb.claim_task(conn, tid, claimer=f"{host}:A")
    orphan = _spawn_sleep()
    try:
        dead_pid = _dead_worker_with_fence(kbd, conn, tid, fence_home, orphan)
        conn.execute("UPDATE tasks SET last_heartbeat_at = ? WHERE id = ?",
                     (int(time.time()), tid))
        conn.commit()
        monkeypatch.setattr(wtf, "fence_lost_worker",
                            lambda *a, **k: {"error": "simulated fence failure", "fenced": [],
                                             "survivors": [], "preserved": [], "gone": 0, "files": []})
        kbd.detect_crashed_workers(conn)
        row = conn.execute("SELECT status, claim_expires, worker_pid FROM tasks WHERE id=?", (tid,)).fetchone()
        assert row["status"] == "running"  # held: never a second writer while orphans may live
        assert row["worker_pid"] is not None and row["worker_pid"] != dead_pid
        assert row["claim_expires"] is not None
        events = [r["kind"] for r in conn.execute(
            "SELECT kind FROM task_events WHERE task_id=? ORDER BY id", (tid,))]
        assert "reclaim_deferred" in events
        assert _alive(orphan.pid)  # unproven fence signals nothing
    finally:
        orphan.kill()
        orphan.wait()


@pytest.mark.parametrize("heartbeat_age_s", [None, 120])
def test_reclaim_releases_a_dead_holder_despite_a_blocked_orphan_fence(
        conn, fence_home, monkeypatch, heartbeat_age_s):
    """The 84-tick wedge (2026-12-16): a proven-dead holder whose orphan fence
    stayed indeterminate deferred its claim forever, pinning the admission
    slot while ready work queued behind it. Duplicate-writer safety for the
    successor is enforced independently at admission (``_orphan_spawn_gate``
    re-derives the same fence), so a dead holder with no fresh heartbeat is
    released on this sweep instead of waiting out the 4 h TTL."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_dispatch as kbd
    host = kb._claimer_id().split(":", 1)[0]
    tid = kb.create_task(conn, title="dead-release", assignee="w")
    kb.claim_task(conn, tid, claimer=f"{host}:A")
    orphan = _spawn_sleep()
    try:
        dead_pid = _dead_worker_with_fence(kbd, conn, tid, fence_home, orphan)
        if heartbeat_age_s is not None:
            conn.execute("UPDATE tasks SET last_heartbeat_at = ? WHERE id = ?",
                         (int(time.time()) - heartbeat_age_s, tid))
            conn.commit()
        monkeypatch.setattr(wtf, "fence_lost_worker",
                            lambda *a, **k: {"error": "simulated fence failure", "fenced": [],
                                             "survivors": [], "preserved": [], "gone": 0, "files": []})
        kbd.detect_crashed_workers(conn)
        row = conn.execute(
            "SELECT status, claim_lock, worker_pid FROM tasks WHERE id=?", (tid,)).fetchone()
        assert row["status"] == "ready"  # requeued THIS sweep, not after the 4 h TTL
        assert row["worker_pid"] is None and row["claim_lock"] is None
        events = [r["kind"] for r in conn.execute(
            "SELECT kind FROM task_events WHERE task_id=? ORDER BY id", (tid,))]
        assert "orphan_fence_dead_release" in events
        assert "reclaim_deferred" not in events
        assert _alive(orphan.pid)  # an error fence still signals nothing
        # Release returns the slot to the counter, not admission: the successor
        # is still gated while the bound run's orphans are unproven.
        reason = kbd._orphan_spawn_gate(conn, tid)
        assert reason is not None and str(dead_pid) in reason
    finally:
        if _alive(orphan.pid):
            orphan.kill()
            orphan.wait()


def test_spawn_gate_fences_prior_run_orphan(conn, fence_home):
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_dispatch as kbd
    host = kb._claimer_id().split(":", 1)[0]
    tid = kb.create_task(conn, title="spawn-gate", assignee="w")
    kb.claim_task(conn, tid, claimer=f"{host}:A")
    orphan = _spawn_sleep()
    try:
        _dead_worker_with_fence(kbd, conn, tid, fence_home, orphan)
        # The gate fences the prior run's orphan, then allows the spawn.
        assert kbd._orphan_spawn_gate(conn, tid) is None
        assert _wait_dead(orphan.pid)
        orphan.wait()
    finally:
        if _alive(orphan.pid):
            orphan.kill()
            orphan.wait()


def test_spawn_gate_holds_while_orphans_live(conn, fence_home, monkeypatch):
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_dispatch as kbd
    host = kb._claimer_id().split(":", 1)[0]
    tid = kb.create_task(conn, title="spawn-hold", assignee="w")
    kb.claim_task(conn, tid, claimer=f"{host}:A")
    orphan = _spawn_sleep()
    try:
        dead_pid = _dead_worker_with_fence(kbd, conn, tid, fence_home, orphan)
        monkeypatch.setattr(wtf, "fence_lost_worker",
                            lambda *a, **k: {"survivors": [{"pid": orphan.pid}], "fenced": [],
                                             "preserved": [], "gone": 0, "files": []})
        reason = kbd._orphan_spawn_gate(conn, tid)
        assert reason is not None and str(dead_pid) in reason
    finally:
        orphan.kill()
        orphan.wait()


def test_terminal_worker_reap_fences_orphan_before_clearing_evidence(conn, fence_home):
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_dispatch as kbd
    host = kb._claimer_id().split(":", 1)[0]
    tid = kb.create_task(conn, title="terminal-reap-fence", assignee="w")
    task = kb.claim_task(conn, tid, claimer=f"{host}:A")
    assert task is not None
    orphan = _spawn_sleep()
    try:
        _dead_worker_with_fence(kbd, conn, tid, fence_home, orphan)
        conn.execute(
            "UPDATE task_runs SET ended_at=?, status='crashed', outcome='crashed' WHERE id=?",
            (int(time.time()) - kbd.TERMINAL_WORKER_REAP_GRACE_SECONDS - 1, task.current_run_id),
        )
        kbd.reap_terminal_workers(conn)
        row = conn.execute(
            "SELECT worker_pid, worker_started_at FROM task_runs WHERE id=?",
            (task.current_run_id,),
        ).fetchone()
        assert row["worker_pid"] is None and row["worker_started_at"] is None
        assert _wait_dead(orphan.pid)
        orphan.wait()
    finally:
        if _alive(orphan.pid):
            orphan.kill()
            orphan.wait()


def _live_bound_session_with_fence(kbd, conn, task_id, fence_home, bound: subprocess.Popen,
                                   session_id: str = "s-bound-session"):
    """Model the t_96759dd4 shape: the submitter is gone, the bound SESSION lives.

    The run row carries the dispatcher submitter pid; the ``worker_bound`` event
    carries the run-scoped bound interpreter (the session process) whose fence is
    the only thing containing its terminals. The active fence record carries the
    bind-time identity fields exactly as ``bind_worker_fence`` writes them, so a
    teardown event must name the session (t_9967a377).
    """
    from hermes_cli import kanban_db as kb
    from gateway.status import get_process_start_time
    submitter = subprocess.Popen(["sleep", "0.2"])
    ticks = get_process_start_time(bound.pid)
    assert ticks is not None
    run_id = conn.execute("SELECT current_run_id FROM tasks WHERE id=?", (task_id,)).fetchone()[0]
    (fence_home / f"{bound.pid}-{int(ticks)}.json").write_text(json.dumps({
        "version": 2, "state": "active", "worker_pid": bound.pid,
        "worker_start_ticks": int(ticks), "boot_id": wtf._live_boot_id(),
        "clock_ticks_per_second": os.sysconf("SC_CLK_TCK"),
        "profile_home": str(Path.home()), "session_id": session_id,
        "execution_id": "e-bound-exec", "task_id": task_id,
        "run_id": str(run_id),
        "entries": {},
    }))
    kbd._set_worker_pid(conn, task_id, submitter.pid)
    kb._append_event(conn, task_id, "worker_bound", {
        "pid": bound.pid, "fence_version": 2, "start_ticks": int(ticks),
        "boot_id": wtf._live_boot_id(),
        "clock_ticks_per_second": os.sysconf("SC_CLK_TCK"),
    }, run_id=run_id)
    submitter.wait()
    return int(run_id)


def test_spawn_gate_terminates_live_bound_session_of_superseded_run(conn, fence_home):
    """A superseded session whose fence just closed is ended, not left to degrade."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_dispatch as kbd
    host = kb._claimer_id().split(":", 1)[0]
    tid = kb.create_task(conn, title="spawn-gate-zombie", assignee="w")
    kb.claim_task(conn, tid, claimer=f"{host}:A")
    bound = subprocess.Popen(["sleep", "30"])
    try:
        old_run = _live_bound_session_with_fence(kbd, conn, tid, fence_home, bound)
        assert kbd._orphan_spawn_gate(conn, tid) is None
        assert _wait_dead(bound.pid), "reclaimed session must not outlive the spawn gate"
        bound.wait()
        row = conn.execute(
            "SELECT payload FROM task_events WHERE task_id=? "
            "AND kind='reclaimed_worker_session_terminated' ORDER BY id DESC LIMIT 1",
            (tid,),
        ).fetchone()
        assert row is not None
        payload = json.loads(row["payload"])
        assert payload["reason"] == "kanban_respawn"
        assert [item["pid"] for item in payload["sessions"]] == [bound.pid]
        assert payload["sessions"][0]["run_id"] == old_run
        # t_9967a377: the teardown event must name the session carried by the
        # active fence, not just the pid — receipts keep the bind-time identity.
        assert payload["sessions"][0]["session_id"] == "s-bound-session"
        assert payload["sessions"][0]["task_id"] == tid
    finally:
        if _alive(bound.pid):
            bound.kill()
            bound.wait()


def test_terminal_reap_terminates_live_bound_session_and_names_successor(conn, fence_home):
    """The reap that closed the fence also ends the surviving session (t_96759dd4)."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_dispatch as kbd
    host = kb._claimer_id().split(":", 1)[0]
    tid = kb.create_task(conn, title="terminal-reap-zombie", assignee="w")
    first = kb.claim_task(conn, tid, claimer=f"{host}:A")
    assert first is not None
    bound = subprocess.Popen(["sleep", "30"])
    try:
        old_run = _live_bound_session_with_fence(kbd, conn, tid, fence_home, bound)
        kb._end_run(conn, tid, outcome="completed", status="done")
        conn.execute(
            "UPDATE task_runs SET ended_at=? WHERE id=?",
            (int(time.time()) - kbd.TERMINAL_WORKER_REAP_GRACE_SECONDS - 1, old_run),
        )
        # A live successor has already taken the card (the incident ordering).
        conn.execute("UPDATE tasks SET status='ready', claim_lock=NULL, claim_expires=NULL WHERE id=?", (tid,))
        second = kb.claim_task(conn, tid, claimer=f"{host}:B")
        assert second is not None and second.current_run_id != old_run
        kbd.reap_terminal_workers(conn)
        assert _wait_dead(bound.pid), "reaped run must not leave a live zombie session"
        bound.wait()
        row = conn.execute(
            "SELECT payload FROM task_events WHERE task_id=? "
            "AND kind='reclaimed_worker_session_terminated' ORDER BY id DESC LIMIT 1",
            (tid,),
        ).fetchone()
        assert row is not None
        payload = json.loads(row["payload"])
        assert payload["reason"] == "terminal_worker_reap"
        assert payload["reclaimed_run_id"] == old_run
        assert payload["successor_run_id"] == second.current_run_id
        assert payload["sessions"][0]["pid"] == bound.pid
        # t_9967a377: the reap path names the session too (same receipt carrier).
        assert payload["sessions"][0]["session_id"] == "s-bound-session"
    finally:
        if _alive(bound.pid):
            bound.kill()
            bound.wait()


# ---------------------------------------------------------------------------
# Real terminal-path integration: foreground register/unregister, background
# ---------------------------------------------------------------------------

@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    """Real terminal paths resolve config/manifest under HERMES_HOME — keep it off the real home.
    HERMES_RUNTIME_DIR points PM's store resolution at the tmp tree; the install-bin resolver
    and shell-init config are stubbed exactly as tests/tools/test_persist_on_release.py does."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    from terminal_backends import local as local_env
    monkeypatch.setattr(local_env, "_resolve_hermes_bin_dir", lambda: None)
    monkeypatch.setattr(local_env, "_read_terminal_shell_init_config", lambda: ([], False))
    return home


def test_local_environment_foreground_entry_lifecycle(
    fence_home, isolated_home, tmp_path, monkeypatch,
):
    from terminal_backends.local import LocalEnvironment
    # Constructor shell-probe commands are not the command under test.
    env = LocalEnvironment(cwd=str(tmp_path))
    registered = []
    unregistered = []
    real_register = wtf.register_terminal
    real_unregister = wtf.unregister_terminal

    def record_register(pid, **kwargs):
        registered.append((pid, kwargs))
        return real_register(pid, **kwargs)

    def record_unregister(pid):
        unregistered.append(pid)
        return real_unregister(pid)

    monkeypatch.setattr(wtf, "register_terminal", record_register)
    monkeypatch.setattr(wtf, "unregister_terminal", record_unregister)
    _bind()
    try:
        result = env.execute("echo fence-integration-ok", timeout=30)
        assert result.get("returncode") == 0
        assert len(registered) == 1
        pid, entry = registered[0]
        assert entry["kind"] == "foreground"
        assert entry["pgid"] == pid
        assert entry["start_ticks"] is not None
        assert unregistered == [pid]
        files = list(fence_home.glob(f"{os.getpid()}-*.json"))
        assert len(files) == 1
        data = json.loads(files[0].read_text())
        assert data["entries"] == {}, "a finished foreground command must leave no fence entry"
    finally:
        env.cleanup()
        wtf.release_worker_fence()


@pytest.mark.parametrize("use_pty", [False, True], ids=["pipe", "pty"])
def test_registry_background_entry_survives_until_exit(
    fence_home, isolated_home, tmp_path, use_pty,
):
    from terminal_backends.process_registry import ProcessRegistry
    _bind()
    registry = ProcessRegistry()
    session = registry.spawn_local(
        "sleep 30", cwd=str(tmp_path), use_pty=use_pty, persist_on_release=True,
    )
    assert session.pid is not None
    try:
        if use_pty:
            assert session._pty is not None and not session.pty_fallback
        files = list(fence_home.glob(f"{os.getpid()}-*.json"))
        data = json.loads(files[0].read_text())
        entry = data["entries"][str(session.pid)]
        assert entry["kind"] == "background"
        assert entry["proc_id"] == session.id
        assert entry["persist_on_release"] is True
        # A loss fence preserves it.
        result = wtf.fence_lost_worker(os.getpid(), **_worker_identity(), reason="test_loss")
        assert [e["pid"] for e in result["preserved"]] == [session.pid]
        assert _alive(session.pid)
        # Explicit stop removes the entry.
        registry.kill_process(session.id)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            data = json.loads(files[0].read_text()) if files[0].exists() else {"entries": {}}
            if str(session.pid) not in data["entries"]:
                break
            time.sleep(0.1)
        assert str(session.pid) not in data["entries"]
    finally:
        registry.kill_all()
        wtf.release_worker_fence()


def test_foreground_adoption_marks_background_and_failed_adoption_rolls_back(
    fence_home, isolated_home, tmp_path, monkeypatch,
):
    from terminal_backends.local import LocalEnvironment
    from terminal_backends.process_registry import ProcessRegistry

    _bind()
    env = LocalEnvironment(cwd=str(tmp_path))
    registry = ProcessRegistry()
    adopted = env._run_bash("sleep 30")
    failed = env._run_bash("sleep 30")
    try:
        session = registry.adopt_local(adopted, command="sleep 30", cwd=str(tmp_path))
        path = next(fence_home.glob(f"{os.getpid()}-*.json"))
        entry = json.loads(path.read_text())["entries"][str(adopted.pid)]
        assert entry["kind"] == "background" and entry["proc_id"] == session.id

        real_track = registry._track_started

        def reject_track(*_args, **_kwargs):
            raise RuntimeError("simulated reader startup failure")

        monkeypatch.setattr(registry, "_track_started", reject_track)
        with pytest.raises(RuntimeError, match="simulated reader startup failure"):
            registry.adopt_local(failed, command="sleep 30", cwd=str(tmp_path))
        failed_entry = json.loads(path.read_text())["entries"][str(failed.pid)]
        assert failed_entry["kind"] == "foreground"
        monkeypatch.setattr(registry, "_track_started", real_track)
    finally:
        registry.kill_all(source="process.kill")
        for proc in (adopted, failed):
            if _alive(proc.pid):
                env._kill_process(proc)
            proc.wait(timeout=5)
        env.cleanup()
        wtf.release_worker_fence()


def test_finished_scope_stop_pending_keeps_fence_entry(
    fence_home, isolated_home, tmp_path,
):
    from terminal_backends.process_registry import ProcessRegistry

    _bind()
    registry = ProcessRegistry()
    session = registry.spawn_local("sleep 30", cwd=str(tmp_path))
    try:
        session._scope_stop_pending = True
        session.mark_exited(1, "lost", "test")
        registry._move_to_finished(session)
        path = next(fence_home.glob(f"{os.getpid()}-*.json"))
        assert str(session.pid) in json.loads(path.read_text())["entries"]
    finally:
        registry.kill_all(source="process.kill")
        wtf.unregister_terminal(session.pid)
        wtf.release_worker_fence()


def test_finished_scope_entry_clears_after_retry_proves_scope_stopped(
    fence_home, isolated_home, tmp_path, monkeypatch,
):
    from terminal_backends.process_registry import ProcessRegistry

    _bind()
    registry = ProcessRegistry()
    session = registry.spawn_local("sleep 30", cwd=str(tmp_path))
    try:
        session.systemd_unit = "hermes-test.scope"
        session._scope_stop_pending = True
        session.mark_exited(1, "lost", "test")
        registry._move_to_finished(session)
        path = next(fence_home.glob(f"{os.getpid()}-*.json"))
        assert str(session.pid) in json.loads(path.read_text())["entries"]

        def scope_stopped(current):
            current._scope_stop_pending = False
            return True

        monkeypatch.setattr(registry, "_stop_scope", scope_stopped)
        assert registry.kill_process(session.id)["status"] == "already_exited"
        assert str(session.pid) not in json.loads(path.read_text())["entries"]
    finally:
        registry.kill_all(source="process.kill")
        wtf.unregister_terminal(session.pid)
        wtf.release_worker_fence()


def test_process_handoff_is_explicit_deliberate_survivor(
    fence_home, isolated_home, tmp_path,
):
    from terminal_backends.process_registry import ProcessRegistry

    _bind()
    registry = ProcessRegistry()
    session = registry.spawn_local("sleep 30", cwd=str(tmp_path), owner_task_id="child")
    try:
        transferred = registry.transfer_ownership(
            session.id, from_owner="child", to_owner="parent", to_task_id="parent",
            to_session_key="s-parent", note="test handoff",
        )
        assert transferred is session
        path = next(fence_home.glob(f"{os.getpid()}-*.json"))
        entry = json.loads(path.read_text())["entries"][str(session.pid)]
        assert entry["handed_off"] is True
    finally:
        registry.kill_all(source="process.kill")
        wtf.release_worker_fence()


# ---------------------------------------------------------------------------
# High-consequence review regressions (t_e37b7890)
# ---------------------------------------------------------------------------

def _worker_identity(pid: int | None = None) -> dict:
    pid = pid or os.getpid()
    return {
        "start_ticks": _ticks(pid),
        "boot_id": wtf._live_boot_id(),
        "clock_ticks_per_second": os.sysconf("SC_CLK_TCK"),
    }


def test_start_ticks_match_exactly_not_with_a_reuse_window():
    assert wtf._ticks_match(1000, 1000) is True
    assert wtf._ticks_match(1000, 1001) is False


def test_missing_child_identity_refuses_every_signal(fence_home, monkeypatch):
    _bind()
    attempted = []
    monkeypatch.setattr(os, "killpg", lambda pgid, sig: attempted.append((pgid, sig)))
    assert wtf.register_terminal(666666, kind="foreground", pgid=666666, start_ticks=None) is False
    # Simulate an interrupted/legacy publisher that left an entry without the
    # exact child witness. Fencing must hold, never infer signalling authority.
    active = next(fence_home.glob(f"{os.getpid()}-*.json"))
    data = json.loads(active.read_text(encoding="utf-8"))
    data["entries"][str(os.getpid())] = {
        "pid": os.getpid(), "pgid": os.getpid(), "kind": "foreground",
        "boot_id": wtf._live_boot_id(),
        "clock_ticks_per_second": os.sysconf("SC_CLK_TCK"),
    }
    active.write_text(json.dumps(data), encoding="utf-8")
    result = wtf.fence_lost_worker(os.getpid(), **_worker_identity(), reason="identity-negative")
    assert result.get("error") or result["survivors"]
    assert attempted == []


def test_linux_missing_boot_witness_blocks_without_signalling(fence_home, monkeypatch):
    _bind()
    proc = _spawn_sleep()
    attempted = []
    try:
        assert wtf.register_terminal(
            proc.pid, kind="foreground", pgid=proc.pid, start_ticks=_ticks(proc.pid),
        )
        monkeypatch.setattr(os, "killpg", lambda pgid, sig: attempted.append((pgid, sig)))
        result = wtf.fence_lost_worker(
            os.getpid(), start_ticks=_ticks(os.getpid()), boot_id=None,
            clock_ticks_per_second=os.sysconf("SC_CLK_TCK"), reason="missing-boot",
        )
        assert result.get("error")
        assert attempted == []
        assert _alive(proc.pid)
    finally:
        proc.kill()
        proc.wait()


def test_registration_racing_fence_is_rejected_and_not_erased(fence_home, monkeypatch):
    _bind()
    doomed = _spawn_sleep()
    late = _spawn_sleep()
    entered, release = threading.Event(), threading.Event()
    real_terminate = wtf._terminate_entry

    def blocked_terminate(entry):
        entered.set()
        assert release.wait(5)
        return real_terminate(entry)

    try:
        assert wtf.register_terminal(
            doomed.pid, kind="foreground", pgid=doomed.pid, start_ticks=_ticks(doomed.pid),
        )
        monkeypatch.setattr(wtf, "_terminate_entry", blocked_terminate)
        result = {}

        def run_fence():
            result.update(wtf.fence_lost_worker(os.getpid(), **_worker_identity(), reason="race"))

        thread = threading.Thread(target=run_fence)
        thread.start()
        assert entered.wait(5)
        assert wtf.register_terminal(
            late.pid, kind="foreground", pgid=late.pid, start_ticks=_ticks(late.pid),
        ) is False
        release.set()
        thread.join(5)
        assert not thread.is_alive()
        assert not result.get("error")
        assert _alive(late.pid), "the rejected caller owns immediate rollback"
    finally:
        release.set()
        for proc in (doomed, late):
            if _alive(proc.pid):
                proc.kill()
            proc.wait()


def test_background_is_not_preserved_until_checkpoint_commit(fence_home):
    _bind()
    proc = _spawn_sleep()
    try:
        assert wtf.register_terminal(
            proc.pid, kind="background", pgid=proc.pid, start_ticks=_ticks(proc.pid),
            proc_id="proc_pending",
        )
        result = wtf.fence_lost_worker(os.getpid(), **_worker_identity(), reason="pending-background")
        assert [entry["pid"] for entry in result["fenced"]] == [proc.pid]
        assert result["preserved"] == []
        assert _wait_dead(proc.pid)
        proc.wait()
    finally:
        if _alive(proc.pid):
            proc.kill()
            proc.wait()


def test_clean_release_receipt_distinguishes_absence_from_lost_state(fence_home):
    _bind()
    active = next(fence_home.glob(f"{os.getpid()}-*.json"))
    active.unlink()
    missing = wtf.fence_lost_worker(os.getpid(), **_worker_identity(), reason="missing-state")
    assert missing.get("error") == "worker terminal fence missing without terminal receipt"

    assert wtf.bind_worker_fence({"session_id": "s2", "execution_id": "e2"}, home=str(Path.home()))
    wtf.release_worker_fence()
    released = wtf.fence_lost_worker(os.getpid(), **_worker_identity(), reason="after-clean-release")
    assert released.get("receipt") == "clean_release"
    assert not released.get("error")


def test_terminal_receipts_carry_bind_identity(fence_home):
    """Every terminal receipt writer keeps the active fence's session identity.

    The dispatcher's ``reclaimed_worker_session_terminated`` event reads only the
    durable receipt — the active file is unlinked at the same instant — so a
    dropped field here is an unnameable session in every board's history
    (t_9967a377: 93/93 events logged session_id=null). Covers all three writers:
    ``clean_release``, normal ``fenced``, and prior-boot ``fenced``.
    """
    # 1. clean_release writer (release_worker_fence).
    assert wtf.bind_worker_fence(
        {"session_id": "s-clean", "execution_id": "e-clean"},
        home=str(Path.home()), task_id="t-clean", run_id=77,
    )
    assert wtf.release_worker_fence()
    receipt = json.loads(next(fence_home.glob("receipts/*.json")).read_text(encoding="utf-8"))
    assert receipt["status"] == "clean_release"
    assert receipt["session_id"] == "s-clean" and receipt["execution_id"] == "e-clean"
    assert receipt["task_id"] == "t-clean" and receipt["run_id"] == "77"
    assert receipt["profile_home"] == str(Path.home())

    # 2. normal fenced writer (fence_lost_worker closing an active fence).
    assert wtf.bind_worker_fence(
        {"session_id": "s-fenced", "execution_id": "e-fenced"},
        home=str(Path.home()), task_id="t-fenced", run_id=78,
    )
    result = wtf.fence_lost_worker(os.getpid(), **_worker_identity(), reason="test_loss")
    assert result.get("receipt") == "fenced" and not result.get("error")
    receipt = json.loads(next(fence_home.glob("receipts/*.json")).read_text(encoding="utf-8"))
    assert receipt["session_id"] == "s-fenced" and receipt["task_id"] == "t-fenced"

    # 3. prior-boot fenced writer.
    path = fence_home / f"{os.getpid()}-2.json"
    path.write_text(json.dumps({
        "version": 2, "state": "active", "worker_pid": os.getpid(),
        "worker_start_ticks": 2, "boot_id": "previous-boot",
        "clock_ticks_per_second": os.sysconf("SC_CLK_TCK"),
        "session_id": "s-prior", "execution_id": "e-prior", "task_id": "t-prior",
        "run_id": "79", "profile_home": str(Path.home()), "entries": {},
    }), encoding="utf-8")
    result = wtf.fence_lost_worker(
        os.getpid(), start_ticks=2, boot_id="previous-boot",
        clock_ticks_per_second=os.sysconf("SC_CLK_TCK"), reason="test_loss",
    )
    assert result.get("receipt") == "fenced"
    receipt = json.loads((fence_home / "receipts" / f"{os.getpid()}-2.json")
                         .read_text(encoding="utf-8"))
    assert receipt.get("prior_boot") is True
    assert receipt["session_id"] == "s-prior" and receipt["run_id"] == "79"


def test_terminate_bound_sessions_names_identity_from_receipt(fence_home, monkeypatch):
    """The receipt is the teardown event's only carrier; old receipts still load (t_9967a377)."""
    monkeypatch.setattr(wtf, "_terminate_session_identity", lambda identity: "killed")
    fence = {"receipt": "fenced"}

    # Pre-identity (old-shape) receipt: loads, keeps the passed-in run naming,
    # session stays null — never a crash on a missing key.
    old_pid, old_ticks = 9999998, 4242
    old_receipt = wtf._receipt_path(old_pid, old_ticks)
    old_receipt.parent.mkdir(parents=True, exist_ok=True)
    old_receipt.write_text(json.dumps({
        "version": 2, "status": "fenced",
        "worker_identity": {"pid": old_pid, "start_ticks": old_ticks},
    }), encoding="utf-8")
    rows = wtf.terminate_bound_worker_sessions(
        [({"pid": old_pid, "start_ticks": old_ticks, "run_id": 11}, fence)],
        reason="terminal_worker_reap",
    )
    assert rows[0]["outcome"] == "killed"
    assert rows[0]["session_id"] is None and rows[0]["run_id"] == 11

    # New-shape receipt carrying the bind identity: every field lands on the row.
    new_pid, new_ticks = 9999997, 4243
    wtf._receipt_path(new_pid, new_ticks).write_text(json.dumps({
        "version": 2, "status": "fenced",
        "worker_identity": {"pid": new_pid, "start_ticks": new_ticks},
        "session_id": "s-named", "task_id": "t-9", "run_id": "12",
        "execution_id": "e-9", "profile_home": str(Path.home()),
    }), encoding="utf-8")
    rows = wtf.terminate_bound_worker_sessions(
        [({"pid": new_pid, "start_ticks": new_ticks}, fence)], reason="kanban_respawn",
    )
    assert rows[0]["outcome"] == "killed"
    assert rows[0]["session_id"] == "s-named"
    assert rows[0]["task_id"] == "t-9" and rows[0]["run_id"] == "12"
    assert rows[0]["execution_id"] == "e-9"
    assert rows[0]["profile_home"] == str(Path.home())


def test_fence_files_are_owner_only_and_never_persist_raw_command(fence_home):
    _bind()
    proc = _spawn_sleep()
    secret = "TOKEN=credential-that-must-not-land"
    try:
        assert wtf.register_terminal(
            proc.pid, kind="foreground", pgid=proc.pid, start_ticks=_ticks(proc.pid), command=secret,
        )
        active = next(fence_home.glob(f"{os.getpid()}-*.json"))
        assert active.stat().st_mode & 0o077 == 0
        assert secret not in active.read_text(encoding="utf-8")
        assert "command" not in json.loads(active.read_text(encoding="utf-8"))["entries"][str(proc.pid)]
    finally:
        proc.kill()
        proc.wait()


def test_dead_group_leader_still_stops_and_verifies_owned_scope(fence_home, monkeypatch):
    from gateway import systemd_scope

    _bind()
    proc = _spawn_sleep()
    stopped, verified = [], []
    monkeypatch.setattr(systemd_scope, "_stop_systemd_unit", lambda unit: stopped.append(unit) or True)
    monkeypatch.setattr(systemd_scope, "_systemd_unit_inactive", lambda unit: verified.append(unit) or True,
                        raising=False)
    try:
        assert wtf.register_terminal(
            proc.pid, kind="foreground", pgid=proc.pid, start_ticks=_ticks(proc.pid),
            systemd_unit="hermes-fg-probe.scope",
        )
        proc.kill()
        proc.wait()
        result = wtf.fence_lost_worker(os.getpid(), **_worker_identity(), reason="dead-leader-scope")
        assert result["survivors"] == []
        assert stopped == ["hermes-fg-probe.scope"]
        assert verified == ["hermes-fg-probe.scope"]
    finally:
        if _alive(proc.pid):
            proc.kill()
            proc.wait()


def test_checkpoint_failure_reaps_background_instead_of_returning_it(
    fence_home, isolated_home, tmp_path, monkeypatch,
):
    from terminal_backends.process_registry import ProcessRegistry

    _bind()
    monkeypatch.setenv("HERMES_TEST_NO_OWNER_SUPERVISOR", "1")
    registry = ProcessRegistry()
    monkeypatch.setattr(registry, "_write_checkpoint", lambda *_a, **_k: False)
    before = {p.pid for p in __import__("psutil").Process().children(recursive=True)}
    with pytest.raises(RuntimeError, match="checkpoint"):
        registry.spawn_local("sleep 30", cwd=str(tmp_path))
    after = [p for p in __import__("psutil").Process().children(recursive=True) if p.pid not in before]
    live = [p for p in after if p.is_running() and p.status() != __import__("psutil").STATUS_ZOMBIE]
    assert not live, [
        (p.pid, p.ppid(), os.getpgid(p.pid), p.cmdline()) for p in live
    ]


def test_handoff_checkpoint_commits_before_survivor_mark(
    fence_home, isolated_home, tmp_path, monkeypatch,
):
    from terminal_backends.process_registry import ProcessRegistry

    _bind()
    registry = ProcessRegistry()
    session = registry.spawn_local("sleep 30", cwd=str(tmp_path), owner_task_id="child")
    marked = []
    monkeypatch.setattr(registry, "_write_checkpoint", lambda *_a, **_k: False)
    monkeypatch.setattr(wtf, "mark_handed_off", lambda pid: marked.append(pid))
    try:
        assert registry.transfer_ownership(
            session.id, from_owner="child", to_owner="parent", to_task_id="parent",
            to_session_key="s-parent", note="test handoff",
        ) is None
        assert session.owner_task_id == "child"
        assert marked == []
    finally:
        monkeypatch.undo()
        registry.kill_all(source="process.kill")


def test_absent_pid_without_scope_fences_not_survives():
    """Regression (t_31001273, 2026-12-13): a foreground entry with no
    systemd_unit whose exact PID is absent (recycled or reaped) MUST fence.
    The old code returned 'survivor' for the no-unit dead-PID case, so reclaim
    deferred forever (~1577 events) and the card stayed 'running' though every
    PID of its run was gone on an unchanged boot. This proves death by absence:
    a recycled PID reads alive and falls through to the identity check instead."""
    entry = {"pid": 4_000_000_000, "pgid": 4_000_000_000, "kind": "foreground",
             "systemd_unit": "", "scope_owned": False, "start_ticks": None}
    assert not wtf._pid_alive(entry["pid"])
    assert wtf._terminate_entry(entry) == "fenced"


def test_absent_pid_recycled_identity_still_gated():
    """A dead PID that has been recycled reads alive, so it must NOT take the
    absence branch: with mismatched identity and no unit it stays a survivor
    (we never signal a PID we cannot identify). Guards the fix from over-reaching."""
    entry = {"pid": os.getpid(), "pgid": os.getpid(), "kind": "foreground",
             "systemd_unit": "", "scope_owned": False, "start_ticks": "999999999"}
    assert wtf._pid_alive(entry["pid"])
    assert wtf._terminate_entry(entry) == "survivor"


# ---------------------------------------------------------------------------
# Self-closed fence recognition (t_36f1cbc7): a worker that booked its OWN
# terminal transition (complete/block/review) then kept working loses its
# fence to `reap_terminal_workers` (reason `terminal_worker_reap`). This is
# the dominant production shape (97/97 sampled reaps on the live board) and
# the refusal must name it instead of reading as a broken tool.
# ---------------------------------------------------------------------------

def _pin_board_env(monkeypatch, db_path, task_id: str, run_id: int) -> None:
    monkeypatch.setenv("HERMES_KANBAN_DB", str(db_path))
    monkeypatch.setenv("HERMES_KANBAN_TASK", task_id)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run_id))


def _message_board_env(conn, monkeypatch, task_id: str, run_id: int) -> str:
    from hermes_cli import kanban_db as kb
    _pin_board_env(monkeypatch, kb.kanban_db_path(board="default"), task_id, run_id)
    return task_id


def _close_own_fence(fence_home, reason: str = "terminal_worker_reap"):
    """Close THIS process's bound fence exactly like the terminal reap does."""
    res = wtf.fence_lost_worker(os.getpid(), **_worker_identity(), reason=reason)
    assert res.get("receipt") == "fenced", res


def test_registration_rejection_message_unbound_is_generic(fence_home):
    assert wtf.registration_rejection_message() == "worker terminal fence registration rejected"


def test_registration_rejection_message_names_self_closed_run(conn, fence_home, monkeypatch):
    """Complete-then-keep-working: the refusal says YOUR run ended the card and
    points the remaining work at a new card instead of a phantom successor."""
    from hermes_cli import kanban_db as kb
    host = kb._claimer_id().split(":", 1)[0]
    tid = _message_board_env(conn, monkeypatch, kb.create_task(conn, title="self-closed", assignee="w"), 0)
    run = kb.claim_task(conn, tid, claimer=f"{host}:A")
    assert run is not None
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run.current_run_id))
    kb.complete_task(conn, tid, summary="done here")
    _bind()
    _close_own_fence(fence_home)
    msg = wtf.registration_rejection_message()
    assert msg.startswith("worker terminal fence registration rejected")
    assert "terminal_worker_reap" in msg
    assert "your own run completed; remaining work belongs on a new card" in msg.lower()
    assert "kanban_create" in msg
    assert "stale run" not in msg  # no successor exists; never claim one


def test_registration_rejection_message_keeps_takeover_wording(conn, fence_home, monkeypatch):
    """The t_96759dd4 successor case is unchanged: a newer run owns the card."""
    from hermes_cli import kanban_db as kb
    host = kb._claimer_id().split(":", 1)[0]
    tid = _message_board_env(conn, monkeypatch, kb.create_task(conn, title="takeover", assignee="w"), 0)
    first = kb.claim_task(conn, tid, claimer=f"{host}:A")
    assert first is not None
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(first.current_run_id))
    kb._end_run(conn, tid, outcome="reclaimed", status="ready")
    conn.execute("UPDATE tasks SET status='ready', claim_lock=NULL, claim_expires=NULL WHERE id=?", (tid,))
    second = kb.claim_task(conn, tid, claimer=f"{host}:B")
    assert second is not None
    _bind()
    _close_own_fence(fence_home)
    msg = wtf.registration_rejection_message()
    assert f"stale run {first.current_run_id}" in msg
    assert f"under run {second.current_run_id}" in msg
    assert "successor run finish the card" in msg
    assert "your own run completed" not in msg


def test_registration_rejection_message_run_still_current_is_not_self_closed(
    conn, fence_home, monkeypatch,
):
    """Board still running under the pinned run: fence closed without the run
    booking an end. Never claim the run completed."""
    from hermes_cli import kanban_db as kb
    host = kb._claimer_id().split(":", 1)[0]
    tid = _message_board_env(conn, monkeypatch, kb.create_task(conn, title="still-running", assignee="w"), 0)
    run = kb.claim_task(conn, tid, claimer=f"{host}:A")
    assert run is not None
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run.current_run_id))
    _bind()
    _close_own_fence(fence_home, reason="managed_worker_lost")
    msg = wtf.registration_rejection_message()
    assert "your own run completed" not in msg
    assert "This run is already closed" in msg


def test_local_backend_rejection_carries_the_self_closed_explanation(
    fence_home, isolated_home, tmp_path, monkeypatch,
):
    """The raise sites must emit the actionable diagnosis, not the bare string
    the t_96759dd4 session misread as a broken tool (terminal/read_file/
    write_file/patch all route through this foreground spawn)."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from terminal_backends.local import LocalEnvironment
    env = LocalEnvironment(cwd=str(tmp_path))
    # A board of its own: `kanban_home` owns the fixture HOME and `isolated_home`
    # already created `<tmp>/.hermes`, so pin an explicit db path instead.
    board_db = tmp_path / "self-closed-board.db"
    host = kb._claimer_id().split(":", 1)[0]
    with kbc.connect(db_path=board_db) as conn:
        tid = kb.create_task(conn, title="raise-site", assignee="w")
        run = kb.claim_task(conn, tid, claimer=f"{host}:A")
        assert run is not None
        kb.complete_task(conn, tid, summary="done here")
        _pin_board_env(monkeypatch, board_db, tid, run.current_run_id)
        _bind()
        _close_own_fence(fence_home)
        try:
            raised = {}
            try:
                env.execute("echo self-closed-should-not-run", timeout=30)
            except RuntimeError as exc:
                raised["msg"] = str(exc)
            assert "msg" in raised, "a closed fence must still refuse terminal execution"
            assert raised["msg"] == wtf.registration_rejection_message()
            assert "your own run completed; remaining work belongs on a new card" in raised["msg"].lower()
        finally:
            env.cleanup()
            wtf.release_worker_fence()


def test_worker_contract_documents_post_completion_read_only_surface():
    """The injected worker prompt must teach the contract BEFORE the spiral:
    after a terminal transition the file/execution surface closes by design."""
    from agent.prompt_builder import KANBAN_GUIDANCE
    lowered = KANBAN_GUIDANCE.lower()
    assert "your session is read-only" in lowered
    assert "worker terminal fence registration rejected" in KANBAN_GUIDANCE
    assert "new card" in lowered
