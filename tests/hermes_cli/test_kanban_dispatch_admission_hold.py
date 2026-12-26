"""A dispatch tick claims nothing while the host gateway cannot admit Kanban workers.

INC-ONEUP-UPDATE-PAUSED-20261202: while the gateway reported ``gateway_state=draining`` with the
update fence live and every managed worker was refused with ``Gateway draining: update_paused``,
the embedded dispatcher kept claiming ready and retry-ready cards and spawning workers. Every
spawn spent a pre-payload crash on an admission known to be refused (five payload cards consumed
two crashes each and auto-blocked), and every live claim kept the zero-worker census above zero,
starving the checked restart's ALLOW window until the fleet ESTOP.

The tick is not dead while held: reclaim/retry bookkeeping keeps running (crash accounting is not
weakened), and the moment the owner is attachable again the very next tick claims and spawns as
usual — a stale marker from a killed update must never strand dispatch either.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from gateway.drain_control import write_drain_request
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _fake_spawn_factory(spawns: list):
    def fake_spawn(task, workspace, board=None):
        spawns.append(task.id)
        return 42
    return fake_spawn


def _live_update_marker(home: Path) -> None:
    # An empty marker younger than EMPTY_MARKER_GRACE_SECONDS is an exclusive publish still in
    # flight: exactly the state ``ensure_gateway_runtime`` answers with ``draining/update_paused``.
    (home / ".hermes-update-in-progress").write_bytes(b"")


def _dead_update_marker(home: Path) -> None:
    pid = 4_000_000
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        except PermissionError:
            pid += 1
            continue
        pid += 1
    (home / ".hermes-update-in-progress").write_text(
        f"{pid}\n{int(time.time())}\n\n", encoding="utf-8")


def _claimed_count(conn, task_id: str) -> int:
    return conn.execute(
        "SELECT COUNT(*) AS n FROM task_events WHERE task_id = ? AND kind = 'claimed'",
        (task_id,),
    ).fetchone()["n"]


# ---------------------------------------------------------------------------
# The exact incident case: update-paused drain admits no new Kanban worker.
# ---------------------------------------------------------------------------


def test_live_update_fence_holds_claims_and_spawns(kanban_home, all_assignees_spawnable):
    """Payload card AND retry-ready sibling: both stay unclaimed while the fence is live."""
    _live_update_marker(kanban_home)
    spawns: list = []
    with kbc.connect() as conn:
        payload = kb.create_task(conn, title="payload", assignee="alice")
        sibling = kb.create_task(conn, title="retry-ready-sibling", assignee="bob")
        res = kbd.dispatch_once(conn, spawn_fn=_fake_spawn_factory(spawns))

    assert res.admission_hold == "update_paused"
    assert spawns == []
    assert res.spawned == []
    with kbc.connect() as conn:
        for tid in (payload, sibling):
            row = conn.execute("SELECT status, current_run_id FROM tasks WHERE id = ?",
                               (tid,)).fetchone()
            assert row["status"] == "ready"
            assert row["current_run_id"] is None
            assert _claimed_count(conn, tid) == 0


def test_drain_marker_holds_dispatch(kanban_home, all_assignees_spawnable):
    """A dashboard-initiated drain (the marker a draining gateway reacts to) also holds claims."""
    write_drain_request(home=kanban_home)
    spawns: list = []
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="wants-to-run", assignee="alice")
        res = kbd.dispatch_once(conn, spawn_fn=_fake_spawn_factory(spawns))

    assert res.admission_hold == "draining"
    assert spawns == []
    with kbc.connect() as conn:
        assert conn.execute("SELECT status FROM tasks WHERE id = ?", (tid,)).fetchone()["status"] == "ready"


# ---------------------------------------------------------------------------
# Siblings: a healthy owner must never be held back by this gate.
# ---------------------------------------------------------------------------


def test_running_owner_dispatches_normally(kanban_home, all_assignees_spawnable):
    """No fence, no drain marker: claims, spawns and events proceed; nothing is held."""
    spawns: list = []
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="neighbor", assignee="alice")
        res = kbd.dispatch_once(conn, spawn_fn=_fake_spawn_factory(spawns))

    assert res.admission_hold is None
    assert spawns == [tid]
    assert len(res.spawned) == 1
    with kbc.connect() as conn:
        row = conn.execute("SELECT status, current_run_id FROM tasks WHERE id = ?",
                           (tid,)).fetchone()
        assert row["status"] == "running"
        assert row["current_run_id"] is not None
        assert _claimed_count(conn, tid) == 1


def test_dead_update_marker_does_not_strand_dispatch(kanban_home, all_assignees_spawnable):
    """A killed update leaves a dead marker over a free checkout lock: dispatch must resume on
    its own — the same lenient verdict the launchers and ``ensure`` give."""
    _dead_update_marker(kanban_home)
    spawns: list = []
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="after-a-killed-update", assignee="alice")
        res = kbd.dispatch_once(conn, spawn_fn=_fake_spawn_factory(spawns))

    assert res.admission_hold is None
    assert spawns == [tid]


def test_stale_drain_marker_does_not_strand_dispatch(kanban_home, all_assignees_spawnable):
    """A same-epoch orphan past its max-age is treated absent for the gateway too; dispatch
    must not be held by a marker the drain itself forgot to cancel."""
    from datetime import datetime, timedelta, UTC
    write_drain_request(home=kanban_home)
    path = kanban_home / ".drain_request.json"
    body = __import__("json").loads(path.read_text(encoding="utf-8"))
    body["requested_at"] = (datetime.now(UTC) - timedelta(hours=2)).isoformat()
    path.write_text(__import__("json").dumps(body), encoding="utf-8")

    spawns: list = []
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="after-a-leaked-marker", assignee="alice")
        res = kbd.dispatch_once(conn, spawn_fn=_fake_spawn_factory(spawns))

    assert res.admission_hold is None
    assert spawns == [tid]


# ---------------------------------------------------------------------------
# Held does not mean stopped: reclaim/retry bookkeeping keeps running.
# ---------------------------------------------------------------------------


def test_hold_still_reclaims_orphans_without_claiming(kanban_home, all_assignees_spawnable):
    """A running card with broken claim bookkeeping (dead worker) is still requeued while the
    tick holds new claims back — retry accounting is not weakened by the hold."""
    _live_update_marker(kanban_home)
    spawns: list = []
    with kbc.connect() as conn:
        orphan = kb.create_task(conn, title="orphan", assignee="alice")
        assert kb.claim_task(conn, orphan) is not None
        conn.execute("UPDATE tasks SET claim_lock = NULL, claim_expires = NULL WHERE id = ?",
                     (orphan,))
        conn.commit()
        waiting = kb.create_task(conn, title="queued", assignee="bob")

        res = kbd.dispatch_once(conn, spawn_fn=_fake_spawn_factory(spawns))

    assert res.admission_hold == "update_paused"
    assert orphan in res.reconciled_orphans
    assert spawns == []
    with kbc.connect() as conn:
        assert conn.execute("SELECT status FROM tasks WHERE id = ?", (orphan,)).fetchone()["status"] == "ready"
        assert conn.execute("SELECT status FROM tasks WHERE id = ?", (waiting,)).fetchone()["status"] == "ready"
        assert _claimed_count(conn, waiting) == 0


# ---------------------------------------------------------------------------
# Telemetry: a held tick is named, not a bare zero-spawn.
# ---------------------------------------------------------------------------


def test_describe_suppression_names_the_hold():
    line = kbd.describe_suppression([kbd.DispatchResult(admission_hold="update_paused")])
    assert "admission_hold=update_paused" in line


def test_dry_run_reports_the_hold(kanban_home, all_assignees_spawnable):
    """An operator's ``hermes kanban dispatch --dry-run`` during the drain says WHY it spawned 0."""
    _live_update_marker(kanban_home)
    with kbc.connect() as conn:
        kb.create_task(conn, title="payload", assignee="alice")
        res = kbd.dispatch_once(conn, dry_run=True)
    assert res.admission_hold == "update_paused"
    assert res.spawned == []
