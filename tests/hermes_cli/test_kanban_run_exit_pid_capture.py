"""Invariant: a settled run carries a durable executor identity.

``reap_terminal_workers`` clears ``task_runs.worker_pid``/``worker_started_at``
once a terminal run's worker has been ended (bounded reaper scans; see
test_kanban_terminal_worker_reaper), so after that tick the closed row reads
as if it had NO executor process at all. Recovery predicates then misread
settled runs two ways (a pid-less completed row read as "recovered"; a
predicate requiring pid reading the plane as dead). ``_end_run`` now snapshots
the ephemeral fields into never-cleared ``final_worker_pid`` /
``final_worker_started_at`` at terminalize time, so a settled run can always
answer "which process, launched when" — while the ephemeral fields keep their
exact reaper-facing lifetime semantics. Rows terminalized before the
migration (or runs that never had a pid, e.g. synthesized zero-duration runs)
read NULL; they are never backfilled by guess.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def conn(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    db_path = kb.kanban_db_path(board="default")
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))
    kb.init_db()
    with kbc.connect() as c:
        yield c


def _run_row(conn, run_id):
    return conn.execute(
        "SELECT worker_pid, worker_started_at, final_worker_pid, final_worker_started_at, "
        "status, ended_at FROM task_runs WHERE id = ?",
        (run_id,),
    ).fetchone()


def _completed_card(conn):
    """Claim a card, bind a live pid to the run, complete it; returns (tid, run_id, pid)."""
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(120)"],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    time.sleep(0.2)
    tid = kb.create_task(conn, title="finished", assignee="coder")
    kb.claim_task(conn, tid, claimer=kb._claimer_id())
    run_id = kb._current_run_id(conn, tid)
    kbd._set_worker_pid(conn, tid, proc.pid)
    assert kb.complete_task(conn, tid, result="done", expected_run_id=run_id) is True
    proc.kill()
    proc.wait()
    return tid, run_id, proc.pid


def test_running_row_has_no_final_identity_yet(conn):
    """Capture happens at terminalize; the running row's ephemeral fields are untouched."""
    tid = kb.create_task(conn, title="busy", assignee="coder")
    kb.claim_task(conn, tid, claimer=kb._claimer_id())
    run_id = kb._current_run_id(conn, tid)
    kbd._set_worker_pid(conn, tid, 424242)
    row = _run_row(conn, run_id)
    assert row["worker_pid"] == 424242
    assert row["final_worker_pid"] is None
    assert row["final_worker_started_at"] is None


def test_terminalize_captures_final_identity(conn):
    _, run_id, pid = _completed_card(conn)
    row = _run_row(conn, run_id)
    assert row["ended_at"] is not None
    # Ephemeral fields are still retained at close (the reaper needs them once).
    assert row["worker_pid"] == pid and row["worker_started_at"] is not None
    # The durable snapshot matches the ephemeral fields exactly.
    assert row["final_worker_pid"] == pid
    assert row["final_worker_started_at"] == row["worker_started_at"]
    assert row["final_worker_started_at"] is not None


def test_final_identity_survives_reaper_evidence_clear(conn):
    """After the reaper clears the ephemeral evidence, the durable identity stays.

    This is the exact population the recovery predicates read: a settled row
    whose worker is gone. Before the fix it carried no executor identity at
    all; a predicate keyed on ``worker_pid`` read the whole plane as dead.
    """
    tid, run_id, pid = _completed_card(conn)
    conn.execute("UPDATE task_runs SET ended_at = ended_at - 600 WHERE id = ?", (run_id,))
    kbd.dispatch_once(conn, spawn_fn=lambda *a, **k: 0, dry_run=True, max_spawn=0)
    row = _run_row(conn, run_id)
    # Reaper-facing semantics unchanged: evidence cleared once the pid is gone.
    assert row["worker_pid"] is None and row["worker_started_at"] is None
    # Durable identity survives forever.
    assert row["final_worker_pid"] == pid
    assert row["final_worker_started_at"] is not None


def test_reclaim_dangling_run_captures_before_clearing_pid(conn):
    """``_reclaim_dangling_run`` terminalizes inline and clears worker_pid in the
    same statement; the durable snapshot must be taken, not lost."""
    tid = kb.create_task(conn, title="leaky", assignee="coder")
    kb.claim_task(conn, tid, claimer=kb._claimer_id())
    run_id = kb._current_run_id(conn, tid)
    kbd._set_worker_pid(conn, tid, 424243)
    # Flip the task row out from under the open run so the leak path fires.
    conn.execute("UPDATE tasks SET status = 'ready', current_run_id = ? WHERE id = ?", (run_id, tid))
    kb._reclaim_dangling_run(conn, tid, statuses=("ready",), now=int(time.time()), note="leak")
    row = _run_row(conn, run_id)
    assert row["status"] == "reclaimed" and row["worker_pid"] is None
    assert row["final_worker_pid"] == 424243
    assert row["final_worker_started_at"] is not None


def test_synthesized_run_without_worker_reads_null(conn):
    """Never-claimed task terminalized directly: a zero-duration run is synthesized
    with NO pid evidence — NULL, never backfilled by guess."""
    tid = kb.create_task(conn, title="no-worker", assignee="coder")
    assert kb.complete_task(conn, tid, result="done", force=True) is True
    run_id = conn.execute(
        "SELECT id FROM task_runs WHERE task_id = ?", (tid,)
    ).fetchone()["id"]
    row = _run_row(conn, run_id)
    assert row["worker_pid"] is None
    assert row["final_worker_pid"] is None and row["final_worker_started_at"] is None


def test_migration_adds_columns_and_legacy_rows_read_null(conn):
    """A board terminalized before the migration reads NULL forever (no
    backfill-guess), while the migration adds the columns idempotently."""
    _tid, run_id, pid = _completed_card(conn)
    db_path = kb.kanban_db_path(board="default")
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))
    # Simulate the pre-migration board: drop the durable columns (nothing
    # references them, so DROP COLUMN mirrors an old file exactly). The
    # fixture connection is idle (autocommit), so a second connection can
    # run the DDL without a lock fight.
    import sqlite3
    raw = sqlite3.connect(str(db_path))
    raw.execute("ALTER TABLE task_runs DROP COLUMN final_worker_pid")
    raw.execute("ALTER TABLE task_runs DROP COLUMN final_worker_started_at")
    raw.commit()
    assert "final_worker_pid" not in {r[1] for r in raw.execute("PRAGMA table_info(task_runs)")}
    raw.close()
    # Re-init runs the additive migration pass.
    kb.init_db()
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(task_runs)")}
    assert {"final_worker_pid", "final_worker_started_at"} <= cols
    # The pre-drop terminal row keeps its ephemeral evidence state and the
    # new columns read NULL for it — identity is NOT invented retroactively.
    row = conn.execute(
        "SELECT final_worker_pid, final_worker_started_at FROM task_runs WHERE id = ?",
        (run_id,),
    ).fetchone()
    assert row["final_worker_pid"] is None
    assert row["final_worker_started_at"] is None
