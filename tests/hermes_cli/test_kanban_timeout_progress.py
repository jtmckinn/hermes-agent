"""Liveness vs progress on a capped run, and re-budgeting a card in place (t_8746d94a)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from hermes_cli import kanban as kc
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def conn(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    with kbc.connect_closing() as c:
        yield c


def _running(conn, *, age: int, cap: int = 60):
    """A dispatcher-claimed card with a real live worker process, started ``age`` seconds ago."""
    tid = kb.create_task(conn, title="slow", assignee="w", max_runtime_seconds=cap)
    run_id = kb.claim_task(conn, tid).current_run_id
    proc = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE)
    kbd._set_worker_pid(conn, tid, proc.pid)
    with kb.write_txn(conn):
        conn.execute("UPDATE task_runs SET started_at = started_at - ? WHERE id = ?", (age, run_id))
        conn.execute("UPDATE tasks SET started_at = started_at - ? WHERE id = ?", (age, tid))
    return tid, run_id, proc


def _end(proc):
    proc.kill()
    proc.wait()


def test_a_timed_out_run_says_how_far_it_got(conn):
    tid, run_id, proc = _running(conn, age=100)
    try:
        stalled = {"api_calls": 1, "activity": "waiting for stream response (510s, no chunks yet)"}
        assert kbd.heartbeat_worker(conn, tid, expected_run_id=run_id, progress=stalled)
        assert kbd.heartbeat_worker(conn, tid, expected_run_id=run_id, note="manual")  # carries none
        assert kbd.enforce_max_runtime(conn) == [tid]
        run = conn.execute("SELECT outcome, metadata FROM task_runs WHERE id = ?", (run_id,)).fetchone()
        assert run["outcome"] == "timed_out"
        assert kb._json_dict(run["metadata"])["last_progress"] == stalled
    finally:
        _end(proc)


def test_a_worker_that_dies_before_its_cap_is_still_a_crash(conn):
    tid, run_id, proc = _running(conn, age=30)
    _end(proc)
    assert kbd.enforce_max_runtime(conn) == []
    assert kbd.detect_crashed_workers(conn) == [tid]
    assert conn.execute("SELECT outcome FROM task_runs WHERE id = ?", (run_id,)).fetchone()[0] == "crashed"


def test_the_auto_heartbeat_carries_progress(conn, monkeypatch):
    from tools import kanban_tools as kt

    tid = kb.create_task(conn, title="beat", assignee="w")
    run_id = kb.claim_task(conn, tid).current_run_id
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run_id))
    monkeypatch.setattr(kt, "_auto_heartbeat_last_attempt", -1e9)
    kt.heartbeat_current_worker_from_env(api_calls=3, activity="executing tool: terminal")
    beats = [e.payload for e in kb.list_events(conn, tid) if e.kind == "heartbeat"]
    assert beats == [{"progress": {"api_calls": 3, "activity": "executing tool: terminal"}}]


def test_edit_rebudgets_a_parked_card_but_never_a_running_one(conn):
    tid = kb.create_task(conn, title="heavy", assignee="w", max_runtime_seconds=5400)
    kc.run_slash(f"edit {tid} --max-runtime 3h --max-retries 1")
    task = kb.get_task(conn, tid)
    assert (task.max_runtime_seconds, task.max_retries, task.title) == (10800, 1, "heavy")
    edited = [e.payload for e in kb.list_events(conn, tid) if e.kind == "edited"]
    assert edited == [{"fields": ["max_runtime_seconds", "max_retries"],
                       "max_runtime_seconds": 10800, "max_retries": 1}]
    kc.run_slash(f"edit {tid} --max-runtime 0")
    assert kb.claim_task(conn, tid) is not None
    kc.run_slash(f"edit {tid} --max-runtime 9h")
    assert kb.get_task(conn, tid).max_runtime_seconds == 10800
