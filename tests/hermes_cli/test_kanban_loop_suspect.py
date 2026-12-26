"""Kernel tests for the `loop_suspect` task event (t_6529b244 Gap 2).

Covers the dedupe ladder and run fencing of ``kanban_db_dispatch.note_loop_suspect``,
plus the worker-side env bridge in ``tools.kanban_tools``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


@pytest.fixture
def running_task(kanban_home):
    conn = kbc.connect()
    tid = kb.create_task(conn, title="loop watch", assignee="w")
    task = kb.claim_task(conn, tid)
    assert task is not None and task.current_run_id is not None
    yield conn, tid, int(task.current_run_id)
    conn.close()


def _notes(conn, tid):
    return [ev for ev in kb.list_events(conn, tid) if ev.kind == "loop_suspect"]


def test_note_lands_scoped_to_the_run(running_task):
    conn, tid, run_id = running_task
    assert kbd.note_loop_suspect(
        conn, tid, run_id=run_id, tool_name="terminal",
        target_digest="d1", args_preview="terminal ls", streak=8,
    )
    events = _notes(conn, tid)
    assert len(events) == 1
    assert events[0].payload == {
        "tool": "terminal", "target": "terminal ls", "target_digest": "d1", "streak": 8,
    }


def test_ladder_dedupes_close_streaks_and_admits_escalation(running_task):
    conn, tid, run_id = running_task
    kbd.note_loop_suspect(conn, tid, run_id=run_id, tool_name="read_file",
                          target_digest="d1", args_preview="read x", streak=8)
    # 9, 12, 31 — under 4x the recorded 8: deduped, the loop already has one witness.
    for streak in (9, 12, 31):
        assert not kbd.note_loop_suspect(conn, tid, run_id=run_id, tool_name="read_file",
                                         target_digest="d1", args_preview="read x", streak=streak)
    assert len(_notes(conn, tid)) == 1
    # 32 — the loop is four times deeper than the first claim: a fresh witness lands.
    assert kbd.note_loop_suspect(conn, tid, run_id=run_id, tool_name="read_file",
                                 target_digest="d1", args_preview="read x", streak=32)
    assert [ev.payload["streak"] for ev in _notes(conn, tid)] == [8, 32]


def test_different_target_gets_its_own_ladder(running_task):
    conn, tid, run_id = running_task
    kbd.note_loop_suspect(conn, tid, run_id=run_id, tool_name="read_file",
                          target_digest="d1", args_preview="read x", streak=32)
    # Same streak against a different digest is a NEW suspect, not an escalation of d1.
    assert kbd.note_loop_suspect(conn, tid, run_id=run_id, tool_name="read_file",
                                 target_digest="d2", args_preview="read y", streak=8)
    assert {ev.payload["target_digest"] for ev in _notes(conn, tid)} == {"d1", "d2"}


def test_stale_run_is_fenced(running_task):
    conn, tid, run_id = running_task
    assert not kbd.note_loop_suspect(conn, tid, run_id=run_id + 999, tool_name="terminal",
                                     target_digest="d1", args_preview="terminal ls", streak=8)
    assert _notes(conn, tid) == []
    # And a terminal task rejects notes too (fence re-checked on task status).
    kb.complete_task(conn, tid, result="done")
    assert not kbd.note_loop_suspect(conn, tid, run_id=run_id, tool_name="terminal",
                                     target_digest="d1", args_preview="terminal ls", streak=40)


def test_env_bridge_writes_for_scoped_worker(running_task, monkeypatch):
    import tools.kanban_tools as kt

    conn, tid, run_id = running_task
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run_id))
    assert kt.note_worker_loop_suspect_from_env("terminal", "terminal ls", 8, "d1") is True
    events = _notes(conn, tid)
    assert len(events) == 1 and events[0].payload["tool"] == "terminal"

    # A run id that no longer matches the live row must not write through the bridge.
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run_id + 5))
    assert kt.note_worker_loop_suspect_from_env("terminal", "terminal ls", 40, "d1") is False

    # No task env: inert, never raises.
    monkeypatch.delenv("HERMES_KANBAN_TASK")
    assert kt.note_worker_loop_suspect_from_env("terminal", "terminal ls", 8, "d1") is False
