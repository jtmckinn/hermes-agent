"""Dependency refusals name the open parents on every surface.

``complete_task`` reports every refusal as bare ``False``. On the CLI surface
the open PRs #110323/#110330/#110334 make the parents refusal actionable;
the worker-facing TOOL surface (``tools/kanban_tools._handle_complete`` — the
call a dispatcher-owned worker actually makes) collapsed it into
"unknown id, stale run, or already terminal", sending the worker/operator
chasing stale runs while the real blocker was a reopened or unfinished parent.
"""
import json

import pytest


@pytest.fixture
def running_child_with_parent(monkeypatch, tmp_path):
    """A claimed (running) child whose parent is NOT done. Returns ids."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_PROFILE", "test-worker")
    monkeypatch.delenv("HERMES_SESSION_ID", raising=False)
    from pathlib import Path as _Path
    monkeypatch.setattr(_Path, "home", lambda: tmp_path)

    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    conn = kbc.connect()
    try:
        parent_id = kb.create_task(conn, title="parent gate", assignee="op")
        assert kb.complete_task(conn, parent_id, result="parent shipped")
        child_id = kb.create_task(
            conn, title="child work", assignee="test-worker", parents=[parent_id])
        assert kb.claim_task(conn, child_id) is not None
        run_id = kb._current_run_id(conn, child_id)
        # Parent reopens mid-run: the #113373 timeline.
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET status = 'todo', completed_at = NULL WHERE id = ?",
                (parent_id,),
            )
    finally:
        conn.close()
    monkeypatch.setenv("HERMES_KANBAN_TASK", child_id)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run_id))
    return parent_id, child_id


def test_complete_names_unsatisfied_parent(running_child_with_parent):
    """The refusal names the blocking parent instead of crying stale run."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from tools import kanban_tools as kt

    parent_id, child_id = running_child_with_parent
    out = json.loads(kt._handle_complete(
        {"task_id": child_id, "summary": "genuinely done work"}))
    assert out.get("error")
    assert parent_id in out["error"]
    assert "parent" in out["error"].lower()
    assert "stale run" not in out["error"]
    # Nothing mutated: the run is still open for a retry after the parent.
    conn = kbc.connect()
    try:
        assert kb.get_task(conn, child_id).status == "running"
    finally:
        conn.close()
    # The board view names the same parents on the running card.
    shown = json.loads(kt._handle_show({"task_id": child_id}))
    assert shown["unsatisfied_parents"] == [{"id": parent_id, "status": "todo"}]


def test_complete_scheduled_names_status_not_stale_failure(monkeypatch, tmp_path):
    """A parked (``scheduled``) card is refused for its status, not with an old run's error.

    The tool used to echo ``last_failure_error`` from an earlier, unrelated run
    (e.g. a quota wall), so the operator chased a rate limit while the real
    refusal was that ``complete_task`` never accepts a ``scheduled`` card.
    """
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    monkeypatch.delenv("HERMES_SESSION_ID", raising=False)
    from pathlib import Path as _Path
    monkeypatch.setattr(_Path, "home", lambda: tmp_path)
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from tools import kanban_tools as kt
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="parked go-live", assignee="op")
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET status = 'scheduled', "
                "last_failure_error = 'pid 1 exited rate-limited (quota wall)' WHERE id = ?",
                (tid,),
            )
    finally:
        conn.close()
    out = json.loads(kt._handle_complete({"task_id": tid, "summary": "proved live"}))
    assert out.get("error")
    assert "scheduled" in out["error"]
    assert "quota wall" not in out["error"]


def test_cli_complete_names_unsatisfied_parent(running_child_with_parent, monkeypatch, capsys):
    """`hermes kanban complete` (operator, --force) reports the same blockers."""
    import argparse

    from hermes_cli import kanban as kc

    parent_id, child_id = running_child_with_parent
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    rc = kc._cmd_complete(argparse.Namespace(
        task_ids=[child_id], result=None, summary=None, metadata=None, force=True))
    out = capsys.readouterr()
    assert rc != 0
    assert parent_id in out.out + out.err
    assert "unknown id or terminal state" not in out.out + out.err


def test_cli_complete_scheduled_names_status(monkeypatch, tmp_path, capsys):
    """`hermes kanban complete` on a parked card names its status, not "terminal state"."""
    import argparse

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    from pathlib import Path as _Path
    monkeypatch.setattr(_Path, "home", lambda: tmp_path)
    from hermes_cli import kanban as kc
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="parked", assignee="op")
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status = 'scheduled' WHERE id = ?", (tid,))
    finally:
        conn.close()
    rc = kc._cmd_complete(argparse.Namespace(
        task_ids=[tid], result="proved", summary=None, metadata=None, force=True))
    out = capsys.readouterr()
    assert rc != 0
    assert "'scheduled'" in out.out + out.err
    assert "terminal state" not in out.out + out.err
