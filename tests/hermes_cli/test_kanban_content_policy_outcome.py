"""A provider content block is terminal card evidence, not a retryable crash."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli.turn_exit import turn_exit_code


PROVIDER_ERROR = "This request was flagged for possible cybersecurity risk. Please modify and try again."


@pytest.fixture
def conn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "0")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(kbd, "_profile_exists_fn", lambda: None)
    kbd._recent_worker_exits.clear()
    kb.init_db()
    with kbc.connect() as board:
        yield board


def _dead_pid() -> int:
    proc = subprocess.Popen(["true"])
    proc.wait()
    return proc.pid


def test_content_policy_block_is_typed_terminal_and_never_claimed_twice(conn):
    """Runs 4315/4316: the normalized Sol result must settle once, not re-admit unchanged work."""
    host = kb._claimer_id().split(":", 1)[0]
    task_id = kb.create_task(conn, title="content-policy block", assignee="hermes-worker", max_retries=5)
    claimed = kb.claim_task(conn, task_id, claimer=f"{host}:owner")
    assert claimed is not None

    submitter, interpreter = _dead_pid(), _dead_pid()
    assert submitter != interpreter
    kbd._set_worker_pid(conn, task_id, submitter)
    provider_result = {
        "failed": True,
        "completed": False,
        "failure_reason": "content_policy_blocked",
        "error": PROVIDER_ERROR,
    }
    exit_code = turn_exit_code(provider_result, kanban_worker=True)
    with kb.write_txn(conn):
        kb._append_event(
            conn,
            task_id,
            "worker_bound",
            {"pid": interpreter, "claim_lock": claimed.claim_lock, "started_at": "fixture"},
            run_id=claimed.current_run_id,
        )
        kb._append_event(
            conn,
            task_id,
            "worker_result",
            {
                "pid": interpreter,
                "claim_lock": claimed.claim_lock,
                "exit_code": exit_code,
                "last_output": PROVIDER_ERROR,
            },
            run_id=claimed.current_run_id,
        )
    log = kb.worker_log_path(task_id)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(PROVIDER_ERROR + "\n", encoding="utf-8")

    kbd.detect_crashed_workers(conn)
    second_tick = kbd.dispatch_once(conn, spawn_fn=lambda *_args, **_kwargs: 990002, max_spawn=1)

    first_run = conn.execute(
        "SELECT outcome, error FROM task_runs WHERE id=?", (claimed.current_run_id,)
    ).fetchone()
    task = kb.get_task(conn, task_id)
    assert task is not None
    claims = conn.execute(
        "SELECT COUNT(*) FROM task_events WHERE task_id=? AND kind='claimed'", (task_id,)
    ).fetchone()[0]
    observed = {
        "first_outcome": first_run["outcome"],
        "status": task.status,
        "second_spawned": [row[0] for row in second_tick.spawned],
        "claim_count": claims,
        "run_kept_provider_error": PROVIDER_ERROR in (first_run["error"] or ""),
        "task_kept_provider_error": PROVIDER_ERROR in (task.last_failure_error or ""),
    }
    assert observed == {
        "first_outcome": "content_policy_blocked",
        "status": "blocked",
        "second_spawned": [],
        "claim_count": 1,
        "run_kept_provider_error": True,
        "task_kept_provider_error": True,
    }, json.dumps(observed, indent=2)


def test_transient_provider_failure_still_retries_without_spending_failure_budget(conn):
    host = kb._claimer_id().split(":", 1)[0]
    task_id = kb.create_task(conn, title="transient provider failure", assignee="hermes-worker")
    claimed = kb.claim_task(conn, task_id, claimer=f"{host}:owner")
    assert claimed is not None

    submitter, interpreter = _dead_pid(), _dead_pid()
    kbd._set_worker_pid(conn, task_id, submitter)
    exit_code = turn_exit_code(
        {"failed": True, "completed": False, "failure_reason": "timeout"},
        kanban_worker=True,
    )
    with kb.write_txn(conn):
        kb._append_event(
            conn,
            task_id,
            "worker_bound",
            {"pid": interpreter, "claim_lock": claimed.claim_lock, "started_at": "fixture"},
            run_id=claimed.current_run_id,
        )
        kb._append_event(
            conn,
            task_id,
            "worker_result",
            {
                "pid": interpreter,
                "claim_lock": claimed.claim_lock,
                "exit_code": exit_code,
                "last_output": "provider timeout",
            },
            run_id=claimed.current_run_id,
        )

    kbd.detect_crashed_workers(conn)
    retry_tick = kbd.dispatch_once(conn, spawn_fn=lambda *_args, **_kwargs: 990003, max_spawn=1)

    first_outcome = conn.execute(
        "SELECT outcome FROM task_runs WHERE id=?", (claimed.current_run_id,)
    ).fetchone()[0]
    task = kb.get_task(conn, task_id)
    assert task is not None
    assert first_outcome == "rate_limited"
    assert task.status == "running"
    assert task.consecutive_failures == 0
    assert [row[0] for row in retry_tick.spawned] == [task_id]


def test_successful_worker_claims_binds_heartbeats_and_completes_with_nonempty_artifact(conn):
    task_id = kb.create_task(conn, title="successful worker", assignee="hermes-worker")
    claimed = kb.claim_task(conn, task_id, claimer="fixture:success")
    assert claimed is not None

    with kb.write_txn(conn):
        kb._append_event(
            conn,
            task_id,
            "worker_bound",
            {"pid": 990004, "claim_lock": claimed.claim_lock, "started_at": "fixture"},
            run_id=claimed.current_run_id,
        )
    assert kbd.heartbeat_worker(
        conn, task_id, note="fixture progress", expected_run_id=claimed.current_run_id
    )
    payload = b"verified successful worker artifact\n"
    kb.store_attachment_bytes(
        conn,
        task_id,
        "result.txt",
        payload,
        content_type="text/plain",
        uploaded_by="hermes-worker",
    )
    assert kb.complete_task(
        conn,
        task_id,
        summary="successful worker completed",
        expected_run_id=claimed.current_run_id,
    )

    task = kb.get_task(conn, task_id)
    assert task is not None and task.status == "done"
    run = conn.execute(
        "SELECT outcome, last_heartbeat_at FROM task_runs WHERE id=?", (claimed.current_run_id,)
    ).fetchone()
    attachment = conn.execute(
        "SELECT stored_path, size FROM task_attachments WHERE task_id=?", (task_id,)
    ).fetchone()
    kinds = {
        row[0]
        for row in conn.execute("SELECT kind FROM task_events WHERE task_id=?", (task_id,)).fetchall()
    }
    assert run["outcome"] == "completed" and run["last_heartbeat_at"] is not None
    assert {"claimed", "worker_bound", "heartbeat", "attached", "completed"} <= kinds
    assert attachment["size"] == len(payload) > 0
    assert Path(attachment["stored_path"]).read_bytes() == payload
