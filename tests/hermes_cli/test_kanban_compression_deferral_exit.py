"""Regression (t_b9319d81): a SOFT compression deferral must not spend the terminal failure budget.

The producer contract (``agent.conversation_loop._compression_deferred_result``): both deferral
reasons end as ``compression_deferred`` with ``failed=False`` — a transient pause that self-heals
in ~3 minutes (the compression cooldown), never exhaustion. The exit mapper used to treat that
soft partial like any other partial: exit 1, which the dispatcher books as ``crashed``; two soft
deferrals parked a card ``gave_up`` although nothing had failed.

The fix rides the existing retry-later sentinel: a Kanban worker with a soft deferral exits
``KANBAN_RATE_LIMIT_EXIT_CODE``, which the dispatcher requeues WITHOUT counting a failure and the
respawn guard spaces (its cooldown outlasts the compression pause, so the next launch lands after
the window self-heals). Exit 0 was rejected on purpose: a clean exit while the card still runs is
booked as a protocol violation ("work succeeded, paperwork skipped") with its own 3-strike budget
and no spacing — wrong label and thrash inside the pause window.

What must NOT move: ``compression_exhausted`` stays terminal (exit 1), a plain partial stays 1,
and a non-worker one-shot keeps its historical exit 1 for the same result.
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

from agent.conversation_loop import _compression_deferred_result
from gateway import session_kanban
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli.turn_exit import turn_exit_code

RATE_LIMIT = kb.KANBAN_RATE_LIMIT_EXIT_CODE


def _fake_agent() -> SimpleNamespace:
    return SimpleNamespace(
        session_id="local-test-session",
        _compression_skipped_due_to_lock="peer:turn",
        _compression_blocked_transient="split-failure cooldown",
        _flush_status_buffer=lambda: None,
    )


def _soft_deferred(reason: str) -> dict:
    """The producer's exact output for one of its two documented soft reasons."""
    return _compression_deferred_result(_fake_agent(), [], 0, reason=reason)


@pytest.mark.parametrize("reason", ["lock", "transient_block"])
def test_producer_shape_is_a_soft_partial(reason):
    """Pin the producer contract the exit mapper relies on: soft, partial, never exhausted."""
    result = _soft_deferred(reason)
    assert result["failed"] is False
    assert result["compression_deferred"] is True
    assert not result.get("compression_exhausted")
    assert result["partial"] is True
    assert result["completed"] is False
    assert not result.get("failure_reason")


@pytest.mark.parametrize("reason", ["lock", "transient_block"])
def test_worker_deferral_exits_the_retry_later_sentinel(reason):
    """RED on base: the soft partial fell through to exit 1 and spent the gave_up budget."""
    assert turn_exit_code(_soft_deferred(reason), kanban_worker=True) == RATE_LIMIT


def test_non_worker_deferral_exit_unchanged():
    """Only the Kanban worker exit path changes; the one-shot CLI keeps its historical 1."""
    assert turn_exit_code(_soft_deferred("lock"), kanban_worker=False) == 1


def test_exhausted_and_other_partials_stay_terminal():
    """The sweep of the partial family: hard compression outcomes and plain partials keep exit 1,
    the content-policy result keeps its dedicated code — nothing widened past the soft contract."""
    exhausted = {
        "final_response": "overflow", "messages": [], "completed": False, "api_calls": 1,
        "error": "overflow", "partial": True,
        "failed": True, "compression_exhausted": True,
        "failure_reason": "context_overflow", "failure_retryable": False,
    }
    assert turn_exit_code(exhausted, kanban_worker=True) == 1
    assert turn_exit_code({"partial": True, "completed": False}, kanban_worker=True) == 1
    content_policy = {
        "completed": False, "failed": True,
        "failure_reason": "content_policy_blocked", "failure_retryable": False,
    }
    expected_policy = getattr(kb, "KANBAN_CONTENT_POLICY_EXIT_CODE", 1)
    assert turn_exit_code(content_policy, kanban_worker=True) == expected_policy


# ---------------------------------------------------------------- managed-worker booking ----

def _bound_claim(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    kb.init_db()
    path = kb.kanban_db_path()
    with kbc.connect_closing(path) as conn:
        task_id = kb.create_task(conn, title="deferral booking fixture", assignee="default")
        task = kb.claim_task(conn, task_id, claimer="private-host:owner")
        assert task is not None
        context = {"db": str(path), "task_id": task_id,
                   "run_id": task.current_run_id, "claim_lock": task.claim_lock}
        with kb.write_txn(conn):
            kb._append_event(conn, task_id, "worker_bound",
                             {"pid": os.getpid(), "claim_lock": task.claim_lock},
                             run_id=task.current_run_id)
    return path, context


def test_managed_worker_books_the_sentinel_for_a_real_deferral(tmp_path, monkeypatch):
    """Through the real booking leg (``_run_worker_turns`` → ``_record_worker_result``), the
    producer's actual deferred result records exit 75 — not the old 1 — on its exact run."""
    path, context = _bound_claim(tmp_path, monkeypatch)
    deferred = _soft_deferred("transient_block")
    monkeypatch.setattr(session_kanban, "_run_task_turns", lambda *_a, **_k: deferred)
    frame = {"policy": {"kanban_json": json.dumps(context)}}

    assert session_kanban.run_worker_turns(SimpleNamespace(), frame, []) is deferred
    assert session_kanban.worker_exit_code(path, context) == RATE_LIMIT


# ---------------------------------------------------------------- dispatcher budget ----

@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    from pathlib import Path
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _seed_deferral_run(conn, tid: str, *, claimer: str, pid: int) -> int:
    """One worker launched inside a compression-pause window: real deferred result → real exit
    code → dead-pid crash sweep books the run."""
    kb.claim_task(conn, tid, claimer=claimer)
    run_id = kb.get_task(conn, tid).current_run_id
    exit_code = turn_exit_code(_soft_deferred("transient_block"), kanban_worker=True)
    kb._append_event(
        conn, tid, "worker_result",
        {"pid": pid, "claim_lock": claimer, "exit_code": exit_code,
         "last_output": "Context compression is temporarily paused after a recent failed attempt."},
        run_id=run_id,
    )
    conn.execute("UPDATE tasks SET worker_pid=? WHERE id=?", (pid, tid))
    conn.commit()
    kbd._record_worker_exit(pid, exit_code << 8)
    kbd.detect_crashed_workers(conn)
    return run_id


def test_two_soft_deferrals_requeue_without_spending_the_gave_up_budget(kanban_home, monkeypatch):
    """The exact proof-r8 death: two consecutive soft deferrals. Base booked both as crashes
    (2 failures = effective_limit 2 → gave_up). After the fix both runs book as neutral
    ``rate_limited`` requeues and the card stays dispatchable."""
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setattr(kbd, "_profile_exists_fn", lambda: None)

    with kbc.connect() as conn:
        host = kb._claimer_id().split(":", 1)[0]
        tid = kb.create_task(conn, title="soft deferral census", assignee="default")

        first = _seed_deferral_run(conn, tid, claimer=f"{host}:w1", pid=71011)
        task = kb.get_task(conn, tid)
        assert task.status == "ready"
        assert task.consecutive_failures == 0
        outcome = conn.execute("SELECT outcome FROM task_runs WHERE id=?", (first,)).fetchone()
        assert outcome[0] == "rate_limited"

        second = _seed_deferral_run(conn, tid, claimer=f"{host}:w2", pid=71012)
        task = kb.get_task(conn, tid)
        assert task.status == "ready", "two soft deferrals must not park the card"
        assert task.consecutive_failures == 0
        outcomes = [row[0] for row in conn.execute(
            "SELECT outcome FROM task_runs WHERE task_id=? ORDER BY id", (tid,)).fetchall()]
        assert outcomes == ["rate_limited", "rate_limited"]
        kinds = {row[0] for row in conn.execute(
            "SELECT DISTINCT kind FROM task_events WHERE task_id=?", (tid,)).fetchall()}
        assert "gave_up" not in kinds and "crashed" not in kinds

        # The respawn guard spaces the next launch (its cooldown outlasts the ~189 s compression
        # pause) instead of an immediate exit-0 protocol-violation re-spawn.
        assert kbd.check_respawn_guard(conn, tid) == "rate_limit_cooldown"
