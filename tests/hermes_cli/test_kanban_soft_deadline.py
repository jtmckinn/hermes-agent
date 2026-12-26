"""A runtime cap is a deadline to report against (t_faeb89d2): what a stopped run leaves on the
card, the overrun allowance apart from the crash one, and the bound on soft-deadline parks."""

from __future__ import annotations

import datetime
import subprocess
import sys
import time
from pathlib import Path

import pytest

from hermes_cli import kanban as kc
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_diagnostics as kdiag
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session

CAP = 60
WARNED = 50  # past 80% of CAP, still under it
OVER = 100
SECRET = "sk-ant-api03-" + "A1b2C3d4" * 8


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


@pytest.fixture
def worker():
    """Real live worker processes, reaped at the end."""
    procs = []

    def start():
        procs.append(subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE))
        return procs[-1]

    yield start
    for proc in procs:
        proc.kill()
        proc.wait()


def _card(conn, **fields):
    return kb.create_task(conn, title="slow", assignee="w", **{"max_runtime_seconds": CAP, **fields})


def _run(conn, tid, proc, *, age):
    """Claim ``tid`` for ``proc`` as the dispatcher does, started ``age`` seconds ago."""
    claim = kb.claim_review_task if kb.get_task(conn, tid).status == "review" else kb.claim_task
    run_id = claim(conn, tid).current_run_id
    kbd._set_worker_pid(conn, tid, proc.pid)
    with kb.write_txn(conn):
        conn.execute("UPDATE task_runs SET started_at = started_at - ? WHERE id = ?", (age, run_id))
        conn.execute("UPDATE tasks SET started_at = started_at - ? WHERE id = ?", (age, tid))
    return run_id


def _overrun(conn, tid, worker):
    run_id = _run(conn, tid, worker(), age=OVER)
    assert kbd.enforce_max_runtime(conn) == [tid]
    return run_id


def _crash(conn, tid, worker):
    proc = worker()
    _run(conn, tid, proc, age=1)
    proc.kill()
    proc.wait()
    assert kbd.detect_crashed_workers(conn) == [tid]


def _park(conn, tid, run_id, reason="PARTIAL: half done"):
    until = datetime.datetime.fromtimestamp(time.time() - 1).astimezone().isoformat()
    assert kb.schedule_task(conn, tid, reason=reason, expected_run_id=run_id, until=until)


def _status(conn, tid):
    return kb.get_task(conn, tid).status


def _payload(conn, tid, kind):
    return [e.payload for e in kb.list_events(conn, tid) if e.kind == kind][-1]


def _run_row(conn, run_id):
    return conn.execute("SELECT outcome, summary, error, metadata FROM task_runs WHERE id = ?", (run_id,)).fetchone()


@pytest.fixture
def transcript(conn, tmp_path):
    """Give a run the session its owner admitted it into, holding ``messages``."""
    root = tmp_path / "profile"
    root.mkdir()
    store = open_persistence(profile_scope(home=root), eager=True)

    def admit(tid, run_id, *messages):
        seed_session(store, f"s-{run_id}", "kanban")
        seed_messages(store, f"s-{run_id}", {"role": "user", "content": f"work kanban task {tid}"}, *messages)
        with kb.write_txn(conn):
            kb._append_event(conn, tid, "owner_admitted",
                             {"db": str(root / "state.db"), "session_id": f"s-{run_id}"}, run_id=run_id)

    monkey = pytest.MonkeyPatch()
    # The admission ledger is not under test here: nothing pauses the enforcer.
    monkey.setattr("hermes_cli.kanban_owner_recovery.owner_reclaim_blocked", lambda *a, **k: False)
    yield admit
    monkey.undo()
    store.close()


NOTICE = {"role": "assistant", "content": "An automated delivery was interrupted.", "display_kind": "failed_turn"}


# --- 2. the hard cap keeps what the run had saved -------------------------------------------


def test_a_stopped_run_keeps_a_redacted_bounded_summary_marked_unfinished(conn, worker, transcript):
    tid = _card(conn)
    run_id = _run(conn, tid, worker(), age=OVER)
    transcript(
        tid, run_id,
        {"role": "assistant", "content": f"Checked 3 of 9 files, key {SECRET}. " + "detail " * 400,
         "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "tool_name": "terminal", "content": "ok"}, NOTICE)
    kb.add_comment(conn, tid, "w", f"PARTIAL: files 1-3 done, token {SECRET}")
    kb.add_comment(conn, tid, "someone-else", "not this run's work")
    kb.add_attachment(conn, tid, filename="half.csv", stored_path="/x/half.csv")

    assert kbd.enforce_max_runtime(conn) == [tid]

    row = _run_row(conn, run_id)
    summary = row["summary"]
    assert row["outcome"] == "timed_out" and summary.startswith("UNFINISHED")
    for kept in ("Checked 3 of 9 files", "terminal", "PARTIAL: files 1-3 done", "half.csv"):
        assert kept in summary
    assert SECRET not in summary and SECRET[:30] not in summary
    assert "someone-else" not in summary and "not this run's work" not in summary
    assert "automated delivery" not in summary  # the owner's notice, not the model's words
    assert len(summary) <= 2000
    # The next attempt reads it in its own context.
    assert "Checked 3 of 9 files" in kb.build_worker_context(conn, tid)


def test_a_model_that_never_answers_is_recorded_as_that(conn, worker, transcript):
    tid = _card(conn)
    run_id = _run(conn, tid, worker(), age=OVER)
    transcript(tid, run_id, NOTICE)
    kbd.heartbeat_worker(conn, tid, expected_run_id=run_id,
                         progress={"api_calls": 0, "activity": "waiting for orca-qfn-electro"})
    assert kbd.enforce_max_runtime(conn) == [tid]
    row = _run_row(conn, run_id)
    assert "No model reply finished" in row["summary"] and "orca-qfn-electro" in row["summary"]
    assert "no model reply finished" in row["error"]
    event = _payload(conn, tid, "timed_out")
    assert (event["cause"], event["overruns"], event["overrun_limit"]) == ("no_model_reply", 1, 2)
    assert (_status(conn, tid), kb.get_task(conn, tid).consecutive_failures) == ("ready", 0)


def test_an_unreadable_transcript_never_stops_the_booking(conn, worker, transcript):
    tid = _card(conn)
    run_id = _run(conn, tid, worker(), age=OVER)
    with kb.write_txn(conn):
        kb._append_event(conn, tid, "owner_admitted", {"db": "/nowhere/state.db", "session_id": "s"}, run_id=run_id)
    assert kbd.enforce_max_runtime(conn) == [tid]
    row = _run_row(conn, run_id)
    assert row["outcome"] == "timed_out" and "could not be read" in row["summary"]
    assert "cause" not in _payload(conn, tid, "timed_out")  # unknown is not "no reply"


# --- 3. overruns and crashes have separate allowances ---------------------------------------


def test_a_crash_and_an_overrun_do_not_add_up(conn, worker):
    tid = _card(conn)
    _crash(conn, tid, worker)
    _overrun(conn, tid, worker)
    assert (_status(conn, tid), kb.get_task(conn, tid).consecutive_failures) == ("ready", 1)


def test_repeated_overruns_block_and_stay_blocked_until_a_person_decides(conn, worker):
    tid = _card(conn)
    _overrun(conn, tid, worker)
    first = _payload(conn, tid, "timed_out")
    assert (first["will_retry"], first["overruns"], _status(conn, tid)) == (True, 1, "ready")
    _overrun(conn, tid, worker)
    last, gave_up = _payload(conn, tid, "timed_out"), _payload(conn, tid, "gave_up")
    assert (last["will_retry"], last["overruns"]) == (False, 2)
    assert (gave_up["trigger_outcome"], gave_up["failures"], gave_up["effective_limit"]) == ("timed_out", 2, 2)
    assert "runtime overrun 2 of 2" in gave_up["error"]
    kb.recompute_ready(conn)
    assert (_status(conn, tid), kb.get_task(conn, tid).consecutive_failures) == ("blocked", 0)
    assert f"runtime cap: {CAP}s; stopped at it 2 time(s) in a row, blocks at 2" in kc.run_slash(f"show {tid}")
    task, events, runs = kb.get_task(conn, tid), kb.list_events(conn, tid), kb.list_runs(conn, tid)
    diags = kdiag.compute_task_diagnostics(task, events, runs)
    assert [d.kind for d in diags if d.kind == "repeated_failures"], "a card blocked by overruns must be visible"
    # Unblocking is the decision: the streak starts over.
    assert kb.unblock_task(conn, tid)
    _overrun(conn, tid, worker)
    assert (_payload(conn, tid, "timed_out")["overruns"], _status(conn, tid)) == (1, "ready")


def test_the_cards_own_retry_limit_and_a_new_assignee_still_apply(conn, worker):
    tid = _card(conn, max_retries=1)
    _overrun(conn, tid, worker)
    assert _status(conn, tid) == "blocked"
    kb.assign_task(conn, tid, "other")  # a fresh profile starts fresh, as for failures
    kb.recompute_ready(conn)
    assert _status(conn, tid) == "ready"


def test_a_reviewer_stopped_at_its_cap_resumes_the_review_after_the_give_up(conn, worker):
    tid = _card(conn, max_retries=1)
    run_id = _run(conn, tid, worker(), age=1)
    assert kb.request_review(conn, tid, summary="built", expected_run_id=run_id)
    _overrun(conn, tid, worker)
    assert _status(conn, tid) == "blocked"
    assert kb.unblock_task(conn, tid) and _status(conn, tid) == "review"


def test_the_crash_event_says_whether_a_retry_follows(conn, worker):
    tid = _card(conn)
    _crash(conn, tid, worker)
    assert (_payload(conn, tid, "crashed")["will_retry"], _status(conn, tid)) == (True, "ready")
    _crash(conn, tid, worker)
    assert (_payload(conn, tid, "crashed")["will_retry"], _status(conn, tid)) == (False, "blocked")
    kinds = [e.kind for e in kb.list_events(conn, tid) if e.kind in ("crashed", "gave_up")]
    assert kinds == ["crashed", "crashed", "gave_up"]


# --- 4. soft-deadline parks are bounded -----------------------------------------------------


def test_the_third_soft_deadline_park_in_a_row_blocks_and_keeps_its_result(conn, worker):
    tid = _card(conn)
    for n in (1, 2):
        _park(conn, tid, _run(conn, tid, worker(), age=WARNED))
        assert _status(conn, tid) == "scheduled"
        event = _payload(conn, tid, "scheduled")
        assert (event["soft_deadline"], event["deadline_parks"], event["deadline_park_limit"]) == (True, n, 2)
        kb.recompute_ready(conn)
        assert _status(conn, tid) == "ready"
    _park(conn, tid, _run(conn, tid, worker(), age=WARNED), reason="PARTIAL: rows 1-40")
    reason = _payload(conn, tid, "blocked")["reason"]
    assert _status(conn, tid) == "blocked" and "PARTIAL: rows 1-40" in reason and "2 runs in a row" in reason
    kb.recompute_ready(conn)
    assert _status(conn, tid) == "blocked"
    assert kb.unblock_task(conn, tid)
    _park(conn, tid, _run(conn, tid, worker(), age=WARNED))
    assert _payload(conn, tid, "scheduled")["deadline_parks"] == 1


def test_parks_and_overruns_cannot_alternate_forever(conn, worker):
    tid = _card(conn)
    _park(conn, tid, _run(conn, tid, worker(), age=WARNED))
    kb.recompute_ready(conn)
    _overrun(conn, tid, worker)
    _park(conn, tid, _run(conn, tid, worker(), age=WARNED))
    kb.recompute_ready(conn)
    _overrun(conn, tid, worker)
    assert _status(conn, tid) == "blocked"


def test_waiting_for_a_clock_is_not_a_soft_deadline_park(conn, worker):
    tid = _card(conn)
    for _ in range(4):
        _park(conn, tid, _run(conn, tid, worker(), age=5), reason="window opens at 22:00")
        assert "soft_deadline" not in _payload(conn, tid, "scheduled")
        kb.recompute_ready(conn)
    uncapped = _card(conn, max_runtime_seconds=None)
    _park(conn, uncapped, _run(conn, uncapped, worker(), age=9000))
    assert "soft_deadline" not in _payload(conn, uncapped, "scheduled")


def test_an_early_partial_park_counts_and_an_operators_does_not(conn, worker):
    tid = _card(conn)
    _park(conn, tid, _run(conn, tid, worker(), age=5), reason="**PARTIAL** early")
    assert _payload(conn, tid, "scheduled")["deadline_parks"] == 1
    kb.recompute_ready(conn)
    _run(conn, tid, worker(), age=WARNED)
    _park(conn, tid, None)
    assert "soft_deadline" not in _payload(conn, tid, "scheduled")


@pytest.mark.parametrize("wake", ["timer", "operator"])
def test_a_parked_review_wakes_as_a_review(conn, worker, wake):
    tid = _card(conn)
    run_id = _run(conn, tid, worker(), age=1)
    assert kb.request_review(conn, tid, summary="built", expected_run_id=run_id)
    _park(conn, tid, _run(conn, tid, worker(), age=WARNED))
    kb.recompute_ready(conn) if wake == "timer" else kb.unblock_task(conn, tid)
    assert _status(conn, tid) == "review"


def test_a_review_parked_before_the_event_named_its_phase_still_wakes_as_a_review(conn, worker):
    tid = _card(conn)
    run_id = _run(conn, tid, worker(), age=1)
    assert kb.request_review(conn, tid, summary="built", expected_run_id=run_id)
    _park(conn, tid, _run(conn, tid, worker(), age=WARNED))
    with kb.write_txn(conn):
        conn.execute("UPDATE task_events SET payload = '{\"reason\": \"old\"}' WHERE kind = 'scheduled'")
    kb.recompute_ready(conn)
    assert _status(conn, tid) == "review"


def test_the_worker_is_told_its_soft_deadline_up_front(conn, worker):
    tid = _card(conn, max_runtime_seconds=600)
    run_id = _run(conn, tid, worker(), age=0)
    started = conn.execute("SELECT started_at FROM task_runs WHERE id = ?", (run_id,)).fetchone()[0]
    clock = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(started + 480))
    context = kb.build_worker_context(conn, tid)
    assert "Max runtime: 600s\n" in context and f"Soft deadline: {clock}" in context
