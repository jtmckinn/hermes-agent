"""A capped goal-mode card hands itself over at its soft deadline (t_85ea31b8). It used to have only
``kanban_block``: a person had to resume it after every run, and the second time sent it to triage."""

from __future__ import annotations

import json
import time
from datetime import datetime

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli.goals import kanban_loop
from tests.hermes_cli.test_kanban_soft_deadline import (  # noqa: F401 -- conn and worker are fixtures
    OVER, WARNED, _card, _payload, _run, _status, conn, worker,
)
from tools import kanban_tools as kt


@pytest.fixture
def tool(conn, worker, monkeypatch):  # noqa: F811
    """Run ``tid`` for ``age`` seconds, then make the worker's own tool call."""

    def call(handler, tid, *, age=WARNED, **args):
        run_id = _run(conn, tid, worker(), age=age)
        monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
        monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run_id))
        return json.loads(handler(args)), run_id

    return call


def _past():
    return datetime.fromtimestamp(time.time() - 1).astimezone().isoformat()


def _block(tool, conn, tid, reason, **kw):  # noqa: F811
    out, _ = tool(kt._handle_block, tid, reason=reason, kind="needs_input", **kw)
    assert out.get("ok") is True, out
    return _status(conn, tid)


# --- 1. two hand-overs continue by themselves, the third blocks ---


def test_a_goal_card_hands_over_twice_and_blocks_on_the_third(conn, tool):  # noqa: F811
    tid = _card(conn, goal_mode=True)
    for n in (1, 2):
        out, _ = tool(kt._handle_schedule, tid, reason=f"PARTIAL: {n} of 9", until=_past())
        assert out.get("ok") is True, out
        assert (_status(conn, tid), _payload(conn, tid, "scheduled")["deadline_parks"]) == ("scheduled", n)
        kb.recompute_ready(conn)
        assert _status(conn, tid) == "ready"
    tool(kt._handle_schedule, tid, reason="PARTIAL: 3 of 9", until=_past())
    assert _status(conn, tid) == "blocked" and "PARTIAL: 3 of 9" in _payload(conn, tid, "blocked")["reason"]
    kb.recompute_ready(conn)
    assert _status(conn, tid) == "blocked"


@pytest.mark.parametrize("goal_mode", [True, False])
def test_reaching_the_park_limit_again_after_an_unblock_is_no_unblock_loop(conn, tool, goal_mode):  # noqa: F811
    tid = _card(conn, goal_mode=goal_mode)
    for _ in range(2):
        for _ in range(3):
            tool(kt._handle_schedule, tid, reason="PARTIAL: more", until=_past())
            kb.recompute_ready(conn)
        assert _status(conn, tid) == "blocked"
        assert kb.unblock_task(conn, tid)


@pytest.mark.parametrize("card, age, args", [
    ({}, 5, {"reason": "window opens at 22:00", "until": "2099-01-01T00:00:00Z"}),
    ({}, WARNED, {"reason": "PARTIAL: half, no wake time"}),
    ({"max_runtime_seconds": None}, 9000, {"reason": "PARTIAL: half", "until": "2099-01-01T00:00:00Z"}),
])
def test_any_other_park_of_a_goal_card_is_still_refused(conn, tool, card, age, args):  # noqa: F811
    tid = _card(conn, goal_mode=True, **card)
    out, _ = tool(kt._handle_schedule, tid, age=age, **args)
    assert "goal_mode tasks can" in out["error"] and _status(conn, tid) == "running"


def test_an_operator_can_still_park_a_goal_card(conn):  # noqa: F811
    tid = _card(conn, goal_mode=True)
    assert kb.schedule_task(conn, tid, reason="after the holidays") and _status(conn, tid) == "scheduled"


# --- 2 and 3. a PARTIAL block is no unblock loop; a real one still is ---


def test_partial_blocks_in_a_row_never_reach_triage(conn, tool):  # noqa: F811
    tid = _card(conn, goal_mode=True)
    for done in (18, 30, 41):
        # t_46c96b44 blocked at 75% and 79% of its cap: the label decides, not the clock.
        assert _block(tool, conn, tid, f"PARTIAL: {done} of 43", age=45) == "blocked"
        assert kb.get_task(conn, tid).block_recurrences == 0
        assert kb.unblock_task(conn, tid)


def test_the_forced_block_after_the_park_limit_is_a_hand_over_whatever_its_words(conn, tool):  # noqa: F811
    # t_af3915d6 run 3: the notice sent the worker to kanban_block and it wrote
    # "Soft-deadline handover: ..." without the PARTIAL prefix. The notice's own instructed
    # block must not arm the triage counter, and it must be marked on the event.
    tid = _card(conn, goal_mode=True)
    for cycle in (1, 2):
        for n in (1, 2):
            out, _ = tool(kt._handle_schedule, tid, reason=f"PARTIAL: cycle {cycle} park {n}", until=_past())
            assert out.get("ok") is True, out
            kb.recompute_ready(conn)
        out, _ = tool(kt._handle_block, tid, reason="Soft-deadline handover: 33 of 60 lines done",
                      kind="needs_input")
        assert out.get("ok") is True, out
        ev = _payload(conn, tid, "blocked")
        assert _status(conn, tid) == "blocked", ev
        assert ev["deadline_handover"] is True and ev["recurrences"] == 0, ev
        assert kb.get_task(conn, tid).block_recurrences == 0
        assert kb.unblock_task(conn, tid)


def test_a_forced_block_after_the_park_limit_still_completes_the_third_arrival_path(conn, tool):  # noqa: F811
    # Same shape as the live proof: two parks self-wake, the third arrival blocks. Then the
    # worker's park attempt at the exhausted limit converts to the marked block as well.
    tid = _card(conn, goal_mode=True)
    for n in (1, 2):
        assert tool(kt._handle_schedule, tid, reason=f"PARTIAL: {n} of 9", until=_past())[0].get("ok") is True
        kb.recompute_ready(conn)
        assert _status(conn, tid) == "ready"
    out, _ = tool(kt._handle_schedule, tid, reason="PARTIAL: 3 of 9", until=_past())
    assert out.get("ok") is True and _status(conn, tid) == "blocked"
    assert _payload(conn, tid, "blocked")["deadline_handover"] is True
    assert "block_loop_detected" not in [r["kind"] for r in conn.execute(
        "SELECT kind FROM task_events WHERE task_id = ?", (tid,)).fetchall()]


def test_an_unlabelled_late_block_without_a_park_streak_is_still_counted(conn, tool):  # noqa: F811
    # Negative control: the exemption is the notice's forced-block case, not "any late block".
    tid = _card(conn, goal_mode=True)
    assert _block(tool, conn, tid, "Registry access denied", age=WARNED) == "blocked"
    assert _payload(conn, tid, "blocked").get("deadline_handover") is None
    assert kb.unblock_task(conn, tid)
    assert _block(tool, conn, tid, "Registry access denied", age=WARNED) == "triage"


@pytest.mark.parametrize("age", [5, WARNED])
def test_a_real_unblock_loop_still_goes_to_triage(conn, tool, age):  # noqa: F811
    tid = _card(conn, goal_mode=True)
    assert _block(tool, conn, tid, "Which store is this for?", age=age) == "blocked"
    kb.unblock_task(conn, tid)
    # A hand-over in between neither adds to the count nor clears it.
    assert _block(tool, conn, tid, "PARTIAL: 3 of 9") == "blocked"
    kb.unblock_task(conn, tid)
    assert _block(tool, conn, tid, "Which store is this for?", age=age) == "triage"


def test_the_label_exempts_nothing_on_a_card_without_a_cap(conn, tool):  # noqa: F811
    tid = _card(conn, goal_mode=True, max_runtime_seconds=None)
    assert _block(tool, conn, tid, "PARTIAL: half") == "blocked"
    kb.unblock_task(conn, tid)
    assert _block(tool, conn, tid, "PARTIAL: half") == "triage"


def test_a_stuck_goal_run_is_still_stopped_at_its_cap(conn, worker):  # noqa: F811
    tid = _card(conn, goal_mode=True)
    for expected in ("ready", "blocked"):
        _run(conn, tid, worker(), age=OVER)
        assert kbd.enforce_max_runtime(conn) == [tid] and _status(conn, tid) == expected


# --- 4. the judge still decides completion ---


def test_the_judge_still_rejects_completing_partial_work(conn, tool, monkeypatch):  # noqa: F811
    monkeypatch.setattr(kt, "_goal_judge_available", lambda: True)
    monkeypatch.setattr(kt, "judge_goal", lambda **_: ("continue", "25 of 43 remain", False, None, False))
    tid = _card(conn, goal_mode=True)
    out, _ = tool(kt._handle_complete, tid, summary="PARTIAL: 18 of 43")
    assert "rejected by judge" in out["error"] and _status(conn, tid) == "running"


def test_a_hand_over_stops_the_goal_loop_and_leaves_the_card_open(conn, tool, monkeypatch):  # noqa: F811
    judged = []
    monkeypatch.setattr(kanban_loop, "judge_goal", lambda *a, **k: judged.append(a))
    tid = _card(conn, goal_mode=True)
    out, run_id = tool(kt._handle_schedule, tid, reason="PARTIAL: 18 of 43", until=_past())
    assert out.get("ok") is True, out
    turns, blocks = [], []
    result = kanban_loop.run_kanban_goal_loop(
        task_id=tid, goal_text="all 43", first_response="PARTIAL", run_turn=turns.append,
        task_status_fn=lambda: kb.goal_run_status(conn, tid, run_id), block_fn=blocks.append)
    assert (result["outcome"], judged, turns, blocks) == ("stopped", [], [], [])
    assert _status(conn, tid) == "scheduled"


def test_the_forced_block_notice_asks_for_the_partial_label():
    # The worker follows this sentence verbatim; it must produce the label the kernel exempts on
    # even without the structural park-streak arm (agent.kanban_deadline, parks >= limit).
    from hermes_cli.kanban_constants import DEADLINE_PARK_LIMIT
    from agent.kanban_deadline import KanbanDeadline
    text = KanbanDeadline(started_at=0.0, cap_seconds=300, budget_seconds=300,
                          parks=DEADLINE_PARK_LIMIT).notice()
    assert 'starting "PARTIAL:"' in text and "another park is not allowed" in text
