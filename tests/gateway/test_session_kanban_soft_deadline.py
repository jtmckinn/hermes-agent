"""The soft-deadline notice a capped Kanban worker gets (t_faeb89d2): once, in time, naming the exit
its own card allows, on the run's clock rather than the turn's."""
import json
import time
from types import SimpleNamespace

import pytest

from agent.conversation_loop import RUN_BUDGET_WRAPUP_NOTICE, _maybe_inject_run_budget_wrapup
from agent.kanban_deadline import deadline_from_context
from gateway import session_kanban
from tests.gateway.test_session_kanban_turn_recovery import FAILED, _Agent, _claimed_frame

CAP = 1000


def _context(*, age, phase="ready", parks=0, **extra):
    return {"max_runtime_seconds": CAP, "goal_mode": False,
            "deadline": {"started_at": time.time() - age, "phase": phase, "parks": parks}, **extra}


def _agent(context, **attrs):
    agent = SimpleNamespace(run_budget_seconds=None, _run_budget_started_at=None, **attrs)
    agent._kanban_deadline = deadline_from_context(context, agent.run_budget_seconds)
    return agent


def _tail(text="result"):
    return [{"role": "user", "content": "go"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "t"}]},
            {"role": "tool", "tool_call_id": "t", "content": text}]


def _notice(**context):
    messages = _tail()
    assert _maybe_inject_run_budget_wrapup(_agent(_context(age=850, **context)), messages)
    return messages[-1]["content"]


def test_the_notice_arrives_once_and_only_past_eighty_percent():
    early, messages = _agent(_context(age=700)), _tail()
    assert not _maybe_inject_run_budget_wrapup(early, messages) and messages == _tail()
    agent = _agent(_context(age=850))
    assert _maybe_inject_run_budget_wrapup(agent, messages)
    text = messages[-1]["content"]
    assert text.startswith("result") and "of the 1000s runtime cap" in text and "PARTIAL" in text
    assert "Never call kanban_complete on partial work" in text and RUN_BUDGET_WRAPUP_NOTICE not in text
    assert not _maybe_inject_run_budget_wrapup(agent, messages)


def test_each_card_is_told_the_exit_it_can_use():
    plain = _notice()
    assert 'kanban_schedule(reason="PARTIAL' in plain and "kanban_request_changes" not in plain
    review = _notice(phase="review")
    assert "kanban_request_changes" in review and "resumes by itself as a review" in review
    goal = _notice(goal_mode=True)
    assert 'kanban_schedule(reason="PARTIAL' in goal and 'kanban_block(kind="needs_input")' in goal
    for spent in (_notice(parks=2), _notice(parks=2, goal_mode=True)):
        assert "2 runs in a row already parked" in spent and "kanban_schedule(" not in spent


def test_the_until_the_notice_suggests_is_one_the_board_accepts():
    from hermes_cli.kanban_db_schedule import parse_until_iso
    until = _notice().split('until="')[1].split('"')[0]
    assert 0 < parse_until_iso(until) - time.time() <= 301


def test_a_smaller_profile_budget_moves_the_warning_earlier_never_later():
    assert deadline_from_context(_context(age=0), 500).budget_seconds == 500
    assert deadline_from_context(_context(age=0), 5000).budget_seconds == CAP


@pytest.mark.parametrize("context", [
    {"max_runtime_seconds": None, "deadline": {"started_at": 1.0}},
    {"max_runtime_seconds": 60},  # admitted before launches carried the start time
])
def test_no_deadline_for_an_uncapped_card_or_an_older_launch(context):
    agent = _agent(context)
    assert agent._kanban_deadline is None and not _maybe_inject_run_budget_wrapup(agent, _tail())


def _worked(tmp_path, monkeypatch, *, age, results, **kwargs):
    _path, context, frame = _claimed_frame(tmp_path, monkeypatch, **kwargs)
    context |= {"max_runtime_seconds": CAP, "deadline": {"started_at": time.time() - age, "phase": "ready", "parks": 0}}
    frame["policy"]["kanban_json"] = json.dumps(context)
    agent = _Agent(results)
    session_kanban.run_worker_turns(agent, frame, [])
    return agent


def test_a_later_turn_past_the_deadline_carries_the_notice_itself(tmp_path, monkeypatch):
    """The clock is the run's: a retry turn does not start a new one, and may end without a tool call."""
    agent = _worked(tmp_path, monkeypatch, age=850, results=[dict(FAILED), {"completed": True, "final_response": "x"}])
    prompts = [message for message, _history in agent.calls]
    assert ["soft deadline of this Kanban run" in p for p in prompts] == [True, False]  # once per run


def test_a_run_inside_its_cap_gets_a_clean_prompt(tmp_path, monkeypatch):
    agent = _worked(tmp_path, monkeypatch, age=5, results=[{"completed": True, "final_response": "x"}])
    assert "soft deadline" not in agent.calls[0][0]
    assert agent._kanban_deadline.cap_seconds == CAP


def test_waiting_for_background_jobs_ends_at_the_soft_deadline(monkeypatch):
    from agent import turn_finite_completions as finite
    from terminal_backends.process_registry import ProcessRegistry
    monkeypatch.setattr(ProcessRegistry, "_oneshot_completion_wait_seconds", staticmethod(lambda: 3600))
    waits = finite._wait_seconds(_agent(_context(age=700), _finite_completion_deadline=None))
    assert 90 < waits <= 100
