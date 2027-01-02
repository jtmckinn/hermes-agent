"""Unit tests for the verification-loop policy (agent/verify_hooks.py).

The `pre_verify` user-hook aggregation lives in `hermes_cli.plugins`
(`get_pre_verify_continue_message`) and is tested in
`tests/hermes_cli/test_plugins.py`, alongside `get_pre_tool_call_block_message`.
"""

from __future__ import annotations

import logging
import time
from types import SimpleNamespace

import pytest

from agent import verify_hooks
from agent.turn_stop_gates import apply_stop_gates, current_stop
from hermes_cli import plugins


class TestMaxVerifyNudges:

    def test_reads_and_coerces(self):
        assert verify_hooks.max_verify_nudges({"agent": {"max_verify_nudges": 5}}) == 5
        assert verify_hooks.max_verify_nudges({"agent": {"max_verify_nudges": "2"}}) == 2
        assert verify_hooks.max_verify_nudges({"agent": {"max_verify_nudges": -1}}) == 0

    def test_bad_value_falls_back(self):
        assert (
            verify_hooks.max_verify_nudges({"agent": {"max_verify_nudges": "x"}})
            == verify_hooks.DEFAULT_MAX_VERIFY_NUDGES
        )


class TestCodingVerifyGuidance:
    def test_enabled_by_default(self):
        assert (
            verify_hooks.coding_verify_guidance({})
            == verify_hooks.CODING_VERIFY_GUIDANCE
        )
        assert (
            verify_hooks.coding_verify_guidance({"agent": {}})
            == verify_hooks.CODING_VERIFY_GUIDANCE
        )

    def test_opt_out_via_config(self):
        off = {"agent": {"verify_guidance": False}}
        assert verify_hooks.coding_verify_guidance(off) is None


ASK = {"role": "user", "content": "how is the build?", "message_uid": "u1"}
PROMISE = "I'll check when the build finishes."


@pytest.fixture
def stop(monkeypatch):
    """Run the real stop gates and the real hook dispatch over one text answer."""
    manager = plugins.PluginManager()
    manager._discovered = True
    monkeypatch.setattr(plugins, "_plugin_manager", manager)
    monkeypatch.setattr(plugins, "_delivery_manager", lambda: manager)
    monkeypatch.setenv("HERMES_VERIFY_ON_STOP", "0")
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)

    def run(*hooks, edited=(), messages=None, nudges=0, uid="u1"):
        manager._hooks["pre_verify"] = list(hooks)
        agent = SimpleNamespace(
            session_id="s1", platform="cli", model="m", _resolved_is_coding=False, _pre_verify_nudges=nudges,
            _turn_file_mutation_paths=set(edited), _current_turn_message_uid=uid,
            _interim_content_was_streamed=lambda _: False, _emit_interim_assistant_message=lambda _: None,
            _flush_messages_to_session_db=lambda *_: None, _emit_diagnostic_status=lambda *a, **kw: None,
        )
        messages = [{"role": "user", "content": "earlier"}, dict(ASK)] if messages is None else messages
        final = {"role": "assistant", "content": PROMISE, "finish_reason": "stop"}
        verdict = apply_stop_gates(
            agent, final, final_response=PROMISE, messages=messages, conversation_history=[],
            pending_verification_response=None, pending_verification_response_previewed=False,
            effective_task_id="task-1",
        )
        return SimpleNamespace(verdict=verdict, messages=messages, final=final, agent=agent)

    return run


class TestTextOnlyStop:
    """A registered ``pre_verify`` hook judges stops that edited no file."""

    def test_hook_can_send_a_text_only_stop_back(self, stop):
        seen = {}

        def hook(changed_paths, final_response, attempt, **_):
            seen.update(paths=changed_paths, text=final_response, attempt=attempt, stop=current_stop())
            return {"decision": "block", "reason": "arm a return"}

        out = stop(hook)
        assert out.verdict.continue_turn and out.verdict.final_response is None
        assert out.verdict.pending_verification_response == PROMISE
        assert out.messages[-1]["content"] == "arm a return" and out.messages[-1]["_pre_verify_synthetic"]
        assert (seen["paths"], seen["text"], seen["attempt"]) == ([], PROMISE, 0)
        assert [m["content"] for m in seen["stop"].turn_messages] == [ASK["content"]]
        assert seen["stop"].task_id == "task-1"
        assert current_stop() is None

    def test_edited_turns_still_pass_their_paths(self, stop):
        seen = []
        stop(lambda changed_paths, **_: seen.append(changed_paths), edited={"b.py", "a.py"})
        assert seen == [["a.py", "b.py"]]

    @pytest.mark.parametrize("edited", [(), ("a.py",)])
    def test_profile_without_a_hook_is_untouched(self, stop, monkeypatch, edited):
        monkeypatch.setattr(plugins, "get_pre_verify_continue_message", lambda **_: pytest.fail("no hook is registered"))
        out = stop(edited=edited)
        assert not out.verdict.continue_turn and out.verdict.final_response == PROMISE
        assert out.messages == [{"role": "user", "content": "earlier"}, ASK]
        assert out.final == {"role": "assistant", "content": PROMISE, "finish_reason": "stop"}
        assert out.agent._pre_verify_nudges == 0

    def test_raising_hook_lets_the_turn_end_and_warns(self, stop, caplog):
        def broken(**_):
            raise RuntimeError("detector broke")

        with caplog.at_level(logging.WARNING):
            out = stop(broken)
        assert not out.verdict.continue_turn and out.verdict.final_response == PROMISE
        assert any(r.levelno == logging.WARNING and "detector broke" in r.getMessage() for r in caplog.records)

    def test_broken_dispatch_lets_the_turn_end_and_warns(self, stop, monkeypatch, caplog):
        def broken(**_):
            raise RuntimeError("dispatch broke")

        monkeypatch.setattr(plugins, "get_pre_verify_continue_message", broken)
        with caplog.at_level(logging.WARNING):
            out = stop(lambda **_: None)
        assert not out.verdict.continue_turn and "the turn ends normally" in caplog.text
        assert current_stop() is None

    def test_hung_hook_lets_the_turn_end_and_warns(self, stop, monkeypatch, caplog):
        monkeypatch.setattr(plugins, "_resolve_hook_callback_timeout", lambda: 0.05)
        with caplog.at_level(logging.WARNING):
            out = stop(lambda **_: time.sleep(1) or {"action": "continue", "message": "too late"})
        assert not out.verdict.continue_turn and "timed out" in caplog.text

    def test_nudges_stay_bounded(self, stop):
        out = stop(lambda **_: {"action": "continue", "message": "again"}, nudges=verify_hooks.DEFAULT_MAX_VERIFY_NUDGES)
        assert not out.verdict.continue_turn and out.verdict.final_response == PROMISE

    def test_turn_rows_survive_compaction_and_earlier_nudges(self, stop):
        seen = []
        rows = [{"role": "user", "content": "summary"}, {"role": "tool", "content": "armed"},
                {"role": "user", "content": "nudge", "_pre_verify_synthetic": True}]
        stop(lambda **_: seen.append([m["content"] for m in current_stop().turn_messages]), messages=rows, uid="gone")
        assert seen == [["summary", "armed", "nudge"]]
