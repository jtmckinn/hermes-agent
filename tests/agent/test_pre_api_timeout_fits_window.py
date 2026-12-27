"""A pre-API compression timeout must not kill a turn whose request still fits.

Host incident (2026-12-18, ``hermes-worker`` bot-chat lane, 25× across 6 profiles in
3 days): a cron delivery into a 92-message session hit the compression host timeout
after the summariser route stalled on a 429. The gateway log shows the exact site —
``Pre-API compression: ~96,370 request tokens >= 65,536 threshold (context=262,144,
attempt=1/3)`` — i.e. a request at ~37 % of its model window. The pre-API pass then
ended the turn with "Context compression timed out without reducing this
conversation … Start a fresh session", the delivery admission settled
``terminal/failed``, and the lane could never run.

A stalled summariser is evidence about the summariser, not about whether the request
can be served. The turn-start boundary already encodes that
(``_fail_closed_after_preflight_timeout``: only a request above the window, or of
unknown fit, is stopped; #113646 / #114594), and the suite states the same contract
in a comment — "a request that fits its window is sent uncompressed" — but the
pre-API gate had no such escape and no test pinned it.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from run_agent import AIAgent

from agent.compaction.turn.compaction_guard import TurnCompactionGuard
from agent.compaction.turn.preflight import PreflightGateVerdict, run_preflight_compression

# A payload big enough to be unmistakably "the un-summarised body" if it reaches the
# provider, and small enough to stay inside the fixture's 262k-token window.
_LARGE_MARK = "WALRUS-PART-9C41"
_LARGE_PART = _LARGE_MARK + " " + ("filler text for a large history part " * 900)


@pytest.fixture(autouse=True)
def _no_compression_sleep(monkeypatch):
    import time as _time

    monkeypatch.setattr(_time, "sleep", lambda *_a, **_k: None)
    monkeypatch.setattr("agent.retry_utils.jittered_backoff", lambda *a, **k: 0.0)


def _make_agent():
    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(
            api_key="test-key-1234567890",
            base_url="https://openrouter.ai/api/v1",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )
    agent.client = MagicMock()
    agent._cached_system_prompt = "You are helpful."
    agent._use_prompt_caching = False
    agent.tool_delay = 0
    agent.save_trajectories = False
    agent.compression_enabled = True
    c = agent.context_compressor
    c.protect_first_n = 0
    c.protect_last_n = 0
    c._threshold_tokens = 1
    c.should_compress = MagicMock(return_value=True)
    c.should_compress_info = MagicMock(return_value=(True, None))
    c.should_defer_preflight_to_real_usage = MagicMock(return_value=False)
    c.get_active_compression_failure_cooldown = MagicMock(return_value=None)
    return agent


def _mock_response(content="Hello", tool_calls=None, finish_reason="stop"):
    msg = SimpleNamespace(
        content=content, tool_calls=tool_calls, reasoning_content=None, reasoning=None
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(message=msg, finish_reason=finish_reason)],
        model="test/model",
        usage=None,
    )


def _stub_timed_out_compression(agent, calls):
    def _timed_out(messages, _system_message, **_kwargs):
        calls.append(1)
        from agent.conversation_compression import (
            mark_context_compression_timed_out,
            reset_context_compression_timeout_outcome,
        )

        reset_context_compression_timeout_outcome(agent)
        mark_context_compression_timed_out(agent)
        return messages, agent._cached_system_prompt

    agent._compress_context = _timed_out


def _verdict(agent):
    return PreflightGateVerdict(
        action="",
        pending_moa_prepared_request=None,
        messages=[
            {"role": "user", "content": "old request"},
            {"role": "assistant", "content": "old response"},
        ],
        active_system_prompt=agent._cached_system_prompt,
        conversation_history=[],
        api_call_count=1,
        compression_attempts=0,
        final_response=None,
        failed=False,
        _turn_exit_reason=None,
        _compression_timeout_exhausted=False,
        _preflight_compression_blocked=False,
        _provider_overflow_recovery_pending=False,
        _last_preflight_pressure=None,
    )


def _run_gate(agent, v, *, pressure=96_370, provider_overflow_preflight=False):
    with patch("agent.compaction.turn.preflight.ensure_compression_feasibility_checked"):
        return run_preflight_compression(
            agent,
            v,
            compressor=agent.context_compressor,
            request_pressure_tokens=pressure,
            provider_overflow_preflight=provider_overflow_preflight,
            defer_preflight=lambda _tokens: False,
            moa_prepared_request=None,
            system_message="sys",
            user_message="usr",
            max_compression_attempts=3,
            effective_task_id="t",
            turn_compaction_guard=TurnCompactionGuard(),
        )


def _primed_verdict(agent):
    """Verdict plus the harness state the loop would have set before the gate."""
    v = _verdict(agent)
    agent._api_call_count = v.api_call_count
    agent.iteration_budget.consume()  # the provisional iteration the gate may refund
    return v


def test_gate_timeout_with_request_inside_window_falls_through():
    """Incident shape: 96,370 request tokens against a 262,144-token window."""
    agent = _make_agent()
    agent.context_compressor._resolved_context_length = 262_144
    calls: list[int] = []
    _stub_timed_out_compression(agent, calls)

    v = _primed_verdict(agent)
    _api_calls, _used = v.api_call_count, agent.iteration_budget.used
    _pre_api_input = v.messages

    v = _run_gate(agent, v)

    assert calls, "the gate should have attempted compression"
    # Summariser stalled, request fits → send it unchanged instead of ending the turn.
    assert v.action == "fallthrough", (
        f"stalled summariser must not cost a turn that fits its window: "
        f"action={v.action!r} exit={v._turn_exit_reason!r}"
    )
    assert v.failed is False
    assert v._turn_exit_reason != "context_compression_timeout"
    assert v.final_response is None
    # The request must reach the provider byte-identical: the timeout return preserves
    # list identity, so nothing was rebuilt or dropped on the way out.
    assert v.messages is _pre_api_input
    # And the provisional iteration is NOT refunded — the provider call follows in this
    # same iteration. Refunding would under-report _api_call_count, reuse the previous
    # api_request_id, and hand the loop one free iteration per stall.
    assert v.api_call_count == _api_calls
    assert agent._api_call_count == _api_calls
    assert agent.iteration_budget.used == _used
    assert agent.iteration_budget.remaining == agent.iteration_budget.max_total - _used


def test_gate_timeout_with_request_above_window_still_fails_closed():
    """Negative control (#98722): over-window requests keep the typed terminal."""
    agent = _make_agent()
    agent.context_compressor._resolved_context_length = 1
    calls: list[int] = []
    _stub_timed_out_compression(agent, calls)

    v = _primed_verdict(agent)
    _api_calls, _used = v.api_call_count, agent.iteration_budget.used

    v = _run_gate(agent, v)

    assert calls
    assert v.action == "break"
    assert v.failed is True
    assert v._compression_timeout_exhausted is True
    assert v._turn_exit_reason == "context_compression_timeout"
    # This pass never reaches the provider, so the provisional call/budget IS refunded.
    assert v.api_call_count == _api_calls - 1
    assert agent._api_call_count == _api_calls - 1
    assert agent.iteration_budget.used == _used - 1


def test_gate_timeout_forced_by_provider_overflow_fails_closed_even_if_estimate_fits():
    """A provider 413 proved the request does not fit; the token estimate
    undercounts by design (omits system/tools) and cannot authorise a resend."""
    agent = _make_agent()
    agent.context_compressor._resolved_context_length = 262_144
    calls: list[int] = []
    _stub_timed_out_compression(agent, calls)

    v = _primed_verdict(agent)
    _api_calls, _used = v.api_call_count, agent.iteration_budget.used

    v = _run_gate(agent, v, provider_overflow_preflight=True)

    assert calls
    assert v.action == "break"
    assert v.failed is True
    assert v._turn_exit_reason == "context_compression_timeout"
    assert v.api_call_count == _api_calls - 1
    assert agent.iteration_budget.used == _used - 1


def test_gate_timeout_with_unknown_window_still_fails_closed():
    """Negative control: an unresolvable window is not treated as 'fits'."""
    agent = _make_agent()
    agent.context_compressor._resolved_context_length = 0
    calls: list[int] = []
    _stub_timed_out_compression(agent, calls)

    v = _run_gate(agent, _verdict(agent))

    assert calls
    assert v.action == "break"
    assert v.failed is True


def test_turn_loop_sends_request_that_fits_after_gate_timeout():
    """Consumer-level proof through ``run_conversation``: the provider is reached
    with the un-reduced transcript — the large part is still in the sent request."""
    agent = _make_agent()
    agent.context_compressor._resolved_context_length = 262_144
    tool_call = SimpleNamespace(
        id="call_1",
        type="function",
        function=SimpleNamespace(name="does_not_exist", arguments="{}"),
    )
    agent.client.chat.completions.create.side_effect = [
        _mock_response("working", tool_calls=[tool_call], finish_reason="tool_calls"),
        _mock_response("served"),
    ]
    # Turn-start compaction stands down; the pre-API gate is the one that compresses. Every later
    # iteration still wants to: only the cooldown a real host timeout records may stand it down.
    compressor = agent.context_compressor
    compressor.should_compress = MagicMock(side_effect=lambda *_a, **_k: compressor.should_compress.call_count > 1)
    del compressor.get_active_compression_failure_cooldown  # the real one, not the fixture's None
    calls: list[int] = []
    _stub_timed_out_compression(agent, calls)
    timed_out = agent._compress_context

    def _timed_out_and_recorded(*args, **kwargs):
        compressor.record_timeout_failure("host compress_context timeout (no summary progress)", failure_kind="stalled")
        return timed_out(*args, **kwargs)

    agent._compress_context = _timed_out_and_recorded

    with (
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
    ):
        result = agent.run_conversation(
            "continue",
            conversation_history=[
                {"role": "user", "content": _LARGE_PART},
                {"role": "assistant", "content": "old response"},
            ],
        )

    assert len(calls) == 1, "one stalled attempt per turn: later iterations must not re-enter it (2026-12-18)"
    assert agent.client.chat.completions.create.call_count == 2, (
        "a stalled summariser must not cost the turn: "
        f"exit={result.get('turn_exit_reason')!r} resp={result.get('final_response')!r}"
    )
    assert result.get("failed") is not True
    assert result.get("turn_exit_reason") != "context_compression_timeout"
    # The incident was a *refusal to serve* a request that fits. Prove the second call
    # actually carried the un-reduced body, not just that a call happened.
    _sent = str(agent.client.chat.completions.create.call_args_list[-1].kwargs)
    assert _LARGE_MARK in _sent, (
        "the request that fits its window must be sent unchanged after the "
        "compression timeout, not dropped or summarised away"
    )
