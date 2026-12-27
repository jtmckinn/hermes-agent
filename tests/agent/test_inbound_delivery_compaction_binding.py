"""An executing inbound Bot Chat delivery stays the active turn across in-place compaction.

A delivery reaches the receiving profile as an ``internal_notification`` user row carrying
``platform_message_id = "bot:<delivery_id>"``. The compressor's tail-anchor and in-flight scans skip
``display_kind`` rows as machine traffic (#92703), so a compaction during the delivery's own turn:

* turn start, oversized prior turn: folded the handoff INTO the delivery row (result began with a
  compaction-reference row that still carried the exact ``bot:<id>``), and the re-anchor/export found no
  current-turn row (``current_turn_user_idx`` omitted);
* turn start, answered prior human ask: re-stated that answered ask after the handoff as
  ``[STILL IN PROGRESS — this is the active request]``;
* mid-turn, oversized delivery turn: summarised the delivery row away and re-stated the older human ask
  as the active request.

The admission then committed unrelated historical work as the delivery's reply. These tests drive the
real compressor through the agent's compaction marking and the turn's export boundary.
"""

from __future__ import annotations

import json

import pytest

# Process bootstrap runs at collection, outside the per-test home I/O guard.
import agent.conversation_loop
from agent.context_compressor import ContextCompressor
from agent.inbound_delivery_binding import executing_inbound_request_marked
from agent.turn_context import export_current_turn_boundary, reanchor_current_turn_user_idx
from gateway.session_results import prepare_result, sanitized_settlement_response
from session_rules.turns import (
    ACTIVE_INBOUND_REQUEST_KEY, SUMMARY_PREFIX, _INFLIGHT_TASK_REPLAY_HEADER, _SUMMARY_END_MARKER,
    carried_request_content, is_compaction_summary_message,
)

DELIVERY_PMID = "bot:" + "d" * 64
DELIVERY = "[Bot message from @operator] Report the guard-source file path for the relay matcher."
HISTORICAL_ASK = "Answer my saved relay question."
INCIDENT_DELIVERY_PMIDS = (
    "bot:de0bd951aba4797df37394752ed3cb5c44b7e12ef5cee8e7d22e423e57d4b21f",
    "bot:85d6633a0fe1f96768c583b17e981ad69607c08e5cf68f22709e9621d27a90b9",
)


class _Agent:
    def __init__(self, platform_message_id=DELIVERY_PMID):
        self._current_turn_id = "session:task:turn"
        self._persist_user_message_platform_id = platform_message_id
        self._persist_user_message_idx = None


def _compressor() -> ContextCompressor:
    cc = ContextCompressor(model="test-model", threshold_percent=0.75, protect_first_n=3, protect_last_n=6,
                           quiet_mode=True, config_context_length=40960, provider="test")
    cc._generate_summary = lambda *a, **k: "## Historical Task Snapshot\nUser asked: the saved relay question."
    return cc


def _delivery_row(pmid=DELIVERY_PMID, text=DELIVERY) -> dict:
    return {"role": "user", "content": text, "display_kind": "internal_notification", "platform_message_id": pmid}


def _tool_round(prefix: str, i: int) -> list[dict]:
    call_id = f"{prefix}{i}"
    return [
        {"role": "assistant", "content": None, "tool_calls": [{"id": call_id, "type": "function", "function": {
            "name": "terminal", "arguments": json.dumps({"command": "z" * 600})}}]},
        {"role": "tool", "tool_call_id": call_id, "content": "tool output " + "w" * 2500},
    ]


def _prior_carrier() -> list[dict]:
    return [
        {"role": "user", "content": SUMMARY_PREFIX + "\nolder summary\n\n" + _SUMMARY_END_MARKER, "_compressed_summary": True},
        {"role": "assistant", "content": "ack " + "a" * 300, "finish_reason": "stop"},
    ]


def _turn_start_transcript(final_chars: int, delivery: dict | None = None) -> list[dict]:
    """A prior human turn ran tools and was answered; the delivery is the newest, unanswered row."""
    msgs = [{"role": "system", "content": "sys"}, *_prior_carrier(), {"role": "user", "content": HISTORICAL_ASK}]
    for i in range(30):
        msgs += _tool_round("h", i)
    msgs.append({"role": "assistant", "content": "Saved relay answer. " + "s" * final_chars, "finish_reason": "stop"})
    msgs.append(delivery or _delivery_row())
    return msgs


def _mid_turn_transcript(rounds: int = 40) -> list[dict]:
    """The delivery's own turn grew past the protected-tail ceiling with tool rounds."""
    msgs = [{"role": "system", "content": "sys"}]
    for i in range(6):
        msgs += [{"role": "user", "content": f"old human ask {i} " + "x" * 400},
                 {"role": "assistant", "content": f"old answer {i} " + "y" * 400, "finish_reason": "stop"}]
    msgs += [{"role": "user", "content": HISTORICAL_ASK},
             {"role": "assistant", "content": "Saved relay answer.", "finish_reason": "stop"},
             _delivery_row()]
    for i in range(rounds):
        msgs += _tool_round("c", i)
    return msgs


def _compact(agent: _Agent, messages: list[dict]) -> list[dict]:
    """The agent's compaction call shape (``_run_summary_dispatch``) around the real compressor."""
    with executing_inbound_request_marked(agent, messages) as unmark:
        return unmark(_compressor().compress(messages, current_tokens=40000, force=True))


def _restates(messages: list[dict], text: str) -> bool:
    needle = _INFLIGHT_TASK_REPLAY_HEADER + "\n" + text
    return any(needle in (m.get("content") if isinstance(m.get("content"), str) else "") for m in messages)


def _assert_bound_to_delivery(agent: _Agent, out: list[dict]) -> int:
    assert not _restates(out, HISTORICAL_ASK), "an answered historical ask was re-stated as the active request"
    idx = reanchor_current_turn_user_idx(out, DELIVERY, agent._persist_user_message_platform_id)
    assert idx >= 0 and out[idx]["platform_message_id"] == DELIVERY_PMID
    assert carried_request_content(out[idx]) == DELIVERY
    env = export_current_turn_boundary(agent, {"messages": out}, DELIVERY)
    assert env["current_turn_user_idx"] == idx and env["turn_id"] == agent._current_turn_id
    assert not any(ACTIVE_INBOUND_REQUEST_KEY in m for m in out), "the in-process stamp leaked into the result"
    return idx


def test_incident_shape_fold_into_delivery_row_is_bound_by_identity():
    """Result shape of both incidents: the result opens on a compaction-reference row that still carries the
    exact ``bot:<id>``; before the repair re-anchor answered -1 and ``current_turn_user_idx`` was omitted.
    Compacted unmarked (a context engine that ignores the stamp produces the same shape), the exact
    delivery identity still binds the row, and only because it carries the delivered request."""
    agent = _Agent()
    out = _compressor().compress(_turn_start_transcript(final_chars=60000), current_tokens=40000, force=True)
    first_user = next(m for m in out if m["role"] == "user")
    assert is_compaction_summary_message(first_user) and first_user["platform_message_id"] == DELIVERY_PMID
    assert _assert_bound_to_delivery(agent, out) == out.index(first_user)


def test_turn_start_oversized_prior_turn_keeps_the_delivery_as_the_active_turn():
    agent = _Agent()
    out = _compact(agent, _turn_start_transcript(final_chars=60000))
    idx = _assert_bound_to_delivery(agent, out)
    # Nothing after the delivery's request: the handoff cannot become the active turn.
    assert not any(m.get("role") == "user" for m in out[idx + 1:])


def test_turn_start_does_not_restate_an_answered_human_ask_over_the_delivery():
    agent = _Agent()
    msgs = _turn_start_transcript(final_chars=6000)
    out = _compact(agent, msgs)
    idx = _assert_bound_to_delivery(agent, out)
    assert out[idx]["content"] == DELIVERY  # kept verbatim in the tail


def test_mid_turn_oversized_delivery_turn_restates_the_delivery_not_the_historical_ask():
    agent = _Agent()
    out = _compact(agent, _mid_turn_transcript())
    assert _restates(out, DELIVERY), "the summarised delivery must be re-stated as the active request"
    _assert_bound_to_delivery(agent, out)


def test_repeated_mid_turn_compaction_keeps_the_delivery_bound():
    """onboarding 2026-12-22 (admission 18c6af80): one delivery turn compacted 20x. The first cycle folded
    the delivery onto the handoff carrier with its ``bot:<id>``; the second re-summarised that carrier and
    dropped both the request and the id, so the 80-call turn's result failed closed as unbound."""
    agent = _Agent()
    out = _compact(agent, _mid_turn_transcript())
    _assert_bound_to_delivery(agent, out)
    for cycle in range(3):
        for i in range(40):
            out += _tool_round(f"r{cycle}_", i)
        out = _compact(agent, out)
        assert _restates(out, DELIVERY), f"cycle {cycle + 2}: the delivery request was summarised away"
        _assert_bound_to_delivery(agent, out)


def test_recompacting_a_carrier_that_holds_the_delivery_keeps_it_bound():
    """onboarding 2026-12-22 18:40:47: preflight compaction folded the delivery onto the handoff carrier
    (row kept ``bot:<id>``); the immediate second pass re-summarised that carrier and the next carrier had
    no ``platform_message_id``, so the turn ran 3h unbound and its reply was discarded."""
    agent = _Agent()
    compact = lambda m: _compact(agent, m)  # noqa: E731
    out = compact(_turn_start_transcript(final_chars=60000))
    _assert_bound_to_delivery(agent, out)
    for cycle in range(2):
        for i in range(40):
            out += _tool_round(f"q{cycle}_", i)
        out = compact(out)
        _assert_bound_to_delivery(agent, out)


def test_unbindable_delivery_compaction_is_named_in_the_log(caplog):
    """onboarding 2026-12-22 18:41: the pass that dropped the request logged nothing; one warning now names it."""
    agent = _Agent()
    agent._persist_user_message_idx = 1
    msgs = [{"role": "system", "content": "sys"},
            {"role": "user", "content": SUMMARY_PREFIX + "\nx\n" + _SUMMARY_END_MARKER, "_compressed_summary": True}]
    with caplog.at_level("WARNING", logger="agent.inbound_delivery_binding"):
        with executing_inbound_request_marked(agent, msgs):
            pass
    [rec] = [r for r in caplog.records if r.name == "agent.inbound_delivery_binding"]
    assert "no in-memory row" in rec.getMessage() and "carriers=1" in rec.getMessage()
    assert "persist_idx=1 idx_row=user/summary=True/pmid=None" in rec.getMessage()
    caplog.clear()
    with caplog.at_level("WARNING", logger="agent.inbound_delivery_binding"):
        with executing_inbound_request_marked(agent, [_delivery_row()]):
            pass
        with executing_inbound_request_marked(_Agent(platform_message_id=None), msgs):
            pass
    assert not [r for r in caplog.records if r.name == "agent.inbound_delivery_binding"]


def test_clean_uncompacted_delivery_turn_exports_the_verbatim_row():
    """Corrective control (generation 301 shape): no compaction, index bound to the exact delivery row."""
    agent = _Agent()
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": HISTORICAL_ASK},
            {"role": "assistant", "content": "answer", "finish_reason": "stop"}, _delivery_row(),
            {"role": "assistant", "content": "/path/to/guard.py", "finish_reason": "stop"}]
    env = export_current_turn_boundary(agent, {"messages": msgs}, DELIVERY)
    assert env["current_turn_user_idx"] == 3 and msgs[3]["platform_message_id"] == DELIVERY_PMID
    assert reanchor_current_turn_user_idx(msgs, DELIVERY, DELIVERY_PMID) == 3


def test_delivery_row_lost_fails_closed_instead_of_binding_another_row():
    agent = _Agent()
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": HISTORICAL_ASK},
            {"role": "assistant", "content": "answer", "finish_reason": "stop"},
            {"role": "user", "content": SUMMARY_PREFIX + "\nsummary\n\n" + _SUMMARY_END_MARKER, "_compressed_summary": True}]
    assert reanchor_current_turn_user_idx(msgs, DELIVERY, DELIVERY_PMID) == -1
    env = export_current_turn_boundary(agent, {"messages": msgs}, DELIVERY)
    assert "current_turn_user_idx" not in env and "turn_id" not in env
    # A row with the delivery id that no longer carries the delivered request is not a binding either.
    msgs.append(_delivery_row(text="some other text"))
    env = export_current_turn_boundary(agent, {"messages": msgs}, DELIVERY)
    assert "current_turn_user_idx" not in env


@pytest.mark.parametrize("platform_message_id", INCIDENT_DELIVERY_PMIDS)
def test_incident_result_without_exported_boundary_fails_admission_closed(platform_message_id):
    """Both safe incident projections retained the exact delivery id on a compaction-reference
    row but omitted ``current_turn_user_idx``. Settlement must not retain the unrelated answer."""
    messages = _compressor().compress(
        _turn_start_transcript(final_chars=60000, delivery=_delivery_row(pmid=platform_message_id)),
        current_tokens=40000,
        force=True,
    )
    first_user = next(message for message in messages if message["role"] == "user")
    assert is_compaction_summary_message(first_user)
    assert first_user["platform_message_id"] == platform_message_id
    captured = {"result": {"final_response": "unrelated saved answer", "messages": messages,
                            "_compressed": True}, "usage": {}}
    outcome, stored = prepare_result(
        {"request_id": platform_message_id, "payload": {"text": DELIVERY}},
        "unrelated saved answer",
        "completed",
        captured,
    )
    assert outcome == "failed"
    assert isinstance(stored, dict)
    assert stored["result"]["final_response"] == ""
    assert stored["result"]["messages"] == []
    assert stored["result"]["failed"] is True and stored["result"]["completed"] is False


def test_bound_clean_delivery_result_settles_normally():
    messages = [{"role": "system", "content": "sys"}, _delivery_row(),
                {"role": "assistant", "content": "guard.py", "finish_reason": "stop"}]
    captured = {"result": {"final_response": "guard.py", "messages": messages,
                            "current_turn_user_idx": 1}, "usage": {}}
    outcome, stored = prepare_result(
        {"request_id": DELIVERY_PMID, "payload": {"text": DELIVERY}},
        "guard.py",
        "completed",
        captured,
    )
    assert outcome == "completed"
    assert isinstance(stored, dict)
    assert stored["result"]["final_response"] == "guard.py"


def test_bound_compacted_delivery_accepts_preprocessed_model_facing_content():
    model_facing = _delivery_row(text="[sender @operator]\n" + DELIVERY)
    captured = {"result": {"final_response": "guard.py", "messages": [{"role": "system", "content": "sys"},
                            model_facing], "current_turn_user_idx": 1, "_compressed": True}, "usage": {}}
    outcome, stored = prepare_result(
        {"request_id": DELIVERY_PMID, "payload": {"text": DELIVERY}}, "guard.py", "completed", captured)
    assert outcome == "completed"
    assert isinstance(stored, dict)
    value = stored["result"]
    assert isinstance(value, dict) and value["final_response"] == "guard.py"


def test_already_failed_unbound_compacted_result_cannot_publish_partial_output():
    captured = {"result": {"final_response": "unrelated partial output", "messages": [], "_compressed": True,
                            "failed": True, "error": "provider stopped"}, "usage": {}}
    outcome, stored = prepare_result(
        {"request_id": DELIVERY_PMID, "payload": {"text": DELIVERY}},
        "unrelated partial output", "failed", captured)
    assert outcome == "failed"
    assert isinstance(stored, dict)
    value = stored["result"]
    assert isinstance(value, dict) and value["final_response"] == "" and value["messages"] == []
    assert sanitized_settlement_response("unrelated partial output", stored) == ""


def test_marking_is_scoped_to_the_executing_delivery_and_never_leaks():
    agent = _Agent()
    older = _delivery_row(pmid="bot:" + "e" * 64, text="an older delivery")
    msgs = [older, {"role": "assistant", "content": "done", "finish_reason": "stop"}, _delivery_row()]
    with executing_inbound_request_marked(agent, msgs):
        assert msgs[2].get(ACTIVE_INBOUND_REQUEST_KEY) is True
        assert ACTIVE_INBOUND_REQUEST_KEY not in older
        assert ContextCompressor._is_actionable_user_turn(msgs[2]) is True
        assert ContextCompressor._is_actionable_user_turn(older) is False
    assert all(ACTIVE_INBOUND_REQUEST_KEY not in m for m in msgs)
    with pytest.raises(RuntimeError):
        with executing_inbound_request_marked(agent, msgs):
            raise RuntimeError("compress failed")
    assert all(ACTIVE_INBOUND_REQUEST_KEY not in m for m in msgs)


@pytest.mark.parametrize("platform_message_id", [None, "12345", "bot:"])
def test_non_delivery_turns_keep_the_existing_contract(platform_message_id):
    """Legitimate neighbors: human turns and other internal notifications (Kanban/background wakes) are not
    marked, so #92703's rule that machine traffic never anchors compaction is unchanged."""
    agent = _Agent(platform_message_id)
    wake = {"role": "user", "content": "[kanban] board updated", "display_kind": "internal_notification",
            "platform_message_id": platform_message_id}
    msgs = [{"role": "user", "content": "deploy the fix"}, {"role": "assistant", "content": "on it"}, wake]
    with executing_inbound_request_marked(agent, msgs):
        assert ACTIVE_INBOUND_REQUEST_KEY not in wake
        assert ContextCompressor._is_actionable_user_turn(wake) is False
    # Through the production seam: upstream's third parameter is the staged message UID, so an
    # unstaged turn's ordinary platform id must reach the text rule, never the UID lookup.
    from agent.compaction.turn.context_compaction import _reanchor

    assert _reanchor(agent, msgs, "deploy the fix") == 0
    assert agent._persist_user_message_idx == 0
