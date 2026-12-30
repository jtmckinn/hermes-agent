"""Regression: an executing inbound Bot Chat delivery is exported by its exact ``bot:<id>`` row
identity BEFORE the staged message UID, so a rebuilt row that lost the uid but kept the delivery id
still proves the boundary the unbound-delivery fence requires.

Incident 1up pc-daily 2026-12-30 (admission fdd0278b2b2a4a52ad520ba332a283c6, platform id
``bot:3306a88c…``): the delivery's turn ran heavy tool work, a mid-turn compaction rebuilt the
working set, and the export abandoned the surviving delivery row because the staged UID no longer
resolved (``export_current_turn_boundary`` returned from the UID branch before the ``bot:`` identity
branch could see the row). ``_compressed`` was armed, so
``gateway.session_results.fail_unbound_inbound_delivery_result`` discarded a genuine terminal answer.

Every case here drives the real exporter and, where the claim is about settlement, the real fence.
"""

from __future__ import annotations

import pytest

from agent.turn_context import export_current_turn_boundary
from gateway.session_results import prepare_result
from session_rules.turns import SUMMARY_PREFIX, _SUMMARY_END_MARKER

DELIVERY_PMID = "bot:" + "3" * 64
DELIVERY = "[Bot message from @operator] Report the guard-source file path for the relay matcher."
HISTORICAL_ASK = "Answer my saved relay question."
STAGED_UID = "uid-delivery-staged"


class _StagedAgent:
    """The staged shape every turn mints (``turn_context`` staging mints ``message_uid``)."""

    def __init__(self, platform_message_id=DELIVERY_PMID, uid=STAGED_UID):
        self._current_turn_id = "session:task:turn"
        self._persist_user_message_platform_id = platform_message_id
        self._persist_user_message_idx = None
        self._current_turn_message_uid = uid
        self._current_turn_uids = {uid} if uid else set()


def _delivery_row(pmid=DELIVERY_PMID, text=DELIVERY, uid=None) -> dict:
    row = {"role": "user", "content": text, "display_kind": "internal_notification",
           "platform_message_id": pmid}
    if uid:
        row["message_uid"] = uid
    return row


def _rebuilt_projection(row: dict, tail: str = "guard.py") -> list[dict]:
    """Post-compaction working set: the delivery row survives, the staged uid does not."""
    return [{"role": "system", "content": "sys"},
            {"role": "user", "content": HISTORICAL_ASK},
            {"role": "assistant", "content": "prior answer", "finish_reason": "stop"},
            row,
            {"role": "assistant", "content": tail, "finish_reason": "stop"}]


def _settle(env, reply="guard.py"):
    captured = {"result": {"final_response": reply, "messages": env["messages"],
                           "_compressed": True, **({"current_turn_user_idx": env["current_turn_user_idx"]}
                                                    if "current_turn_user_idx" in env else {})},
                "usage": {}}
    return prepare_result({"request_id": DELIVERY_PMID, "payload": {"text": DELIVERY}},
                          reply, "completed", captured)


# ── the defect: UID-first unconditional return hides an exact surviving delivery row ──────────────

def test_surviving_delivery_row_without_staged_uid_is_exported_by_identity():
    """Case B of the incident: the row carries ``bot:<id>`` + the delivered request, the staged uid is
    gone. The exporter must prove this row; before the repair it exported no boundary at all."""
    env = _rebuilt_projection(_delivery_row())
    out = export_current_turn_boundary(_StagedAgent(), {"messages": env}, DELIVERY)
    assert out.get("current_turn_user_idx") == 3
    assert out.get("turn_id") == "session:task:turn"


def test_surviving_delivery_row_without_staged_uid_settles_instead_of_being_discarded():
    """Same projection through the real fence: the genuine terminal answer is retained, not failed."""
    env = _rebuilt_projection(_delivery_row())
    out = export_current_turn_boundary(_StagedAgent(), {"messages": env}, DELIVERY)
    outcome, stored = _settle(out)
    assert outcome == "completed"
    assert stored["result"]["final_response"] == "guard.py"
    assert stored["result"].get("error") is None


def test_rebuilt_summary_carrier_holding_the_delivery_id_is_exported():
    """The incident shape: compaction folded the handoff onto a summary carrier that still carries
    the exact ``bot:<id>`` and the delivered request, with no uid anywhere on it."""
    row = {"role": "user",
           "content": SUMMARY_PREFIX + "\nUser asked: the saved relay question.\n" + _SUMMARY_END_MARKER
                      + "\n" + DELIVERY,
           "display_kind": "internal_notification", "platform_message_id": DELIVERY_PMID,
           "_compressed_summary": True}
    env = [{"role": "system", "content": "sys"}, row,
           {"role": "assistant", "content": "guard.py", "finish_reason": "stop"}]
    out = export_current_turn_boundary(_StagedAgent(), {"messages": env}, DELIVERY)
    assert out.get("current_turn_user_idx") == 1
    outcome, stored = _settle(out, reply="guard.py")
    assert outcome == "completed"


# ── negatives: exact identity selects, and nothing else may be bound ──────────────────────────────

def test_identity_selects_the_delivery_row_not_a_text_duplicate_of_it():
    """A later row repeating the delivered text without the delivery id is never the boundary."""
    env = [{"role": "system", "content": "sys"},
           _delivery_row(),
           {"role": "assistant", "content": "first answer", "finish_reason": "stop"},
           {"role": "user", "content": DELIVERY},
           {"role": "assistant", "content": "second answer", "finish_reason": "stop"}]
    out = export_current_turn_boundary(_StagedAgent(), {"messages": env}, DELIVERY)
    idx = out["current_turn_user_idx"]
    assert idx == 1 and env[idx]["platform_message_id"] == DELIVERY_PMID


@pytest.mark.parametrize("tail_row, why", [
    ({"role": "user", "content": "some other text", "display_kind": "internal_notification",
      "platform_message_id": DELIVERY_PMID},
     "row carries the delivery id but no longer carries the delivered request"),
    ({"role": "user", "content": "## Historical Task Snapshot\nsummarised away\n",
      "_compressed_summary": True},
     "delivery row is gone; only a compaction carrier remains"),
])
def test_gone_or_rewritten_delivery_row_exports_no_boundary_even_when_the_uid_resolves(tail_row, why):
    """Fail-closed: a resolvable staged UID on a row that is not the exact delivery row must never
    become the boundary (no text anchor, no UID anchor on another row)."""
    env = [{"role": "system", "content": "sys"},
           {"role": "user", "content": HISTORICAL_ASK, "message_uid": STAGED_UID},
           {"role": "assistant", "content": "prior answer", "finish_reason": "stop"},
           tail_row]
    out = export_current_turn_boundary(_StagedAgent(), {"messages": env}, DELIVERY)
    assert "current_turn_user_idx" not in out, why
    assert "turn_id" not in out, why
    outcome, stored = _settle(out)
    assert outcome == "failed"
    assert stored["result"]["final_response"] == "" and stored["result"]["messages"] == []


# ── neighbours that must not change ───────────────────────────────────────────────────────────────

def test_staged_delivery_row_holding_the_uid_still_exports_uid_metadata_and_index():
    env = _rebuilt_projection(_delivery_row(uid=STAGED_UID))
    out = export_current_turn_boundary(_StagedAgent(), {"messages": env}, DELIVERY)
    assert out["current_turn_user_idx"] == 3
    assert out["current_turn_message_uid"] == STAGED_UID
    assert out["current_turn_message_uids"] == [STAGED_UID]


def test_ordinary_staged_turn_keeps_uid_first_semantics_and_metadata():
    """Non-delivery turns are untouched: unresolvable uid -> no boundary, uid metadata still rides,
    and a resolvable uid still binds by uid alone."""
    msgs = [{"role": "user", "content": "human ask", "message_uid": "other-uid"},
            {"role": "assistant", "content": "ok"}]
    out = export_current_turn_boundary(_StagedAgent(platform_message_id=None, uid="gone-uid"),
                                       {"messages": msgs}, "human ask")
    assert "current_turn_user_idx" not in out and "turn_id" not in out
    assert out["current_turn_message_uid"] == "gone-uid"
    assert out["current_turn_message_uids"] == ["gone-uid"]
    msgs[0]["message_uid"] = "gone-uid"
    out = export_current_turn_boundary(_StagedAgent(platform_message_id=None, uid="gone-uid"),
                                       {"messages": msgs}, "human ask")
    assert out["current_turn_user_idx"] == 0 and out["turn_id"] == "session:task:turn"
