"""Claim and settle stamps on Bot Chat delivery receipts (t_2c3f46a3 leg b).

workorders' instrument gap: a receipt read ``ok: true`` while the consumer state
was still ``queued``, so FIFO-late and lost were indistinguishable on the
receipt. ``created_at`` dates the enqueue; ``claimed_at`` and ``settled_at``
date the two transitions, stamped once at first observation and never moved.

The live-path proof (real cron → Bot Chat delivery reading both stamps off the
receipt file) runs post-deploy on card t_2c3f46a3; this file pins the stamp
contract itself, including the refused-before-intake shape (settle-dated, no
claim) that separates "never taken" from "lost after intake".
"""
from bots import live_delivery as mailbox
from gateway.session_bot import _stamp_transitions
from gateway.session_bot_mailbox import _refuse_pin


def test_queued_projects_no_transition_stamps():
    result = _stamp_transitions({"status": "queued"}, {})
    assert "claimed_at" not in result and "settled_at" not in result


def test_claim_stamps_claimed_at_once_and_never_moves_it():
    first = _stamp_transitions({"status": "claimed"}, {})
    claimed = first["claimed_at"]
    assert isinstance(claimed, float)
    assert "settled_at" not in first
    # A later projection of the same receipt keeps the original claim time: the
    # stamp is absent from the new projection (the file merge keeps the stored one).
    later = _stamp_transitions({"status": "claimed"}, dict(first, status="claimed"))
    assert "claimed_at" not in later or later["claimed_at"] == claimed


def test_terminal_carries_both_stamps_in_order_and_ambiguous_only_the_claim():
    settled = _stamp_transitions({"status": "settled", "reply": "ok"}, {})
    assert settled["claimed_at"] <= settled["settled_at"]
    ambiguous = _stamp_transitions({"status": "ambiguous"}, {})
    assert "claimed_at" in ambiguous and "settled_at" not in ambiguous


def test_refused_pin_shape(tmp_path):
    key = "d" * 32
    with mailbox._locked(tmp_path) as root:
        mailbox._write(root / f"{key}.json", dict(
            delivery_id=key, status="ambiguous", message="x", created_at=1, sequence=1,
            profile_home=str(tmp_path), session_id="local-bot"))
    _refuse_pin(tmp_path, key)
    with mailbox._locked(tmp_path) as root:
        record = mailbox._read(root / f"{key}.json")
    assert record["status"] == "failed" and record["refused"] is True
    assert record.get("settled_at") is not None
    assert record.get("claimed_at") is None, "a refusal never reached a worker"
