"""A Bot Chat delivery refused for the TARGET's state parks and is re-offered; it is never lost.

Why this exists (measured 2026-12-11): the pve Bot Chat's inbound FIFO sat at the 32-row admission
cap for ~3 h while one long turn ran. Every cron alert aimed at it was refused with
``queue_full`` — a refusal the authority makes precisely so the SAME delivery id admits later — and
cron booked that as a terminal failure, so two real Facebook auth-drift alerts and the drop-watch's
own pages were dropped with no retry. Parking is the durable disposition; the park is bounded, so a
target that never clears produces visible ``expired`` evidence instead of an infinite silent queue.
"""
import json
from unittest.mock import Mock

import pytest

from cron import scheduler_delivery as delivery
from bots import live_delivery as mailbox
from persistence.core.errors import AuthorityRefusal


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A profile home with a live owner, cron inline (no external worker)."""
    from cron import jobs
    from gateway import config

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("_HERMES_CRON_EXTERNAL_WORKER", raising=False)
    monkeypatch.setattr(delivery._sched, "load_config", dict)
    monkeypatch.setattr(config, "load_gateway_config", lambda: None)
    monkeypatch.setattr(jobs, "update_job", lambda key, values: None)
    (tmp_path / "state.db").write_text("")
    monkeypatch.setattr(mailbox, "find_canonical_live_owner", lambda home: {"session_id": "bot"})
    return tmp_path


def _pending(home):
    root = home / "cron" / "bot_chat_pending"
    return sorted(root.glob("*.json")) if root.is_dir() else []


def _job(seq="run-1"):
    return dict(id="digest", name="Digest", execution_id=seq, deliver="bot-chat")


def _refused(reason, *, admitted=None):
    def boom(home, owner, message, *, delivery_id, notification_category="result", presentation=None):
        exc = AuthorityRefusal(reason)
        if admitted is not None:
            setattr(exc, "admitted", admitted)  # as gateway.session_bot._held_by_another_writer does
        raise exc
    return boom


def test_owner_state_refusal_fallback_matches_the_authoritys_set():
    """cron's offline fallback must not disagree with the authority about what is retryable."""
    from gateway.session_bot import OWNER_STATE_REFUSALS
    assert delivery._OWNER_STATE_REFUSALS_FALLBACK == OWNER_STATE_REFUSALS
    assert delivery._owner_state_refusals() == OWNER_STATE_REFUSALS


def test_queue_full_parks_and_is_admitted_once_when_the_fifo_clears(home, monkeypatch):
    from cron.bot_chat_legacy import drain_legacy_pending

    monkeypatch.setattr(mailbox, "deliver_to_live_owner", _refused("queue_full"))
    job = _job()
    # The refusal is NOT booked as a failed delivery: the run's status stays pending-in-flight.
    assert delivery._deliver_result(job, "Playwright Facebook auth RECOVERED") is None

    records = _pending(home)
    assert len(records) == 1
    record = json.loads(records[0].read_text())
    key = job["_bot_chat_delivery_receipts"]["bot-chat:(own)"]["delivery_id"]
    assert record["status"] == "queued" and record["id"] == key
    assert "Playwright Facebook auth RECOVERED" in record["content"]
    # REBASED: parks now retain the occurrence stamp so a replay renders the
    # same envelope, rather than losing its execution identity at hand-off.
    assert record["job"] == {"id": "digest", "name": "Digest", "execution_id": "run-1"}

    admitted = []

    def deliver(home_, owner, message, *, delivery_id, notification_category="result", presentation=None):
        admitted.append((delivery_id, message, notification_category))
        # Occurrence-aware parks require a committed admission, not just a status word.
        return {"status": "queued", "message": message, "delivery_id": delivery_id,
                "admission_id": "admitted-" + delivery_id}

    monkeypatch.setattr(mailbox, "deliver_to_live_owner", deliver)
    drain_legacy_pending()
    drain_legacy_pending()  # idempotent door: an admitted id is never admitted twice
    assert [a[0] for a in admitted] == [key]
    assert "Playwright Facebook auth RECOVERED" in admitted[0][1]
    assert json.loads(records[0].read_text())["status"] == "transferred"


@pytest.mark.parametrize("reason", ["runtime_draining", "stale_epoch", "storage_unavailable"])
def test_transient_refusal_reasons_all_park(home, monkeypatch, reason):
    """Every refusal the authority promises to re-admit parks instead of losing the alert."""
    monkeypatch.setattr(mailbox, "deliver_to_live_owner", _refused(reason))
    job = _job(reason)
    assert delivery._deliver_result(job, "payload") is None
    assert len(_pending(home)) == 1


def test_final_refusal_stays_an_explicit_failure(home, monkeypatch):
    """A refusal the authority will not re-admit is terminal: unverified, and nothing is parked."""
    monkeypatch.setattr(mailbox, "deliver_to_live_owner", _refused("permission_denied"))
    job = _job()
    outcome = delivery._deliver_result(job, "payload")
    assert outcome and "unverified" in outcome
    assert _pending(home) == []


def test_a_refusal_crossing_the_rpc_boundary_still_parks(home, monkeypatch):
    """The LIVE surface: a cron producer is a CLIENT, so it sees ``GatewayRPCError``, not the
    authority's in-process ``AuthorityRefusal``. ``str(exc)`` is the bounded code and there is no
    ``.reason`` attribute — measured against a real Bot Chat pinned at 32/32 on 2026-12-11, where a
    park keyed on ``.reason`` alone still booked ``delivery_failed`` with nothing parked.
    """
    from hermes_cli.gateway_client import GatewayRPCError

    def boom(home_, owner, message, *, delivery_id, notification_category="result", presentation=None):
        raise GatewayRPCError("queue_full", code=-32000)

    monkeypatch.setattr(mailbox, "deliver_to_live_owner", boom)
    job = _job()
    assert delivery._deliver_result(job, "Playwright Facebook auth RECOVERED") is None
    records = _pending(home)
    assert len(records) == 1
    assert "Playwright Facebook auth RECOVERED" in json.loads(records[0].read_text())["content"]


def test_a_final_refusal_from_the_client_side_stays_terminal(home, monkeypatch):
    from hermes_cli.gateway_client import GatewayRPCError

    monkeypatch.setattr(mailbox, "deliver_to_live_owner",
                        lambda *a, **k: (_ for _ in ()).throw(GatewayRPCError("permission_denied")))
    outcome = delivery._deliver_result(_job(), "payload")
    assert outcome and "unverified" in outcome
    assert _pending(home) == []


def test_wire_reason_code_reads_the_closed_vocabulary_only():
    """Whichever side the refusal came from, only a known code may turn a send into a park."""
    from hermes_cli.gateway_client import GatewayRPCError
    from persistence.core.errors import AuthorityRefusal

    assert delivery._wire_reason_code(AuthorityRefusal("runtime_draining")) == "runtime_draining"
    assert delivery._wire_reason_code(GatewayRPCError("queue_full")) == "queue_full"
    assert delivery._wire_reason_code(
        GatewayRPCError("server error", data={"reason": "session_busy"})) == "session_busy"
    assert delivery._wire_reason_code(ValueError("Bot Chat delivery exploded")) == ""
    assert delivery._wire_reason_code(ValueError("queue_full")) == "queue_full"


def test_refusal_marked_not_admitted_is_not_parked(home, monkeypatch):
    """``admitted=False`` means the outcome is UNKNOWN (another writer holds the chat).

    Parking it could double-send: only ``settle`` can tell a no-send from a hidden admission, so the
    delivery keeps its explicit unverified string.
    """
    monkeypatch.setattr(mailbox, "deliver_to_live_owner",
                        _refused("runtime_coordination_required", admitted=False))
    job = _job()
    outcome = delivery._deliver_result(job, "payload")
    assert outcome and "unverified" in outcome
    assert _pending(home) == []


def test_a_failing_hand_off_records_attempts_and_the_last_error(home, monkeypatch):
    from cron.bot_chat_legacy import drain_legacy_pending

    monkeypatch.setattr(mailbox, "deliver_to_live_owner", _refused("queue_full"))
    assert delivery._deliver_result(_job(), "payload") is None
    record_path = _pending(home)[0]

    monkeypatch.setattr(mailbox, "deliver_to_live_owner", _refused("queue_full"))
    drain_legacy_pending()
    record = json.loads(record_path.read_text())
    assert record["status"] == "queued"
    assert record["attempts"] == 1
    assert "queue_full" in record["last_error"]


def test_an_expired_park_becomes_evidence_and_stops_retrying(home, monkeypatch):
    from cron import bot_chat_legacy
    from cron.bot_chat_legacy import drain_legacy_pending

    monkeypatch.setattr(mailbox, "deliver_to_live_owner", _refused("queue_full"))
    assert delivery._deliver_result(_job(), "payload") is None
    record_path = _pending(home)[0]
    record = json.loads(record_path.read_text())
    record.update(attempts=7, last_error="AuthorityRefusal: queue_full",
                  parked_at=record["parked_at"] - int(7 * 3600 * 1e9))  # parked 7 h ago
    record_path.write_text(json.dumps(record))

    calls = Mock(side_effect=_refused("queue_full"))
    monkeypatch.setattr(mailbox, "deliver_to_live_owner", calls)
    drain_legacy_pending()

    final = json.loads(record_path.read_text())
    assert final["status"] == "expired"
    assert "7 hand-off attempt(s)" in final["error"] and "queue_full" in final["error"]
    assert calls.call_count == 0  # the bound is checked before the door is re-attempted


def test_a_fresh_park_is_still_retried(home, monkeypatch):
    from cron.bot_chat_legacy import PARK_MAX_AGE_S, drain_legacy_pending

    monkeypatch.setattr(mailbox, "deliver_to_live_owner", _refused("queue_full"))
    assert delivery._deliver_result(_job(), "payload") is None
    record_path = _pending(home)[0]
    record = json.loads(record_path.read_text())
    record["parked_at"] -= int((PARK_MAX_AGE_S / 2) * 1e9)
    record_path.write_text(json.dumps(record))
    drain_legacy_pending()
    assert json.loads(record_path.read_text())["status"] == "queued"


def test_a_retired_cli_record_with_a_counter_sequence_is_never_expired_by_age(home, monkeypatch):
    """The retired CLI lane's records carry a small ``sequence`` ORDERING counter, not a time.

    Reading it as a timestamp would mark every such record ancient and drop it on the first tick —
    the exact silent loss this card is about. An undated record is dated from its file mtime.
    """
    import json as _json
    from cron.bot_chat_legacy import drain_legacy_pending, parked_age_s

    monkeypatch.setattr(mailbox, "deliver_to_live_owner", _refused("queue_full"))
    assert delivery._deliver_result(_job(), "payload") is None
    record_path = _pending(home)[0]
    record = _json.loads(record_path.read_text())
    record.pop("parked_at")
    record["sequence"] = 1  # a CLI-era ordering counter
    record_path.write_text(_json.dumps(record))

    assert parked_age_s(record) is None
    drain_legacy_pending()
    after = _json.loads(record_path.read_text())
    assert after["status"] == "queued"
    assert after["parked_at"] > 10 ** 17  # back-filled from the file's mtime, not from the counter
