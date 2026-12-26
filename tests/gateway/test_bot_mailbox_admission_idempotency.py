"""t_b10f9abd — three defects in the Bot mailbox/DM transport, reported by @pve 2026-12-13
while adjudicating parked record ``d6883058fad34dc4deaff6024b496a0506772adff40fac5d09c613ceb6e57c1e``
on the claude lane (claude gateway mid compaction storm, 45K-char summaries admitted ~every 4 min).

DEFECT 1 — the pre-admission pin ``_admit`` writes before its admission commits carries
``principal_id`` and no ``admission_id``. ``_scan_records`` only spares that shape when the caller
passed a ``pins`` bucket, so every other scan called it malformed: claude's gateway logged
``Skipping malformed Bot mailbox receipt …/d6883058….json (missing canonical fields: admission_id)``
five times (03:16:44 → 03:20:44, one per 60 s), and the pin cleared only when the owner scan withdrew
it at age 350 s — the whole ``_PIN_GRACE_SECONDS`` window. Producing-contract repair: an ``_admit``
whose admission call *finished* with a non-``AuthorityRefusal`` exception (a dial that died, a
timeout) provably committed nothing, so the producer withdraws its own pin then instead of leaving
the resend to the grace window. Reader half: a valid in-flight pin is never "malformed".

DEFECT 2 — after that withdrawal the same 4526-char body (sha 5c6a55e9f4c7067e) was admitted THREE
times as byte-identical messages at 03:24:34 (state.db ids 159811/159822/159831): each replay
re-pinned under a fresh delivery id, and idempotency is keyed on the delivery id alone. Repair: a
fresh id whose ``(message, author, notification_category, principal)`` identity matches a receipt
this mailbox admitted inside the pin-grace window answers from that receipt instead of admitting
again. Outside the window — or from another writer, or in another category — identical text is
simply a new delivery.

DEFECT 3 — ``_wait_live_dm`` exits 1 carrying the 13 KB ``GatewayRPCError 'unknown_execution'``
payload when its LAST poll fails, even though the record then transfers fine. A poll error says
nothing about what the owner's receipt holds: the durable receipt is the tie-breaker, and the error
text stays visible in the payload/log.

All tests run against the real mailbox writers/readers with no live gateway (the same shapes
``test_peer_dm_bot_chat_headless.py`` pins, driven at the unit seam instead).
"""

import asyncio
import contextlib
import json
import logging
import os
import time
from types import SimpleNamespace

import pytest

from bots.dm_delivery import _wait_live_dm
from bots.live_delivery import DELIVERY_DIR_NAME
from gateway.session_bot import (
    _admit,
    _deliver,
    _is_pre_admission_pin,
    _scan_records,
)
from gateway.session_bot_mailbox import _UNCHECKED, write_receipt

GATEWAY_ERROR_TEXT = (
    "GatewayRPCError(-32000, \"GatewayRPCError: unknown_execution: Bot Chat delivery "
    "d6883058fad34dc4deaff6024b496a0506772adff40fac5d09c613ceb6e57c1e already has a delivery record; "
    "retry with the same id and pinned owner/message to inspect the existing state\", "
    "{'error': 'unknown_execution', 'admitted': False})"
)


def _key(n):
    """A delivery id in the only shape the transport accepts: 32 lowercase hex characters."""
    return f"{n:032x}"


def _mailbox(tmp_path):
    root = tmp_path / "runtime" / DELIVERY_DIR_NAME
    root.mkdir(parents=True)
    return tmp_path, root


def _pin_fields(key, **over):
    """The exact shape ``_admit`` writes before the admission commits (session_bot._admit)."""
    return dict(delivery_id=key, profile_home="home", session_id="s1", principal_id="bot",
                message="body", notification_category="result", status="ambiguous",
                created_at=time.time(), sequence=1, has_reply=False, **over)


def _settled_receipt(key, message, *, created_at=None, **over):
    # author stays None: these deliveries are producer-authored (no turn author), which is the
    # shape the reported traffic had, and the gateway compares the author exactly.
    record = dict(delivery_id=key, profile_home="home", session_id="s1", principal_id="bot",
                  author=None, admission_id=f"adm-{key[:8]}", message=message,
                  notification_category="result", status="canonical",
                  created_at=created_at or time.time(), sequence=1, has_reply=True,
                  reply="done")
    record.update(over)
    return record


# ------------------------------------------------------------------- DEFECT 1 — pin lifecycle


def test_in_flight_pre_admission_pin_is_never_reported_malformed(tmp_path, caplog):
    """A pin with no ``admission_id`` is a valid transient record: no caller may log it malformed.

    RED on base: the pin bucket was only filled when the caller passed ``pins``, so every other
    scan warned — pve counted five warnings while this exact record aged.
    """
    home, root = _mailbox(tmp_path)
    key = _key(1)
    record = _pin_fields(key)
    assert _is_pre_admission_pin(root / f"{key}.json", record)
    asyncio.run(write_receipt(home, record, expect=_UNCHECKED))
    with caplog.at_level(logging.WARNING, logger="gateway.session_bot"):
        seen = list(_scan_records(root))
    assert seen == []                                     # still excluded from the result set
    assert "Skipping malformed Bot mailbox receipt" not in caplog.text


def test_an_owner_scan_still_collects_the_in_flight_pin(tmp_path, caplog):
    """The grace window depends on the owner scan seeing the pin, so silence must not lose it."""
    home, root = _mailbox(tmp_path)
    key = _key(2)
    asyncio.run(write_receipt(home, _pin_fields(key), expect=_UNCHECKED))
    pins = []
    with caplog.at_level(logging.WARNING, logger="gateway.session_bot"):
        assert list(_scan_records(root, pins)) == []
    assert [path.name for path, _, _ in pins] == [f"{key}.json"]
    assert "Skipping malformed Bot mailbox receipt" not in caplog.text


def test_a_record_that_is_not_an_in_flight_pin_is_still_reported_malformed(tmp_path, caplog):
    """Silencing the designed shape must not silence the broken ones: garbage still warns."""
    home, root = _mailbox(tmp_path)
    (root / "garbage.json").write_text("[42]", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="gateway.session_bot"):
        assert list(_scan_records(root)) == []
    assert any("garbage.json" in r.getMessage() for r in caplog.records)


class _FailingAuthority:
    """An admission call that finishes without committing (a dial that died after its request)."""

    profile_id = "targetp"

    class runner:
        @staticmethod
        def _adapter_for_source(source):
            return object()

    async def admit_automation(self, adapter, event, request_id):
        self.ran.append(request_id)
        raise RuntimeError(GATEWAY_ERROR_TEXT)

    def __init__(self):
        self.ran = []


def _admit_args():
    actor = SimpleNamespace(subject="bot", capabilities=frozenset({"session:submit"}),
                            profile_id="targetp")
    live = SimpleNamespace(source=SimpleNamespace(), route="bot:chat")
    entry = SimpleNamespace(session_id="s1")
    return actor, live, entry, entry


def test_finished_failed_admission_withdraws_its_own_pin_immediately(tmp_path, monkeypatch):
    """The producer that pinned settles its own pin when its admission call finished uncommitted.

    RED on base: only ``AuthorityRefusal`` was handled, so any other exception left the pin for the
    300 s grace window — the 350 s wait pve recorded before the resend could admit.
    """
    home, root = _mailbox(tmp_path)
    key = _key(3)
    authority = _FailingAuthority()
    actor, live, ref, entry = _admit_args()
    monkeypatch.setattr("gateway.session_bot._admission_at", lambda *a, **k: None)

    with pytest.raises(RuntimeError):
        asyncio.run(_admit(authority, actor, home, root, key, "body", ref, live, entry))

    assert authority.ran == ["bot:" + key]                # the admission call really ran
    assert not (root / f"{key}.json").exists()            # and its pin is gone now, not at +300 s


def test_committed_admission_keeps_the_pin(tmp_path, monkeypatch):
    """The withdrawal is proven, not assumed: a committed admission keeps the unknown record."""
    home, root = _mailbox(tmp_path)
    key = _key(4)
    authority = _FailingAuthority()
    actor, live, ref, entry = _admit_args()
    monkeypatch.setattr("gateway.session_bot._admission_at", lambda *a, **k: "adm-1")

    with pytest.raises(RuntimeError):
        asyncio.run(_admit(authority, actor, home, root, key, "body", ref, live, entry))

    assert (root / f"{key}.json").exists()


# ------------------------------------------------------------------- DEFECT 2 — triple admission


def _stub_delivery_path(monkeypatch, home, root, fake_admit):
    """Drive ``_deliver`` (the admission decision point) with no live gateway behind it."""

    async def fake_target(authority, actor):
        return (SimpleNamespace(session_id="s1"),
                SimpleNamespace(source=SimpleNamespace(), route="bot:chat"),
                SimpleNamespace(session_id="s1"))

    async def fake_publish(authority, hm, record):
        return {"status": "settled", "delivery_id": record["delivery_id"],
                "session_id": record["session_id"], "reply": record.get("reply")}

    def fake_home(authority, actor, profile):        # sync in both base and patched code
        return home

    async def fake_migrate(authority, actor, hm, root):
        return None

    monkeypatch.setattr("gateway.session_bot._admit", fake_admit)
    monkeypatch.setattr("gateway.session_bot._target", fake_target)
    monkeypatch.setattr("gateway.session_bot._home", fake_home)
    monkeypatch.setattr("gateway.session_bot._migrate", fake_migrate)
    monkeypatch.setattr("gateway.session_bot._publish_result", fake_publish)
    monkeypatch.setattr("gateway.session_bot.mailbox_lock",
                        lambda authority: contextlib.nullcontext())
    monkeypatch.setattr("gateway.session_bot.authority_persistence",
                        lambda authority: SimpleNamespace(
                            sessions=SimpleNamespace(get_by_title=lambda title: None)))
    authority = SimpleNamespace(profile_id="targetp", authorize=lambda *a, **k: None,
                                _require_admission_open=lambda: None)
    return SimpleNamespace(authority=authority,
                           actor=SimpleNamespace(subject="bot", profile_id="senderp"))


def _recording_admit(admitted):
    async def fake_admit(authority, actor, hm, root, key, message, ref, live, entry, **kw):
        admitted.append(key)
        return {"status": "settled", "delivery_id": key, "session_id": "s1"}
    return fake_admit


def _admit_with_prior(tmp_path, monkeypatch, prior):
    """A mailbox holding ``prior`` (already admitted) and a ``_deliver`` connection that records
    every admission it performs."""
    home, root = _mailbox(tmp_path)
    if prior is not None:
        asyncio.run(write_receipt(home, prior, expect=_UNCHECKED))
    admitted = []
    connection = _stub_delivery_path(monkeypatch, home, root, _recording_admit(admitted))
    return home, root, admitted, connection


def test_replay_under_a_fresh_delivery_id_does_not_admit_the_body_twice(tmp_path, monkeypatch):
    """RED on base: a replay that re-pins after a pre-admission withdrawal mints a new id, the
    id-keyed idempotency misses it, and the same body is admitted again — pve saw three admissions
    of one body, waking the profile three times in the same second."""
    body = "x" * 4526
    first, second = _key(5), _key(6)
    home, root, admitted, connection = _admit_with_prior(
        tmp_path, monkeypatch, _settled_receipt(first, body))

    answer = asyncio.run(_deliver(connection, {"id": second, "message": body}))

    assert admitted == []                                  # DEFECT 2 on base: admitted again
    assert answer["delivery_id"] == first                  # answers from the receipt that exists


def test_the_same_body_admits_normally_once_its_window_closed(tmp_path, monkeypatch):
    """Content dedupe is a retry guard, not a message cache: an old identical body is a new delivery."""
    body = "same words again"
    first, second = _key(7), _key(8)
    home, root, admitted, connection = _admit_with_prior(
        tmp_path, monkeypatch, _settled_receipt(first, body))
    aged = root / f"{first}.json"
    old = time.time() - 86400
    os.utime(aged, (old, old))                             # admitted a day ago

    answer = asyncio.run(_deliver(connection, {"id": second, "message": body}))

    assert admitted == [second] and answer["delivery_id"] == second


def test_a_different_body_under_a_fresh_id_admits(tmp_path, monkeypatch):
    """The dedupe keys on the delivery's identity, so unrelated traffic is untouched."""
    first, second = _key(9), _key(10)
    home, root, admitted, connection = _admit_with_prior(
        tmp_path, monkeypatch, _settled_receipt(first, "an alert"))

    answer = asyncio.run(_deliver(connection, {"id": second, "message": "a different alert"}))

    assert admitted == [second] and answer["delivery_id"] == second


def test_identical_text_in_another_category_is_a_new_delivery(tmp_path, monkeypatch):
    """A diagnostic and a result carrying the same words are two different deliveries: the dedupe
    keys on the notification category too (the only two the gateway accepts are result/diagnostic)."""
    body = "the same sentence"
    first, second = _key(11), _key(12)
    home, root, admitted, connection = _admit_with_prior(
        tmp_path, monkeypatch, _settled_receipt(first, body, notification_category="result"))

    answer = asyncio.run(_deliver(connection, {"id": second, "message": body,
                                               "notification_category": "diagnostic"}))

    assert admitted == [second] and answer["delivery_id"] == second


def test_identical_text_from_another_writer_is_a_new_delivery(tmp_path, monkeypatch):
    """Two bots posting the same line to one mailbox are two deliveries: the dedupe keys on the
    writer, so a peer's message is never swallowed as a replay of someone else's."""
    body = "deployed"
    first, second = _key(13), _key(14)
    home, root, admitted, connection = _admit_with_prior(
        tmp_path, monkeypatch, _settled_receipt(first, body, principal_id="bot:other"))

    answer = asyncio.run(_deliver(connection, {"id": second, "message": body}))

    assert admitted == [second] and answer["delivery_id"] == second


# ------------------------------------------------------------------- DEFECT 3 — exit code


def _receipt_file(home, delivery_id, record):
    root = home / "runtime" / DELIVERY_DIR_NAME
    root.mkdir(parents=True, exist_ok=True)
    (root / f"{delivery_id}.json").write_text(json.dumps(record), encoding="utf-8")


def _ambiguous_wait(**over):
    """The shape ``_admit`` hands back when its admission call died: no terminal answer, and the
    last attempt's error text."""
    return dict(status="ambiguous", error=GATEWAY_ERROR_TEXT, **over)


def test_last_poll_error_with_a_settled_receipt_exits_zero(tmp_path, capsys, monkeypatch):
    """RED on base: the wait's last RPC died, the owner's receipt says the message landed →
    exit 0 with the error text kept, no failure-noise artifact for a delivery that landed."""
    import bots.live_delivery as ld

    key = _key(15)
    _receipt_file(tmp_path, key, dict(delivery_id=key, status="settled", reply="landed",
                                      admission_id="adm-15"))
    monkeypatch.setattr(ld, "await_delivery", lambda *a, **k: _ambiguous_wait())

    code = _wait_live_dm(str(tmp_path), key)
    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])

    assert code == 0
    assert payload["status"] == "settled"
    assert payload["error"] == GATEWAY_ERROR_TEXT       # retry error retained, never swallowed
    assert "already has a delivery record" in payload["error"]
    assert payload.get("reply") == "landed" and payload.get("admission_id")


def test_last_poll_error_with_a_still_claimed_receipt_stays_unresolved(tmp_path, capsys, monkeypatch):
    """The receipt decides, and only when it actually settled: a claimed receipt keeps exit 1."""
    import bots.live_delivery as ld

    key = _key(16)
    _receipt_file(tmp_path, key, dict(delivery_id=key, status="claimed"))
    monkeypatch.setattr(ld, "await_delivery", lambda *a, **k: _ambiguous_wait())

    code = _wait_live_dm(str(tmp_path), key)
    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])

    assert code == 1 and payload["status"] == "ambiguous"


def test_a_truly_unresolved_wait_still_exits_one(tmp_path, capsys, monkeypatch):
    """Exit 0 is earned by the durable receipt, not by hoping: an unresolved record stays exit 1,
    with the retry errors retained."""
    import bots.live_delivery as ld

    key = _key(17)
    _receipt_file(tmp_path, key, dict(delivery_id=key, status="ambiguous",
                                      error=GATEWAY_ERROR_TEXT))
    monkeypatch.setattr(ld, "await_delivery", lambda *a, **k: _ambiguous_wait())

    code = _wait_live_dm(str(tmp_path), key)
    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])

    assert code == 1 and payload["status"] == "ambiguous"
    assert payload["error"] == GATEWAY_ERROR_TEXT
