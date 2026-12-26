"""Bounded fresh-id redrive ladder + identity-bound twin closure (card t_ca7eba4f).

The 2026-12-14/15 backlog window hard-dropped low-cadence reports: a weekly
skill-sync-audit lost a full cycle, and daily reports (pc-daily-new-products
-autoadd 02:14, temu-appeal-watch-daily 07:46) were lost the same way — the
delivery carried ``last_delivery_error=admission_conflict`` and NOTHING ever
re-offered it before the next schedule fire. These tests pin the repair:

* a quarantined payload re-offers itself on a BOUNDED fresh-id ladder
  (immediate, +5m, +15m, +30m) instead of waiting for the next occurrence;
* a replay-stage ``admission_conflict`` CLIMBS the ladder — with the default
  (parking-set) vocabulary it collapsed to an unclassified dead end, which is
  how this suite proved the widened-vocabulary fix before production;
* each rung carries its own delivery identity; a settled chain never posts
  again; the ladder spends itself into a durable terminal with the payload
  retained (never an inferred verdict, never a silent drop);
* twin closure cancels a superseded queued original only when the replay's
  OWN receipt settled, and never touches it while the outcome is unsettled.
"""

import json
import time

import pytest

import bots.live_delivery as mailbox
import cron.bot_chat_legacy as legacy
from cron.bot_chat_legacy import (
    MAX_REDRIVE_ATTEMPTS,
    QUARANTINE_REFUSALS,
    QUARANTINE_TERMINAL_REFUSALS,
    list_quarantined,
    quarantine,
    replay_id,
)
from persistence.core.errors import AuthorityRefusal
from utils import atomic_json_write

JOB = {"id": "992a8eaa39b1", "name": "skill-sync-audit"}


@pytest.fixture(autouse=True)
def _instant_ladder(monkeypatch):
    """Walk every rung inside one test: no wall-clock sleeps."""
    monkeypatch.setattr(legacy, "REDRIVE_LADDER_SECONDS", (0, 0, 0))


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A target home; the authority seam is patched on ``bots.live_delivery``
    (the module the quarantine lane lazy-imports at call time)."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "state.db").write_text("")
    monkeypatch.setattr(legacy, "find_canonical_live_owner",
                        lambda profile_home: {"session_id": "bot"}, raising=False)
    return tmp_path


def _authority(monkeypatch, behavior):
    """Install a fake authority on the mailbox module (the import site)."""
    monkeypatch.setattr(mailbox, "find_canonical_live_owner",
                        lambda profile_home: {"session_id": "bot"})
    monkeypatch.setattr(mailbox, "deliver_to_live_owner", behavior)


def _busy(home_arg, owner, message, *, delivery_id=None, **kw):
    # Conflict is a pinned identity/route refusal, not the busy-FIFO code.
    raise AuthorityRefusal("admission_conflict")


def _read(path):
    return json.loads(path.read_text())


def _record(key, target_home, **over):
    base = {
        "id": key, "job": dict(JOB), "content": "weekly report body",
        "home": str(target_home), "for_failure": False, "reason": "admission_conflict",
        "replay": True, "supersedes": [], "attempts": 0, "replayed": False,
        "status": "quarantined", "parked_at": time.time_ns(), "sequence": 0,
    }
    base.update(over)
    return base


def _plant(root, record, rel=None):
    base = root if rel is None else root / rel
    path = base / "cron" / "bot_chat_quarantine" / f"{record['id']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json_write(path, record)
    return path


def test_widened_vocab_covers_the_quarantine_codes():
    # The replay stage classifies refusals against this set; a code missing
    # here collapses a climbable refusal into the unclassified terminal
    # branch — the exact defect that turned this lane into a slower drop.
    assert {"admission_conflict", "payload_conflict"} <= QUARANTINE_REFUSALS
    assert "admission_started" in QUARANTINE_TERMINAL_REFUSALS


def test_busy_replays_climb_the_ladder_then_spend(home, monkeypatch):
    calls = []

    def busy(home_arg, owner, message, *, delivery_id=None, **kw):
        calls.append(delivery_id)
        raise AuthorityRefusal("admission_conflict")

    _authority(monkeypatch, busy)
    assert quarantine("occ-1", JOB, "weekly report body", home,
                      for_failure=False, reason="admission_conflict") is True

    for rung in range(1, MAX_REDRIVE_ATTEMPTS):
        legacy.drain_quarantined()
        rec = list_quarantined()[0]
        assert rec["attempts"] == rung, f"rung {rung} must spend exactly one attempt"
        assert rec["status"] == "quarantined"
        assert not rec.get("replay_exhausted")
        assert len(calls) == rung
        # each rung has its OWN delivery identity (a spent id never re-offers)
        assert calls[rung - 1] == replay_id("occ-1", rung)

    legacy.drain_quarantined()  # the last rung refuses too
    rec = list_quarantined()[0]
    assert rec["attempts"] == MAX_REDRIVE_ATTEMPTS
    assert rec["replay_exhausted"] is True
    assert rec["status"] == "quarantined"
    assert "ladder budget is spent" in rec["error"]
    assert rec["content"] == "weekly report body"  # payload retained as evidence

    legacy.drain_quarantined()
    assert len(calls) == MAX_REDRIVE_ATTEMPTS  # a spent chain never re-posts


def test_settled_replay_transfers_and_never_reposts(home, monkeypatch):
    calls = []

    def settles(home_arg, owner, message, *, delivery_id=None, **kw):
        calls.append(delivery_id)
        return {"status": "settled", "delivery_id": delivery_id}

    _authority(monkeypatch, settles)
    quarantine("occ-2", JOB, "daily report body", home,
               for_failure=False, reason="admission_conflict")
    legacy.drain_quarantined()
    rec = list_quarantined()[0]
    assert rec["status"] == "transferred"
    assert rec["receipt_status"] == "settled"
    assert rec["replayed_at"] > 0
    assert calls == [replay_id("occ-2", 1)]

    legacy.drain_quarantined()
    legacy.drain_quarantined()
    assert len(calls) == 1  # exactly one post per settled chain


def test_busy_parking_code_at_replay_hands_off_to_the_park(home, monkeypatch):
    # ``queue_full`` is the parking lane's own code: the chain hands over and
    # the park-expiry (not a second quarantine replay) re-arms the ladder.
    def queue_full(home_arg, owner, message, **kw):
        raise AuthorityRefusal("queue_full")

    _authority(monkeypatch, queue_full)
    quarantine("occ-3", JOB, "body", home, for_failure=False, reason="admission_conflict")
    legacy.drain_quarantined()
    rec = list_quarantined()[0]
    assert rec["status"] == "handed_off"


def test_unbound_result_is_held_without_duplicate_execution(home, monkeypatch):
    # Exercise the real public quarantine guard. It discards unrelated reply
    # text, but cannot prove the turn did not act; automatic replay is unsafe.
    calls = []

    def unbound(home_arg, owner, message, *, delivery_id=None, **kw):
        calls.append(delivery_id)
        from gateway.session_results import fail_unbound_inbound_delivery_result
        value = {"_compressed": True, "messages": [], "current_turn_user_idx": None,
                 "final_response": "unrelated controlled fixture output"}
        assert fail_unbound_inbound_delivery_result(
            {"request_id": "bot:" + delivery_id}, value)
        assert value["final_response"] == "" and value["failed"] is True
        return {"status": "failed", "delivery_id": delivery_id,
                "error": value["error"]}

    _authority(monkeypatch, unbound)
    quarantine("occ-4", JOB, "body", home, for_failure=False,
               reason="result_unbound", replay=True)
    legacy.drain_quarantined()
    rec = list_quarantined()[0]
    assert rec["replay_exhausted"] is True
    assert rec["receipt_status"] == "failed"
    assert "held without another wake" in rec["error"]
    legacy.drain_quarantined()
    assert len(calls) == 1


def test_twin_close_cancels_superseded_only_on_settled_identity(home, monkeypatch):
    calls, cancelled, read_ids = [], [], []

    def settles(home_arg, owner, message, *, delivery_id=None, **kw):
        calls.append(delivery_id)
        return {"status": "settled", "delivery_id": delivery_id}

    def fake_read(home_arg, rid):
        read_ids.append(rid)
        return {"status": "settled"}

    def fake_cancel(home_arg, pred, **kw):
        cancelled.append(pred)
        return {"status": "cancelled", "delivery_id": pred}

    _authority(monkeypatch, settles)
    # the twin closer lazy-imports these from bots.live_delivery per call
    monkeypatch.setattr(mailbox, "read_delivery_result", fake_read)
    monkeypatch.setattr(mailbox, "cancel_queued_delivery", fake_cancel)

    quarantine("occ-5", JOB, "body", home, for_failure=False,
               reason="admission_conflict", supersedes=["orig-queued-1"])
    legacy.drain_quarantined()
    rec = list_quarantined()[0]
    assert calls == [replay_id("occ-5", 1)]
    # closure trusts the replay's OWN receipt identity — never a text match
    assert replay_id("occ-5", 1) in read_ids
    assert cancelled == ["orig-queued-1"]
    assert rec.get("superseded_closed") == ["orig-queued-1"]


def test_unsettled_replay_never_cancels_the_original(home, monkeypatch):
    cancelled = []
    _authority(monkeypatch, _busy)
    monkeypatch.setattr(mailbox, "cancel_queued_delivery",
                        lambda home_arg, pred, **kw: cancelled.append(pred))

    quarantine("occ-6", JOB, "body", home, for_failure=False,
               reason="admission_conflict", supersedes=["orig-queued-2"])
    legacy.drain_quarantined()  # rung 1 refused: nothing proven delivered
    assert cancelled == []
    rec = list_quarantined()[0]
    assert not rec.get("superseded_closed")


def test_drain_walks_profile_homes_not_just_the_root(tmp_path, monkeypatch):
    # Profile cron quarantines live under the PROFILE's HERMES_HOME (the 12-15
    # 1up drops). A root drain that only walked the root never touched them.
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(legacy, "REDRIVE_LADDER_SECONDS", (0, 0, 0))
    prof = tmp_path / "profiles" / "1up"
    (prof / "state.db").parent.mkdir(parents=True, exist_ok=True)
    (prof / "state.db").write_text("")

    calls = []

    def busy(home_arg, owner, message, *, delivery_id=None, **kw):
        calls.append(str(home_arg))
        raise AuthorityRefusal("admission_conflict")

    monkeypatch.setattr(mailbox, "find_canonical_live_owner",
                        lambda profile_home: {"session_id": "bot"})
    monkeypatch.setattr(mailbox, "deliver_to_live_owner", busy)

    p_prof = _plant(tmp_path, _record("prof-1", prof), rel="profiles/1up")
    p_root = _plant(tmp_path, _record("root-1", tmp_path / "vanished"))

    legacy.drain_quarantined()

    prof_rec = _read(p_prof)
    root_rec = _read(p_root)
    assert prof_rec["attempts"] == 1 and str(prof) in calls  # profile lane driven
    # a vanished target home is a durable terminal — kept, never purged
    assert root_rec["replay_exhausted"] is True
    assert "no longer exists" in root_rec["error"]


@pytest.mark.parametrize("available_store", [True, False])
def test_legacy_pending_drain_walks_profile_homes(tmp_path, monkeypatch, available_store):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    # Walk coverage must reach transport; an inaccessible store is discovery uncertainty.
    target = tmp_path / "available-target"
    target.mkdir()
    if available_store:
        (target / "state.db").write_text("")
    parked_dir = tmp_path / "profiles" / "1up" / "cron" / "bot_chat_pending"
    parked_dir.mkdir(parents=True)
    parked = parked_dir / "p1.json"
    atomic_json_write(parked, {
        "id": "p1", "status": "queued", "content": "body",
        "home": str(target), "job": dict(JOB),
        "parked_at": time.time_ns(), "sequence": 1, "attempts": 0,
        "for_failure": False,
    })

    calls = []

    def boom(*a, **k):
        calls.append(k)
        # Post-dial uncertainty is resendable only through the exact idempotent door.
        raise RuntimeError("transport died")

    monkeypatch.setattr(mailbox, "find_canonical_live_owner",
                        lambda profile_home: {"session_id": "bot"})
    monkeypatch.setattr(mailbox, "deliver_to_live_owner", boom)
    legacy.drain_legacy_pending()
    record = _read(parked)
    assert record["status"] == "queued"
    assert len(calls) == int(available_store)
    if available_store:
        assert record["outcome_unconfirmed"] is True
        assert record["last_error"] == "RuntimeError: transport died"
        assert record["id"] == "p1"  # Retry keeps the same idempotent delivery identity.
        assert record["delay"] == 30
        assert record["attempts"] == 1
    else:
        assert record["attempts"] == 0  # Discovery uncertainty spends no attempt.


def test_quarantine_never_overwrites_and_rows_carry_paths(home):
    assert quarantine("dup-1", JOB, "first payload", home,
                      for_failure=False, reason="admission_conflict") is True
    assert quarantine("dup-1", JOB, "second payload", home,
                      for_failure=False, reason="admission_conflict") is False
    rows = list_quarantined()
    assert len(rows) == 1
    assert rows[0]["content"] == "first payload"
    assert rows[0]["path"]  # multi-root writers write back to the record's own file


def test_profile_park_expiry_keeps_one_chain_and_budget(tmp_path, monkeypatch):
    """The quarantine→park→expiry cycle must not mint a fresh four-attempt budget."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    profile = tmp_path / "profiles" / "worker"
    profile.mkdir(parents=True)
    (profile / "state.db").touch()
    parent = _plant(tmp_path, _record("profile-chain", profile), rel="profiles/worker")

    def full(*args, **kwargs):
        raise AuthorityRefusal("queue_full")

    _authority(monkeypatch, full)
    monkeypatch.setattr(legacy, "PARK_MAX_AGE_S", -1)
    for rung in range(1, MAX_REDRIVE_ATTEMPTS + 1):
        legacy.drain_quarantined()
        chain = _read(parent)
        assert chain["attempts"] == rung
        parked = profile / "cron" / "bot_chat_pending" / f"{replay_id('profile-chain', rung)}.json"
        assert parked.is_file(), "a profile-held chain must park in its own source home"
        legacy.drain_legacy_pending()
        assert _read(parked)["status"] == "expired"
        chain = _read(parent)
        assert chain["status"] == "quarantined"
        assert chain["attempts"] == rung
    assert _read(parent)["replay_exhausted"] is True
    legacy.drain_quarantined()
    assert _read(parent)["attempts"] == MAX_REDRIVE_ATTEMPTS
    assert len(list_quarantined()) == 1, "expiry must never create a new root/budget"


def test_legacy_terminal_unknown_outcome_is_not_revived(home, monkeypatch):
    """Original refusal class does not establish the later replay's outcome."""
    calls = []
    _authority(monkeypatch, lambda *a, **k: calls.append(k))
    path = _plant(home, _record(
        "old-unknown", home, replayed=True, attempts=1,
        error="the target refused the single replay too; kept as evidence, never replayed again",
        last_error="GatewayRPCError: connection lost after send"))
    legacy.drain_quarantined()
    assert calls == [], "no automatic revival from ambiguous historical evidence"
    assert _read(path)["replayed"] is True


def test_twin_cancel_failure_is_retried_not_marked_closed(home, monkeypatch):
    cancelled = []
    _authority(monkeypatch, lambda *a, **k: {"status": "settled"})
    monkeypatch.setattr(mailbox, "read_delivery_result", lambda *a: {"status": "settled"})

    def cancel(*a, **kw):
        cancelled.append(a[1])
        if len(cancelled) == 1:
            raise OSError("temporary receipt lock failure")
        return {"status": "cancelled"}

    monkeypatch.setattr(mailbox, "cancel_queued_delivery", cancel)
    quarantine("twin-retry", JOB, "body", home, for_failure=False,
               reason="admission_conflict", supersedes=["original"])
    legacy.drain_quarantined()
    assert list_quarantined()[0].get("superseded_closed") is None
    legacy.drain_quarantined()
    assert cancelled == ["original", "original"]
    assert list_quarantined()[0]["superseded_closed"] == ["original"]


def test_redrive_claim_is_durable_before_transport(home, monkeypatch):
    path = home / "cron" / "bot_chat_quarantine" / "durable.json"

    def send(*a, **kw):
        saved = _read(path)
        assert saved["replayed"] is True
        assert saved["attempts"] == 1
        assert saved["replay_id"] == kw["delivery_id"]
        return {"status": "settled"}

    _authority(monkeypatch, send)
    quarantine("durable", JOB, "body", home, for_failure=False, reason="admission_conflict")
    legacy.drain_quarantined()
    assert _read(path)["status"] == "transferred"


def test_uncertain_park_expiry_never_mints_a_fresh_wake(home, monkeypatch):
    legacy.defer("uncertain-park", JOB, "body", home, for_failure=False)
    path = home / "cron" / "bot_chat_pending" / "uncertain-park.json"

    def uncertain(*a, **kw):
        raise RuntimeError("connection lost after request sent")

    _authority(monkeypatch, uncertain)
    legacy.drain_legacy_pending()
    assert _read(path)["attempts"] == 1
    monkeypatch.setattr(legacy, "PARK_MAX_AGE_S", -1)
    legacy.drain_legacy_pending()
    assert _read(path)["status"] == "expired"
    assert "unconfirmed" in _read(path)["error"]
    assert list_quarantined() == [], "unknown admission cannot start a fresh-id chain"


def test_uncertain_refusal_at_replay_does_not_climb(home, monkeypatch):
    class Uncertain(AuthorityRefusal):
        admitted = False

    def uncertain(*a, **kw):
        raise Uncertain("admission_conflict")

    _authority(monkeypatch, uncertain)
    quarantine("uncertain-refusal", JOB, "body", home, for_failure=False, reason="admission_conflict")
    legacy.drain_quarantined()
    rec = list_quarantined()[0]
    assert rec["replayed"] is True and rec["replay_exhausted"] is True
    assert "unconfirmed" in rec["error"]


def test_a2a_raw_payload_keeps_single_replay_contract(home, monkeypatch):
    calls = []

    def conflict(*a, **kw):
        calls.append(kw["delivery_id"])
        raise AuthorityRefusal("admission_conflict")

    _authority(monkeypatch, conflict)
    quarantine("dm-once", {}, "A2A notice", home, for_failure=False,
               reason="admission_conflict", raw=True)
    for _ in range(MAX_REDRIVE_ATTEMPTS + 1):
        legacy.drain_quarantined()
    assert calls == [replay_id("dm-once")]
    assert list_quarantined()[0]["replay_exhausted"] is True


def test_park_expiry_recovers_after_parent_write_before_park_write(home, monkeypatch):
    def full(*a, **kw):
        raise AuthorityRefusal("queue_full")

    _authority(monkeypatch, full)
    quarantine("expiry-crash", JOB, "body", home, for_failure=False, reason="admission_conflict")
    legacy.drain_quarantined()
    park = home / "cron" / "bot_chat_pending" / f"{replay_id('expiry-crash')}.json"
    write = legacy.atomic_json_write
    failures = []

    def fail_park_once(path, value, **kw):
        if path == park and value.get("status") == "expired" and not failures:
            failures.append(True)
            raise OSError("controlled crash boundary after root continuation persisted")
        return write(path, value, **kw)

    monkeypatch.setattr(legacy, "atomic_json_write", fail_park_once)
    monkeypatch.setattr(legacy, "PARK_MAX_AGE_S", -1)
    legacy.drain_legacy_pending()
    assert _read(park)["status"] == "queued"
    legacy.drain_legacy_pending()
    assert _read(park)["status"] == "expired"
    assert list_quarantined()[0]["attempts"] == 1
