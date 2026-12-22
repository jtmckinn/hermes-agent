"""Cron alert -> Bot Chat intake: a refused admission never silently drops the alert.

Measured on the live host 2026-12-14/15 (records under
``atlasclaw/artifacts/cron-alert-loss-admission-conflict-20261214/``):

* 39-41 cron alert legs across five profiles sat unsettled (pve ``pve-cron-dispatch-drop-watch``
  18-19 stuck, ``pve parked-card-rot`` 30,040 s = 8.3 h) and one leg went terminal
  ``LEG_ROUTE_DEAD`` with ``admission_terminal=failed`` — three alerts gone. The refusals were
  ``admission_conflict``, which the parking lane could not help with: the authority's promise
  ("the same delivery id admits later") only holds for the owner-state refusals.
* llmops job ``bd0d8cdc4fc2`` (``paiton-ghcr-image-tag-watch``, an image-tag security watch) failed
  every run with the exact error
  ``bot-chat delivery to profile 'llmops' unverified: delivery id already belongs to a different
  payload`` — a delivery id derived from the job and run, but not from the payload.
* At 05:36 EST 2026-12-15 ``bot-chat:pve`` held 28 receipts in ``queued`` against
  ``ADMISSION_QUEUE_MAX`` = 32 while still draining (26 settled in the same 20 h window), so the
  lane must keep admitting under queue pressure and must keep its parked set across a restart.

The golden rule this suite pins: uncertainty emits an EXPLICIT QUARANTINE state, never an inferred
silent verdict, never a duplicate wake, and a quarantine is replayed EXACTLY ONCE.
"""
import importlib
import json
import time

import pytest

from cron import scheduler_delivery as delivery
from bots import live_delivery as mailbox
from persistence.core.errors import AuthorityRefusal

#: Verbatim from the live deliveries.status='failed' row for job bd0d8cdc4fc2.
PRODUCTION_COLLISION_ERROR = (
    "bot-chat delivery to profile 'llmops' unverified: delivery id already belongs to a "
    "different payload")

#: The fake authority installed by the ``home`` fixture, keyed by the fixture home.
STATES: dict[str, dict] = {}


def _state(home) -> dict:
    """The fake authority belonging to a fixture home (refuse/calls/admissions/backlog)."""
    return STATES[str(home)]


def _refuse(home, reason, *, admitted=None):
    """Make the fake authority refuse the next admissions (``None`` clears the refusal)."""
    _state(home)["refuse"] = reason
    _state(home)["admitted"] = admitted


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A profile home with a live owner, inline cron, and an authority-faithful mailbox.

    The authority's documented contract (``bots.live_delivery.deliver_to_live_owner``): "Retry with
    the same id AND pinned owner/message ... Reusing an id with a different payload is an error,
    never an overwrite." Modelled here so id reuse behaves like the real admission store instead of
    a hand-waved mock.
    """
    from cron import jobs
    from gateway import config

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("_HERMES_CRON_EXTERNAL_WORKER", raising=False)
    monkeypatch.setattr(delivery._sched, "load_config", dict)
    monkeypatch.setattr(config, "load_gateway_config", lambda: None)
    monkeypatch.setattr(jobs, "update_job", lambda key, values: None)
    (tmp_path / "state.db").write_text("")

    admissions: dict[str, dict] = {}
    calls: list[tuple[str, str, str]] = []
    state = {"refuse": None, "admitted": None, "admissions": admissions, "calls": calls,
             "backlog": []}
    STATES[str(tmp_path)] = state

    def find_canonical_live_owner(profile_home):
        return {"session_id": "bot"}

    def deliver_to_live_owner(profile_home, owner, message, *, delivery_id,
                             notification_category="result", **kwargs):
        pinned = admissions.get(delivery_id)
        if pinned is not None:
            if (pinned["message"] != message
                    or pinned["notification_category"] != notification_category):
                calls.append((delivery_id, "refused", "admission_conflict"))
                exc = AuthorityRefusal("admission_conflict")
                if state["admitted"] is not None:
                    setattr(exc, "admitted", state["admitted"])
                raise exc
            calls.append((delivery_id, "replay", notification_category))
            return dict(pinned)
        if isinstance(state["refuse"], str):
            calls.append((delivery_id, "refused", state["refuse"]))
            exc = AuthorityRefusal(state["refuse"])
            if state["admitted"] is not None:
                setattr(exc, "admitted", state["admitted"])
            raise exc
        # A real admission carries its admission_id; an execution-bound record without one is
        # booked failed (upstream e8ebcd0fb75), so the fake must return the real receipt shape.
        receipt = {"status": "queued", "message": message, "delivery_id": delivery_id,
                   "notification_category": notification_category,
                   "admission_id": "admitted-" + delivery_id}
        admissions[delivery_id] = receipt
        calls.append((delivery_id, "admitted", notification_category))
        return dict(receipt)

    def read_delivery_result(profile_home, delivery_id):
        receipt = admissions.get(delivery_id)
        return dict(receipt) if receipt else None

    monkeypatch.setattr(mailbox, "find_canonical_live_owner", find_canonical_live_owner)
    monkeypatch.setattr(mailbox, "deliver_to_live_owner", deliver_to_live_owner)
    monkeypatch.setattr(mailbox, "read_delivery_result", read_delivery_result)
    return tmp_path


def _job(seq="run-1", **over):
    return dict(id="digest", name="Digest", execution_id=seq, deliver="bot-chat", **over)


def _pending(home):
    root = home / "cron" / "bot_chat_pending"
    return sorted(root.glob("*.json")) if root.is_dir() else []


def _quarantine(home):
    root = home / "cron" / "bot_chat_quarantine"
    return sorted(root.glob("*.json")) if root.is_dir() else []


def _records(paths):
    return [json.loads(p.read_text()) for p in paths]


def _rewrite_redrive_not_before(home, record_id, value):
    """Bring a quarantined record's next-rung deadline into (or out of) the now window."""
    path = home / "cron" / "bot_chat_quarantine" / f"{record_id}.json"
    data = json.loads(path.read_text())
    data["redrive_not_before"] = int(value)
    path.write_text(json.dumps(data))


def _key(job):
    return job["_bot_chat_delivery_receipts"]["bot-chat:(own)"]["delivery_id"]


def _admitted(home):
    return [c for c in _state(home)["calls"] if c[1] == "admitted"]


# --------------------------------------------------------------------------- #
# Defect 1 — admission_conflict was booked delivery_failed and the alert was dropped.
# --------------------------------------------------------------------------- #

def test_admission_conflict_is_quarantined_not_dropped(home):
    """A conflict refuses the id permanently, so it must NOT park (spin) and must NOT drop."""
    _refuse(home, "admission_conflict")
    job = _job()
    outcome = delivery._deliver_result(job, "pve parked-card-rot unsettled 30040s")

    # Held, never booked failed: ``delivery_failed`` means "nothing will happen", and something
    # still has this payload.
    assert outcome is None, outcome
    # Durable, explicit quarantine evidence naming the refusal...
    records = _records(_quarantine(home))
    assert len(records) == 1, records
    assert records[0]["status"] == "quarantined"
    assert records[0]["reason"] == "admission_conflict"
    assert records[0]["replay"] is True and records[0]["replayed"] is False
    assert "pve parked-card-rot unsettled 30040s" in records[0]["content"]
    # ...the receipt on the job names the same state, and nothing was parked under the spent id.
    assert job["_bot_chat_delivery_receipts"]["bot-chat:(own)"]["status"] == "quarantined"
    assert _pending(home) == []


def test_admission_started_quarantines_without_a_replay(home):
    """The id was already consumed by a real admission: a replay would be a duplicate wake."""
    _refuse(home, "admission_started")
    delivery._deliver_result(_job(), "alert")

    records = _records(_quarantine(home))
    assert [r["status"] for r in records] == ["quarantined"]
    assert records[0]["replay"] is False

    _refuse(home, None)
    before = len(_state(home)["calls"])
    from cron.bot_chat_legacy import drain_quarantined
    drain_quarantined()
    assert len(_state(home)["calls"]) == before  # never re-offered
    assert _records(_quarantine(home))[0]["replayed"] is False


def test_unconfirmed_admission_conflict_is_evidence_only(home):
    """``admitted: false`` means the outcome is unknown: quarantine as evidence, never re-offer."""
    _refuse(home, "admission_conflict", admitted=False)
    outcome = delivery._deliver_result(_job(), "alert")

    # Terminal quarantine (no replay pending) is booked as the failed delivery it is — with the
    # durable record kept — rather than reported as if a send were still coming.
    assert outcome and "quarantined" in outcome, outcome
    assert _records(_quarantine(home))[0]["replay"] is False

    _refuse(home, None)
    before = len(_state(home)["calls"])
    from cron.bot_chat_legacy import drain_quarantined
    drain_quarantined()
    assert len(_state(home)["calls"]) == before  # an unconfirmed outcome is never re-offered


def test_quarantine_gets_exactly_one_replay_under_a_fresh_id(home):
    """One payload, one replay attempt, ever — and never under the delivery id it conflicted on."""
    from cron.bot_chat_legacy import drain_quarantined, replay_id

    _refuse(home, "admission_conflict")
    job = _job()
    delivery._deliver_result(job, "pve dispatch-drop-watch 18 stuck")
    spent = _key(job)

    before = len(_state(home)["calls"])
    _refuse(home, None)
    drain_quarantined()
    drain_quarantined()
    drain_quarantined()  # the third drain must find the attempt already spent

    replays = _state(home)["calls"][before:]
    assert [c[0] for c in replays] == [replay_id(spent)], replays
    assert spent not in [c[0] for c in _state(home)["calls"][1:]]

    record = _records(_quarantine(home))[0]
    assert record["status"] == "transferred" and record["replayed"] is True
    assert record["replay_id"] == replay_id(spent)
    assert record["id"] == spent


def test_second_conflict_spends_ladder_rungs_and_closes_bounded(home):
    """A replay refused again is not a dead end: each refusal climbs one fresh-id rung with a
    delay, and when the budget is spent the payload closes EXPLICITLY — bounded, visible, and
    never an unbounded loop (ladder contract per card t_ca7eba4f; the old single-replay
    contract died with the silent-drop class it failed to cover)."""
    from cron.bot_chat_legacy import (
        MAX_REDRIVE_ATTEMPTS,
        drain_quarantined,
        replay_id,
    )

    _refuse(home, "admission_conflict")
    job = _job()
    delivery._deliver_result(job, "erpnext-feedback-to-delivery-lead alert")
    spent = _key(job)

    before = len(_state(home)["calls"])
    for rung in range(1, MAX_REDRIVE_ATTEMPTS + 1):
        _rewrite_redrive_not_before(home, spent, 0)  # suite must not sleep 5/15/30 minutes
        drain_quarantined()
        rec = _records(_quarantine(home))[0]
        assert rec["attempts"] == rung, rec
        if rung < MAX_REDRIVE_ATTEMPTS:
            assert not rec.get("replay_exhausted")
            assert rec["redrive_not_before"] > time.time_ns(), "rung must wait before the next attempt"
        else:
            assert rec["replay_exhausted"] is True

    assert [c[0] for c in _state(home)["calls"][before:]] == [
        replay_id(spent, n) for n in range(1, MAX_REDRIVE_ATTEMPTS + 1)
    ], "every rung must ride a fresh id, never the conflicted one"

    _rewrite_redrive_not_before(home, spent, 0)
    drain_quarantined()  # closed stays closed
    assert len(_state(home)["calls"]) == before + MAX_REDRIVE_ATTEMPTS
    record = _records(_quarantine(home))[0]
    assert record["status"] == "quarantined" and record["replayed"] is True
    assert record["last_error"]


def test_replay_refused_for_target_state_hands_off_to_the_bounded_park(home):
    """Busy target on the replay: park the replay id (one owner), close the quarantine record."""
    from cron.bot_chat_legacy import drain_legacy_pending, drain_quarantined

    _refuse(home, "admission_conflict")
    job = _job()
    delivery._deliver_result(job, "erpnext-go-progress-watch alert")
    spent = _key(job)

    _refuse(home, "queue_full")
    drain_quarantined()

    record = _records(_quarantine(home))[0]
    assert record["status"] == "handed_off" and record["replayed"] is True
    parked = _records(_pending(home))
    assert [p["id"] for p in parked] == [record["replay_id"]]
    assert record["replay_id"] != spent

    # The park lane owns it from here: once the FIFO clears, the alert is admitted exactly once.
    _refuse(home, None)
    drain_legacy_pending()
    drain_legacy_pending()
    assert len(_admitted(home)) == 1, _state(home)["calls"]
    assert [c[1] for c in _state(home)["calls"]] == ["refused", "refused", "admitted"]
    assert _records(_pending(home))[0]["status"] == "transferred"


# --------------------------------------------------------------------------- #
# Defect 2 — the delivery id ignored the payload: the production collision error.
# --------------------------------------------------------------------------- #

def test_same_run_id_with_new_payload_is_not_a_dropped_alert(home):
    """The live signature: job bd0d8cdc4fc2 failed on the payload-collision error every run."""
    job = _job(seq="bd0d8cdc4fc2-exec-1")
    assert delivery._deliver_result(job, "tag v1.2.3 seen on paiton/ghcr") is None

    # The same execution id delivers a DIFFERENT payload (re-run, redaction variance, or a renamed
    # job): base derived the id from [source_home, job, run, target] only, collided on its own id,
    # and dropped the alert.
    outcome = delivery._deliver_result(job, "tag v1.2.4 seen on paiton/ghcr")
    assert outcome != PRODUCTION_COLLISION_ERROR, outcome
    assert outcome is None, outcome

    admitted = _state(home)["admissions"]
    assert len(admitted) == 2, admitted
    assert {"tag v1.2.3 seen on paiton/ghcr", "tag v1.2.4 seen on paiton/ghcr"} <= {
        r["message"].split("\n\n", 1)[-1] for r in admitted.values()}
    assert _quarantine(home) == []


def test_result_and_failure_notice_do_not_share_one_delivery_id(home):
    """``deliver`` + ``failure_deliver`` on one execution are two alerts, not one collision."""
    job = _job(seq="exec-both")
    assert delivery._deliver_result(job, "watch output") is None
    assert delivery._deliver_result(job, "watch failed", for_failure=True) is None

    categories = sorted(r["notification_category"] for r in _state(home)["admissions"].values())
    assert categories == ["diagnostic", "result"]


def test_empty_payload_pair_on_one_execution_gets_distinct_delivery_ids(home):
    """Round-1 correction 2, literal: the @pve pair 30f0ea1d1b2a / 864a6057b376 — BOTH legs had
    ``content=''`` and the id was byte-identical, so the second attempt died as
    ``admission_conflict`` against the confirmed-admitted first one (rows in deliveries.db).

    The sibling test above proves the discriminator only with distinct payloads; this is the
    byte-identical-payload shape itself: TWO EMPTY payloads, ONE execution id, for_failure 1 then
    0. Base (a2f74a4c7f) keyed the id on [source_home, job, run, target] only → one digest for
    both legs → the result leg replays/quashes the diagnostic leg's admission instead of landing.
    Fixed code must admit both, under DISTINCT ids, with nothing parked or quarantined.
    """
    job = _job(seq="exec-empty-pair")
    assert delivery._deliver_result(job, "", for_failure=True) is None
    first = _key(job)
    assert delivery._deliver_result(job, "", for_failure=False) is None
    second = _key(job)

    assert first != second, f"both empty-payload legs derived one id {first}"
    admitted = _state(home)["admissions"]
    assert sorted(admitted) == sorted({first, second}), admitted
    assert sorted(r["notification_category"] for r in admitted.values()) == [
        "diagnostic", "result"]
    assert all(r["message"].endswith("\n\n") or not r["message"].split("\n\n", 1)[-1]
               for r in admitted.values()), admitted
    assert _quarantine(home) == [] and _pending(home) == []


def test_authority_side_payload_conflict_quarantines_the_new_payload(home):
    """If the authority already pinned this id to another payload, the new one is held, not lost."""
    from cron.bot_chat_legacy import drain_quarantined

    job = _job()
    assert delivery._deliver_result(job, "first payload") is None
    spent = _key(job)
    # Force the collision on the wire: the id exists, and the payload bound to it differs.
    _state(home)["admissions"][spent]["message"] = "a payload admitted by someone else"

    outcome = delivery._deliver_result(job, "first payload")
    assert outcome is None, outcome  # held for its replay, not booked failed
    record = _records(_quarantine(home))[0]
    assert record["reason"] == "payload_conflict" and record["replay"] is True
    assert job["_bot_chat_delivery_receipts"]["bot-chat:(own)"]["status"] == "quarantined"

    drain_quarantined()
    held = _state(home)["admissions"]
    assert any("first payload" in r["message"] for k, r in held.items() if k != spent), held


# --------------------------------------------------------------------------- #
# Queue pressure (measured 28/32 queued on bot-chat:pve) and restart survival.
# --------------------------------------------------------------------------- #

def test_delivery_at_the_admission_cap_parks_and_survives_a_restart(home):
    """A chat near ADMISSION_QUEUE_MAX parks (never drops) and its park outlives the process."""
    from persistence.authority.vocabulary import ADMISSION_QUEUE_MAX

    assert ADMISSION_QUEUE_MAX == 32
    # 28 receipts already queued in the target chat (the measured pve backlog).
    for n in range(28):
        ident = f"{0xba0000 + n:064x}"
        _state(home)["backlog"].append(ident)
        _state(home)["admissions"][ident] = {
            "status": "queued", "message": f"backlog {n}", "delivery_id": ident,
            "notification_category": "result"}

    _refuse(home, "queue_full")
    job = _job(seq="pressure")
    outcome = delivery._deliver_result(job, "pve alert under pressure")
    assert _pending(home), outcome
    assert outcome is None, outcome  # parked, never booked failed
    assert job["_bot_chat_delivery_receipts"]["bot-chat:(own)"]["status"] == "queued"

    # A restart drops this process's in-memory view; only the parked file survives.
    importlib.reload(importlib.import_module("cron.bot_chat_legacy"))
    _refuse(home, None)
    from cron.bot_chat_legacy import drain_legacy_pending as drain_after_restart
    drain_after_restart()

    admitted = _admitted(home)
    assert len(admitted) == 1, _state(home)["calls"]
    assert _records(_pending(home))[0]["status"] == "transferred"
    assert "pve alert under pressure" in _state(home)["admissions"][admitted[0][0]]["message"]
    # Parking never evicts the backlog that was already in the chat.
    assert all(k in _state(home)["admissions"] for k in _state(home)["backlog"])


# --------------------------------------------------------------------------- #
# Defect 3 — a create refused by the scheduler must be queued-or-receipted, never lost.
# --------------------------------------------------------------------------- #

@pytest.fixture
def store(tmp_path, monkeypatch):
    """A real cron store (jobs.json) with a controllable scheduler provider."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "cron").mkdir(exist_ok=True)
    return tmp_path


def test_refused_registration_keeps_the_job_and_receipts_a_quarantine(store, monkeypatch):
    """Negative proof: the create is never silently dropped when registration is refused."""
    from cron.jobs import get_job, load_jobs
    from cron.scheduler import (CronSchedulerRegistrationError,
                                create_job_with_scheduler_registration,
                                retry_quarantined_registrations)

    attempts: list[str] = []

    class Refusing:
        def register_job(self, job):
            attempts.append(job["id"])
            raise AuthorityRefusal("queue_full")

    monkeypatch.setattr("cron.scheduler_provider.resolve_cron_scheduler", lambda: Refusing())
    with pytest.raises(CronSchedulerRegistrationError) as exc:
        create_job_with_scheduler_registration(prompt="verify", schedule="2027-01-01T09:15:00",
                                               name="verify-0915", deliver="origin")

    detail = exc.value.to_dict()
    assert detail["job_saved"] is True and detail["scheduler_registered"] is False
    assert detail["scheduler_registration"] == "quarantined"

    # The job EXISTS in the store, and it carries an explicit durable state, not just an error.
    stored = load_jobs()
    assert len(stored) == 1, stored
    marker = get_job(stored[0]["id"])["scheduler_registration"]
    assert marker["state"] == "quarantined"
    assert marker["reason"] == "queue_full" and marker["replayed"] is False
    assert len(attempts) == 1

    # The provider clears: exactly ONE automatic replay registers it, once, and books the result.
    registered: list[str] = []

    class Clearing:
        def register_job(self, job):
            registered.append(job["id"])

    monkeypatch.setattr("cron.scheduler_provider.resolve_cron_scheduler", lambda: Clearing())
    assert retry_quarantined_registrations() == 1
    assert retry_quarantined_registrations() == 0
    assert len(registered) == 1
    assert get_job(stored[0]["id"])["scheduler_registration"]["state"] == "registered"


def test_second_refused_registration_stays_quarantined_once(store, monkeypatch):
    """The replay is spent even when it fails again: no unbounded re-registration loop."""
    from cron.jobs import get_job, load_jobs
    from cron.scheduler import (CronSchedulerRegistrationError,
                                create_job_with_scheduler_registration,
                                retry_quarantined_registrations)

    calls: list[str] = []

    class AlwaysRefusing:
        def register_job(self, job):
            calls.append(job["id"])
            raise AuthorityRefusal("queue_full")

    monkeypatch.setattr("cron.scheduler_provider.resolve_cron_scheduler", lambda: AlwaysRefusing())
    with pytest.raises(CronSchedulerRegistrationError):
        create_job_with_scheduler_registration(prompt="verify", schedule="2027-01-01T09:44:00",
                                               name="verify-0944", deliver="origin")
    job_id = load_jobs()[0]["id"]
    assert len(calls) == 1

    for _ in range(3):
        retry_quarantined_registrations()
    assert len(calls) == 2, calls  # the create + exactly one ticker replay
    marker = get_job(job_id)["scheduler_registration"]
    assert marker["state"] == "quarantined" and marker["replayed"] is True
    assert marker["attempts"] == 2
    assert "queue_full" in (str(marker["reason"]) + str(marker["last_error"]))
