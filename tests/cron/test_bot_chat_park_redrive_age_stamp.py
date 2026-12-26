"""A park/redrive hand-off stamps its age into the admitted envelope; identity digests stay original.

Why (card t_0a2a9f05; evidence t_6529b244 comment 1629): during the 2026-12-14 FIFO saturation one
one-shot announce ("Front change ... in ~1 minute") sat parked and was redriven four times with
byte-identical bodies. Each re-admission minted a fresh receipt file that receipt-watching workers
read as fresh signal — stale claims arriving with fresh-receipt freshness, ~70 min after the swap
had completed. The repair stamps the park age into the admitted envelope HEADER only; the payload
body, the occurrence ledger's digest and the delivery leg's receipt comparison keep the ORIGINAL
envelope, which is exactly what these tests pin:

* the note is header-scoped, round-trips through ``strip_park_note``, and never touches a body
  that merely resembles one;
* a park-lane hand-off of an aged record admits the annotated envelope with a byte-identical body;
* the occurrence ledger's identity comparison still matches an annotated receipt (the redelivery
  settles its occurrence; a lookalike other-payload does not);
* a same-id replay of an admitted-but-uncertain hand-off presents the ADMITTED bytes (door
  per-id idempotency compares message bytes — a drifting note must never turn a replay into an
  ``admission_conflict``);
* a quarantine-lane fresh-id rung admits the annotated envelope too.
"""
import hashlib
import json
import time

import pytest

import bots.live_delivery as mailbox
from cron import scheduler_delivery as delivery
from persistence.core.errors import AuthorityRefusal

ANNOUNCE = "Front change lands in ~1 minute"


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


def _job(seq="run-1"):
    return dict(id="announce", name="gate-rearm-announce", execution_id=seq, deliver="bot-chat")


def _park(home, monkeypatch, *, seq="run-1", content=ANNOUNCE):
    """Deliver once against a busy FIFO so the payload lands in the parking lane; return the path."""
    from hermes_cli.gateway_client import GatewayRPCError

    def refused(home_, owner, message, *, delivery_id, notification_category="result", **kw):
        raise GatewayRPCError("queue_full", code=-32000)

    monkeypatch.setattr(mailbox, "deliver_to_live_owner", refused)
    job = _job(seq)
    assert delivery._deliver_result(job, content) is None
    root = home / "cron" / "bot_chat_pending"
    paths = sorted(root.glob("*.json"))
    assert len(paths) == 1
    return job, paths[0]


def _aging(record_path, minutes=70):
    """Push the park stamp back so the drain hands off a genuinely stale payload."""
    record = json.loads(record_path.read_text())
    record["parked_at"] = time.time_ns() - minutes * 60 * 10 ** 9
    record_path.write_text(json.dumps(record))
    return record


def _capturing_admit(monkeypatch, extra=None):
    admitted = []

    def deliver(home_, owner, message, *, delivery_id, notification_category="result", **kw):
        admitted.append({"delivery_id": delivery_id, "message": message,
                         "notification_category": notification_category})
        receipt = {"status": "queued", "admission_id": f"adm-{len(admitted)}",
                   "message": message, "delivery_id": delivery_id,
                   "notification_category": notification_category}
        receipt.update(extra or {})
        return receipt

    monkeypatch.setattr(mailbox, "deliver_to_live_owner", deliver)
    return admitted


# ---------------------------------------------------------------------------
# Envelope mechanics

def test_age_note_only_for_measured_stale_payloads():
    assert delivery.park_age_note(None) is None      # undated: never dress it in an age
    assert delivery.park_age_note(59.9) is None      # sub-minute: no age to state
    note = delivery.park_age_note(70 * 60 + 5)
    assert note is not None and note.startswith("parked 70m, re-delivered ")


def test_note_roundtrips_and_strip_is_header_scoped():
    job = dict(id="announce", name="gate-rearm-announce", execution_id="run-9")
    base = delivery.bot_chat_message(job, ANNOUNCE)
    noted = delivery.bot_chat_message(job, ANNOUNCE,
                                      park_note="parked 68m, re-delivered 06:22 -0500")
    assert "output (execution run-9) — parked 68m, re-delivered 06:22 -0500 — scheduled job" in noted
    assert noted.endswith("\n\n" + ANNOUNCE)                      # body bytes untouched
    assert delivery.strip_park_note(noted) == base
    assert delivery.strip_park_note(base) == base                 # un-annotated: untouched
    # A BODY that merely resembles a note (below the blank line) is never stripped:
    lookalike = delivery.bot_chat_message(job, "x — parked 5m, re-delivered 01:02 -0500 — scheduled job")
    assert delivery.strip_park_note(lookalike) == lookalike
    # And without an execution stamp the note still round-trips:
    plain = delivery.bot_chat_message({"name": "n"}, ANNOUNCE,
                                      park_note="parked 2m, re-delivered 07:00 -0500")
    assert delivery.strip_park_note(plain) == delivery.bot_chat_message({"name": "n"}, ANNOUNCE)


def test_park_note_and_run_time_share_the_header():
    """Both stamps survive together: the strip restores the run-stamped envelope, and the late note
    still recognises a header that also carries a park age (t_8212cef0)."""
    from datetime import datetime, timedelta

    from gateway.late_report import note_late_report

    ran_at = datetime.fromisoformat("2026-12-23T11:20:23-05:00")
    job = dict(_job(), _report_ran_at=ran_at.isoformat())
    base = delivery.bot_chat_message(job, ANNOUNCE)
    noted = delivery.bot_chat_message(job, ANNOUNCE, park_note="parked 70m, re-delivered 12:30 -0500")
    assert ", run at 2026-12-23T11:20:23-05:00 — parked 70m" in noted
    assert delivery.strip_park_note(noted) == base
    late = note_late_report(noted, "bot:" + "a" * 64, now=ran_at + timedelta(minutes=130))
    assert "2h 10m after the run" in late and late.endswith(ANNOUNCE)


# ---------------------------------------------------------------------------
# The park lane (same delivery id re-admission)

def test_park_handoff_stamps_the_age_into_the_header(home, monkeypatch):
    from cron.bot_chat_legacy import drain_legacy_pending

    job, record_path = _park(home, monkeypatch)
    _aging(record_path)                                           # the swap finished ~1 h ago
    admitted = _capturing_admit(monkeypatch)

    drain_legacy_pending()
    assert len(admitted) == 1
    message = admitted[0]["message"]
    header, _, body = message.partition("\n\n")
    assert "parked 70m, re-delivered" in header                   # stale claims arrive stamped
    assert body == delivery.bot_chat_message(job, ANNOUNCE).partition("\n\n")[2]
    assert body == ANNOUNCE                                        # body bytes untouched
    assert json.loads(record_path.read_text())["status"] == "transferred"


def test_fresh_park_handoff_stays_unannotated(home, monkeypatch):
    """A sub-minute park has no age to state: the envelope stays byte-identical to the leg's."""
    from cron.bot_chat_legacy import drain_legacy_pending

    job, record_path = _park(home, monkeypatch)
    admitted = _capturing_admit(monkeypatch)
    drain_legacy_pending()
    assert len(admitted) == 1
    assert admitted[0]["message"] == delivery.bot_chat_message(job, ANNOUNCE)


def test_undated_record_handoff_carries_no_note(home, monkeypatch):
    from cron.bot_chat_legacy import drain_legacy_pending

    job, record_path = _park(home, monkeypatch)
    record = json.loads(record_path.read_text())
    record["parked_at"] = 12345                                    # retired-counter stamp, not a time
    record_path.write_text(json.dumps(record))
    admitted = _capturing_admit(monkeypatch)
    drain_legacy_pending()
    assert "parked" not in admitted[0]["message"]


def test_uncertain_replay_presents_the_admitted_bytes(home, monkeypatch):
    """The door's per-id idempotency compares BYTES: a replay of an admitted-but-uncertain
    hand-off must offer the admitted message, not the same payload with a drifted age note."""
    job, record_path = _park(home, monkeypatch)
    record = _aging(record_path, minutes=68)
    admitted_once = " — parked 68m, re-delivered 05:51 -0500 — scheduled job"
    admitted_message = delivery.bot_chat_message(job, ANNOUNCE).replace(
        " — scheduled job", admitted_once)
    # The first attempt admitted (receipt exists) then the outcome went uncertain:
    receipt_dir = home / "runtime" / "bot_live_delivery"
    receipt_dir.mkdir(parents=True)
    (receipt_dir / f"{record['id']}.json").write_text(json.dumps(
        {"status": "queued", "admission_id": "adm-1", "delivery_id": record["id"],
         "message": admitted_message}))
    admitted = _capturing_admit(monkeypatch)

    from cron.bot_chat_legacy import drain_legacy_pending
    drain_legacy_pending()
    assert admitted[0]["message"] == admitted_message             # byte-identical replay
    assert "parked 68m" in admitted[0]["message"]                 # the admitted note, not a new age


# ---------------------------------------------------------------------------
# The occurrence ledger: the compared identity stays the ORIGINAL envelope

def test_occurrence_identity_matches_an_annotated_redelivery(home, monkeypatch):
    from cron import bot_chat_occurrences as occ

    job, record_path = _park(home, monkeypatch, seq="run-77")
    rows = occ.records()
    assert len(rows) == 1
    row = rows[0]
    original = delivery.bot_chat_message(json.loads(row["job_json"]), row["content"])
    assert hashlib.sha256(original.encode("utf-8")).hexdigest() == row["message_digest"]

    annotated = delivery.bot_chat_message(job, ANNOUNCE, park_note="parked 70m, re-delivered 06:22 -0500")
    receipt = {"delivery_id": row["delivery_id"], "status": "settled", "message": annotated}
    assert occ._receipt_matches(row, receipt, row["delivery_id"])  # settled redelivery settles
    stranger = dict(receipt, message="totally other payload")
    assert not occ._receipt_matches(row, stranger, row["delivery_id"])


def test_reconcile_settles_occurrence_from_annotated_receipt(home, monkeypatch):
    from cron import bot_chat_occurrences as occ
    from cron.bot_chat_legacy import drain_legacy_pending

    job, record_path = _park(home, monkeypatch, seq="run-88")
    _aging(record_path)
    admitted = _capturing_admit(monkeypatch)
    drain_legacy_pending()
    message = admitted[0]["message"]
    assert "parked 70m" in message
    # The owner settles the admission: the receipt carries the ANNOTATED envelope.
    key = admitted[0]["delivery_id"]
    receipt_dir = home / "runtime" / "bot_live_delivery"
    receipt_dir.mkdir(parents=True, exist_ok=True)
    (receipt_dir / f"{key}.json").write_text(json.dumps(
        {"status": "settled", "admission_id": "adm-1", "delivery_id": key, "message": message}))

    occ.reconcile()
    rows = occ.records()
    assert [r["state"] for r in rows] == ["settled"]


# ---------------------------------------------------------------------------
# The quarantine lane (fresh-id rung)

def test_quarantine_rung_admits_the_annotated_envelope(home, monkeypatch):
    import cron.bot_chat_legacy as legacy
    from cron.bot_chat_legacy import drain_quarantined, quarantine, replay_id

    monkeypatch.setattr(legacy, "REDRIVE_LADDER_SECONDS", (0, 0, 0))
    target = home
    key = "payload-key"
    assert quarantine(key, _job(seq="run-99"), ANNOUNCE, target,
                      for_failure=False, reason="admission_conflict")
    path = home / "cron" / "bot_chat_quarantine" / f"{key}.json"
    _aging(path, minutes=31)
    admitted = _capturing_admit(monkeypatch)

    drain_quarantined()
    assert len(admitted) == 1
    assert admitted[0]["delivery_id"] == replay_id(key, 1)         # fresh-id rung, as designed
    header, _, body = admitted[0]["message"].partition("\n\n")
    assert "parked 31m, re-delivered" in header
    assert body.strip() == ANNOUNCE                                 # payload body byte-identical
