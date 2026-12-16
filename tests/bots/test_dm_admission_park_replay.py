"""Unadmitted A2A sends park-and-replay exactly once on drain (t_a6eb07fa addendum).

Live specimens (receipts 787b42a99654…, 7decf096705e…, class 6c42f1cdd82b): three operator
sends to ``bot-chat:pve`` in ~40 min all came back ``ambiguous``/``queue_full`` with
admitted!=True. The ``Do not resend`` contract then stranded them — owner coordination with
no delivery guarantee. Such a send is now parked in the quarantine lane the cron alerts use:
a refusal that admits nothing (queue_full, admission_conflict, …) gets exactly ONE verbatim
replay under a fresh id when the lane drains, with the original sender identity attached; a
reason that cannot exclude admission (admission_started, transport loss) is parked as
terminal evidence and never replayed, but is never silently lost either.
"""
import json
from pathlib import Path

from bots import dm_delivery as dm
from bots import live_delivery as live
from cron import bot_chat_legacy as parking
from hermes_cli.gateway_client import GatewayRPCError

_AUTHOR = {"id": "agent:default", "name": "default", "bot": "default"}


def _owner(home):
    return dict(profile_home=str(Path(home).resolve()), session_id="local-bot",
                lease_id="authority-1", live_session_id="local-bot")


def _notify_send(monkeypatch, tmp_path, authority, *, text="coordinator note", author=None):
    """One notify-only ``message_agent``-shaped send whose admission dial is ``authority``.

    Returns ``(outcome, dm_file)``; the quarantine lane is the sandboxed test HERMES_HOME's,
    exactly where the parked record must land.
    """
    dm_files = []
    real_write = dm._write_dm_file

    def spy(content):
        path = real_write(content)
        dm_files.append(path)
        return path

    monkeypatch.setattr(dm, "_write_dm_file", spy)
    monkeypatch.setattr(live, "find_canonical_live_owner", lambda home: _owner(tmp_path))
    monkeypatch.setattr(live, "authority_delivery", authority)
    outcome = json.loads(dm._start_delivery(
        ["hermes", "-p", "pve"], text, "@pve",
        stdin_file=False, task_id=None, agent=None, profile_home=tmp_path,
        wake="none", author=author))
    return outcome, Path(dm_files[0])


def test_queue_full_send_parks_for_one_replay(tmp_path, monkeypatch):
    """The exact live shape of receipts 787b42a99654/7decf096705e: a notify-only send refused
    ``queue_full`` must not just hear 'not sent, maybe resend someday' — the replay promise is
    part of the answer, and it must forbid a resend (resend-under-old-id + fresh-id replay
    would deliver twice)."""
    def refused(home, params):
        raise GatewayRPCError("queue_full")

    outcome, dm_file = _notify_send(monkeypatch, tmp_path, refused, author=_AUTHOR)

    assert outcome["reason"] == "queue_full"
    assert outcome["admission_parked"] == {"reason": "queue_full", "replay": "scheduled_once"}
    assert "automatic replay" in outcome["error"]
    assert "safe to resend" not in outcome["error"]
    assert "do not resend" in outcome["error"]
    assert not dm_file.exists() and not Path(str(dm_file) + ".live.json").exists()

    records = parking.list_quarantined()
    assert len(records) == 1
    record = records[0]
    assert record["replay"] is True and record["raw"] is True
    assert record["reason"] == "queue_full"
    assert record["content"] == "coordinator note"
    assert record["author"] == _AUTHOR


def test_parked_a2a_send_replays_verbatim_exactly_once(tmp_path, monkeypatch):
    """On drain the parked note is admitted ONCE, under a fresh stable id, with the payload
    verbatim (no cron wrapper) and the original sender identity; a second drain adds nothing."""
    def refused(home, params):
        raise GatewayRPCError("queue_full")

    _notify_send(monkeypatch, tmp_path, refused, author=_AUTHOR)
    (tmp_path / "state.db").touch()
    record = parking.list_quarantined()[0]

    admitted = []

    def admit(home, owner, message, *, delivery_id, author=None, notification_category=None):
        admitted.append(dict(message=message, delivery_id=delivery_id, author=author))
        return {"status": "queued", "delivery_id": delivery_id}

    monkeypatch.setattr(live, "find_canonical_live_owner", lambda home: _owner(tmp_path))
    monkeypatch.setattr(live, "deliver_to_live_owner", admit)
    parking.drain_quarantined()
    parking.drain_quarantined()

    assert len(admitted) == 1
    replay = admitted[0]
    assert replay["message"] == "coordinator note"
    assert replay["author"] == _AUTHOR
    assert replay["delivery_id"] == parking.replay_id(record["id"])
    assert parking.list_quarantined()[0]["status"] == "transferred"


def test_replay_refused_busy_hands_off_to_the_bounded_lane_keeping_raw(tmp_path, monkeypatch):
    """A drain replay met by another queue_full is not a lost alert: it hands off to the
    pending lane under the replay id, still raw and still authored, which delivers it verbatim
    when the queue drains."""
    def refused(home, params):
        raise GatewayRPCError("queue_full")

    _notify_send(monkeypatch, tmp_path, refused, author=_AUTHOR)
    (tmp_path / "state.db").touch()

    class _StillFull:
        def __init__(self):
            self.calls = 0

        def __call__(self, home, owner, message, **kw):
            self.calls += 1
            raise GatewayRPCError("queue_full")

    busy = _StillFull()
    monkeypatch.setattr(live, "find_canonical_live_owner", lambda home: _owner(tmp_path))
    monkeypatch.setattr(live, "deliver_to_live_owner", busy)
    parking.drain_quarantined()
    assert busy.calls == 1
    handed = parking.list_quarantined()[0]
    assert handed["status"] == "handed_off" and "parked for a bounded retry" in handed["error"]

    delivered = []

    def admit(home, owner, message, *, delivery_id, author=None, notification_category=None):
        delivered.append(dict(message=message, delivery_id=delivery_id, author=author))
        return {"status": "queued", "delivery_id": delivery_id}

    monkeypatch.setattr(live, "deliver_to_live_owner", admit)
    parking.drain_legacy_pending()

    assert delivered == [{"message": "coordinator note",
                          "delivery_id": handed["replay_id"], "author": _AUTHOR}]


def test_admission_started_refusal_parks_as_evidence_only(tmp_path, monkeypatch):
    """``admission_started`` cannot exclude a wake (it is not a definite-no-send refusal, so the
    send stays ``ambiguous`` per the core rule), but the payload stays visible evidence with
    replay=False instead of vanishing with the old unlink-everything no-send path."""
    def refused(home, params):
        raise GatewayRPCError("admission_started")

    outcome, _ = _notify_send(monkeypatch, tmp_path, refused)

    assert outcome["status"] == "ambiguous"
    assert outcome["admission_parked"] == {"reason": "admission_started", "replay": "evidence_only"}
    record = parking.list_quarantined()[0]
    assert record["replay"] is False

    admitted = []
    monkeypatch.setattr(live, "deliver_to_live_owner",
                        lambda *a, **k: admitted.append(a) or {"status": "queued"})
    parking.drain_quarantined()
    assert admitted == []


def test_transport_loss_parks_as_evidence_only(tmp_path, monkeypatch):
    """A lost transport frame after the dial proves nothing about admission: the old contract
    (ambiguous, pins retained) stands, plus a never-replayed evidence record so the send is
    discoverable instead of silently stranded."""
    def broke(home, params):
        raise RuntimeError("socket died mid-frame")

    outcome, dm_file = _notify_send(monkeypatch, tmp_path, broke)

    assert outcome["status"] == "ambiguous"
    assert "Do not resend" in outcome["error"]
    assert outcome["admission_parked"] == {"reason": "admission_uncertain", "replay": "evidence_only"}
    record = parking.list_quarantined()[0]
    assert record["replay"] is False and record["raw"] is True
    assert dm_file.exists() and Path(str(dm_file) + ".live.json").exists()
    dm._unlink_dm_file(str(dm_file) + ".live.json")
    dm._unlink_dm_file(str(dm_file))
