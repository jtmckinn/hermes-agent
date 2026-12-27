"""A past-grace one-shot retire must tell the job's owner (t_9e7ba361).

A one-shot whose run time passed while the scheduler was down (more than
``ONESHOT_GRACE_SECONDS``, catch-up off) is retired by the due scan. The
output-dir diagnostic and the ``missed ×1`` ledger row are the only traces and
neither reaches the job's delivery lane, so a self-rescheduling one-shot chain
stopped silently (agentops 2026-12-20: three days unnoticed).

The retire must therefore queue exactly ONE notice per job id in the durable
delivery queue with failure-lane semantics — routed through ``failure_deliver``
when the job carries one, else ``deliver`` — which the gateway's
``drain_delivery_queue`` housekeeping tick sends. Jobs that are NOT retired
queue nothing.
"""

import json
import sqlite3
from datetime import UTC, datetime, timedelta

import pytest

from cron.jobs import get_due_jobs, load_jobs, save_jobs

FIXED_NOW = datetime(2026, 12, 26, 12, 0, 0, tzinfo=UTC)

RETIRE_NOTICE_SUFFIX = ":oneshot-retired"


@pytest.fixture()
def cron_store(hermes_home, fake_clock):
    """Isolate cron storage via HERMES_HOME and pin the clock."""
    hermes_home.set_timezone("UTC")
    fake_clock.freeze(FIXED_NOW)
    return hermes_home


def _queue_rows():
    # Imported inside the fixture scope: the module reads its queue path from the
    # (then-guarded) real home at import time otherwise.
    from cron.delivery_queue import queue_path

    path = queue_path()
    if not path.exists():
        return []
    with sqlite3.connect(path) as conn:
        return conn.execute(
            "SELECT execution_id, for_failure, status, job_json, content FROM deliveries"
        ).fetchall()


def _oneshot(jid, run_at_dt, *, deliver="local", failure_deliver=None, **extra):
    job = {
        "id": jid,
        "name": jid,
        "prompt": "x",
        "schedule": {"kind": "once", "run_at": run_at_dt.isoformat()},
        "next_run_at": run_at_dt.isoformat(),
        "last_run_at": None,
        "enabled": True,
        "state": "scheduled",
        "repeat": {"times": 1, "completed": 0},
        "deliver": deliver,
        "run_claim": None,
        "fire_claim": None,
    }
    if failure_deliver is not None:
        job["failure_deliver"] = failure_deliver
    job.update(extra)
    return job


class TestRetiredOneshotOwnerNotice:
    def test_past_grace_retire_queues_exactly_one_failure_lane_notice(self, cron_store):
        save_jobs([_oneshot("stale", FIXED_NOW - timedelta(hours=3),
                            deliver="bot-chat:agentops")])

        due = get_due_jobs()

        assert [d["id"] for d in due] == []
        assert [j["id"] for j in load_jobs()] == []  # retired
        rows = _queue_rows()
        assert [r[0] for r in rows] == [f"stale{RETIRE_NOTICE_SUFFIX}"], \
            "retire must queue exactly one notice keyed by the job id"
        _eid, for_failure, status, job_json, content = rows[0]
        assert for_failure == 1, "notice must use failure-lane routing"
        assert status == "pending"
        assert "stale" in content and "retired" in content.lower()

    def test_notice_routes_through_failure_deliver_when_set(self, cron_store):
        from cron.scheduler_delivery import _delivery_lane_value

        save_jobs([_oneshot("laned", FIXED_NOW - timedelta(hours=3),
                            deliver="bot-chat:agentops",
                            failure_deliver="bot-chat:hermes-worker")])
        get_due_jobs()

        rows = _queue_rows()
        assert [r[0] for r in rows] == [f"laned{RETIRE_NOTICE_SUFFIX}"]
        job_snapshot = json.loads(rows[0][3])
        # The gateway drain sends this snapshot with for_failure=True; prove that resolves
        # to the job's failure_deliver, not to deliver (NS-788 lane semantics).
        assert _delivery_lane_value(job_snapshot, for_failure=True) == "bot-chat:hermes-worker"

    def test_one_notice_per_job_id_even_across_repeated_retires(self, cron_store):
        # A persist failure (or a recreated job reusing the id) can retire the same id
        # again; the queue's idempotency key must still yield ONE notice per job id.
        save_jobs([_oneshot("dup", FIXED_NOW - timedelta(hours=3))])
        get_due_jobs()
        save_jobs([_oneshot("dup", FIXED_NOW - timedelta(hours=4))])
        get_due_jobs()

        rows = _queue_rows()
        assert [r[0] for r in rows] == [f"dup{RETIRE_NOTICE_SUFFIX}"]
        assert rows[0][2] == "pending"

    def test_gateway_drain_sends_the_notice_exactly_once(self, cron_store):
        from cron.delivery_queue import drain

        save_jobs([_oneshot("sent", FIXED_NOW - timedelta(hours=3),
                            deliver="bot-chat:agentops")])
        get_due_jobs()

        sends = []
        processed = drain(lambda job, content, for_failure: sends.append(
            (job["id"], content, for_failure)) or None)

        assert processed == 1
        assert len(sends) == 1
        job_id, content, for_failure = sends[0]
        assert job_id == "sent" and for_failure is True
        assert "retired" in content.lower()
        assert [r[2] for r in _queue_rows()] == ["delivered"]
        # A second retire of the same id after the send must not re-notify.
        save_jobs([_oneshot("sent", FIXED_NOW - timedelta(hours=5))])
        get_due_jobs()
        assert drain(lambda job, content, for_failure: sends.append(("again",)) or None) == 0

    def test_non_retired_jobs_queue_nothing(self, cron_store):
        within = _oneshot("recent", FIXED_NOW - timedelta(seconds=60))
        claimed = _oneshot(
            "claimed", FIXED_NOW - timedelta(hours=3), completed=1,
            run_claim={"at": (FIXED_NOW - timedelta(hours=3)).isoformat(), "by": "other"},
        )
        catchup = _oneshot("catcher", FIXED_NOW - timedelta(hours=3), catch_up=True)
        save_jobs([within, claimed, catchup])

        due = get_due_jobs()

        assert sorted(d["id"] for d in due) == ["catcher", "recent"]
        # No job is retired: the claimed one is kept for its in-flight mark_job_run, the
        # other two dispatched normally — none may queue a retire notice.
        assert sorted(j["id"] for j in load_jobs()) == ["catcher", "claimed", "recent"]
        assert _queue_rows() == []

    def test_local_lane_retire_still_queues_but_sends_nothing(self, cron_store):
        # A ``local`` job has no owner lane: the queued notice must settle silently,
        # never as a delivery failure.
        save_jobs([_oneshot("quiet", FIXED_NOW - timedelta(hours=3), deliver="local")])
        get_due_jobs()
        assert [r[0] for r in _queue_rows()] == [f"quiet{RETIRE_NOTICE_SUFFIX}"]

        from cron.scheduler_delivery import _deliver_result

        row = _queue_rows()[0]
        job = json.loads(row[3])
        error = _deliver_result(job, row[4], for_failure=bool(row[1]))
        assert error is None, "no-lane notice must not be recorded as a failure"
