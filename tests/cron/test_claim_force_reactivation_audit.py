"""Force-reactivation attribution on the store-level fire claim.

2026-12-15 pause-disarm specimen (00:30:18 ``cron pause``, force fire 00:56:19, enabled=true by
03:09 with no resume command in any log): a ``force`` claim cleared a user pause silently, so no
artifact named who reactivated the job. Two behaviours are pinned here:

* every force-reactivation of a paused/disabled job leaves an INFO audit line naming the
  dispatching ``caller`` and the state it cleared;
* the catch-up / misfire-backstop / redelivery lanes, which claim WITHOUT force, must leave a
  paused job paused — an automated lane may not resume a human pause.
"""

import logging

import pytest


@pytest.fixture
def temp_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME so jobs.json doesn't touch the real store."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    yield tmp_path


def _paused_job(name):
    from cron.jobs import create_job, pause_job

    job = create_job(prompt="x", schedule="every 5m", name=name)
    pause_job(job["id"], reason="user pause")
    return job["id"]


def _audit_lines(caplog):
    return [r.getMessage() for r in caplog.records if "force-reactivated" in r.getMessage()]


def test_force_claim_of_a_paused_job_names_its_caller(temp_home, caplog):
    """A human force fire that resumes a paused job must say who did it and what it cleared."""
    from cron.jobs import claim_job_for_fire, get_job

    jid = _paused_job("force-audit-caller")
    with caplog.at_level(logging.INFO, logger="cron.jobs"):
        assert claim_job_for_fire(jid, force=True, caller="dashboard_trigger") is True

    job = get_job(jid)
    assert job is not None
    assert job["enabled"] is True and job["state"] == "scheduled" and job["paused_at"] is None

    lines = _audit_lines(caplog)
    assert len(lines) == 1, f"expected exactly one audit line, got {lines!r}\n{caplog.text}"
    for needle in (jid, "dashboard_trigger", "user pause"):
        assert needle in lines[0], f"audit line missing {needle!r}: {lines[0]!r}"


def test_force_claim_without_a_caller_is_labelled_unlabeled(temp_home, caplog):
    """A silent caller must be recorded as silent, not omitted (the original specimen's defect)."""
    from cron.jobs import claim_job_for_fire

    jid = _paused_job("force-audit-unlabeled")
    with caplog.at_level(logging.INFO, logger="cron.jobs"):
        assert claim_job_for_fire(jid, force=True) is True

    lines = _audit_lines(caplog)
    assert len(lines) == 1, f"expected one audit line, got {lines!r}\n{caplog.text}"
    assert "unlabeled" in lines[0], lines[0]


def test_non_force_claim_leaves_a_paused_job_paused(temp_home, caplog):
    """Catch-up / backstop / redelivery claims never clear a human pause, and log no flip."""
    from cron.jobs import claim_job_for_fire, get_job

    jid = _paused_job("force-audit-no-force")
    with caplog.at_level(logging.INFO, logger="cron.jobs"):
        assert claim_job_for_fire(jid) is False

    job = get_job(jid)
    assert job is not None
    assert job["enabled"] is False and job["state"] == "paused"
    assert job["paused_reason"] == "user pause"
    assert _audit_lines(caplog) == []


def test_inherited_fire_due_drives_a_claim_fire_that_predates_caller():
    """A provider overriding only ``claim_fire`` with the older signature still fires unlabelled."""
    from cron.scheduler_provider import CronScheduler

    claims = []

    class OlderClaim(CronScheduler):
        @property
        def name(self):
            return "older"

        def start(self, stop_event, **kw):
            pass

        def claim_fire(  # ty: ignore[incompatible-method-override]  # the older signature is the case under test
            self, job_id, *, force=False, manual=False, occurrence=None,
        ):
            claims.append((job_id, force, manual))

    assert OlderClaim().fire_due("j1", force=True, caller="dashboard-run-now") is False
    assert OlderClaim().fire_due("j2", manual=True) is False
    assert claims == [("j1", True, False), ("j2", False, True)]


def test_force_claim_of_an_already_runnable_job_logs_no_reactivation(temp_home, caplog):
    """The audit line means a pause was cleared; a plain force fire must not claim one."""
    from cron.jobs import claim_job_for_fire, create_job

    jid = create_job(prompt="x", schedule="every 5m", name="force-audit-live")["id"]
    with caplog.at_level(logging.INFO, logger="cron.jobs"):
        assert claim_job_for_fire(jid, force=True, caller="dashboard_trigger") is True

    assert _audit_lines(caplog) == [], caplog.text
