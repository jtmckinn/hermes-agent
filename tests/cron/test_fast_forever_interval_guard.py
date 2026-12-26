"""The self-amplifying create class is machine-refused at the shared chokepoint.

Measured defect (t_60d9ceff closeout, 2026-12-18, job 368f3ce40154): an ``every 1m``
cron job created WITHOUT ``repeat.times`` fed a saturated Bot Chat FIFO — each slow
run queued another occurrence behind itself and nothing retired. A prose convention
could be re-created by any lane, so create AND edit refuse the class (t_2c3f46a3
leg a). A finite repeat, or every 2m or slower, keeps the ordinary monitor lane.
"""
from __future__ import annotations

import pytest

from cron import jobs


@pytest.fixture(autouse=True)
def cron_store(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    with jobs.use_cron_store(tmp_path / "cron"):
        yield tmp_path / "cron"


def test_every_1m_without_repeat_is_refused_at_create():
    with pytest.raises(ValueError, match="no repeat budget"):
        jobs.create_job(prompt="probe", schedule="every 1m", deliver="local")
    assert jobs.load_jobs() == [], "a refused create must store nothing"


def test_sub_minute_style_every_1m_spelled_bare_1m_is_refused_too():
    with pytest.raises(ValueError, match="every 1m interval"):
        jobs.create_job(prompt="probe", schedule="1m", deliver="local")


def test_every_1m_with_a_finite_repeat_is_accepted_and_persisted():
    job = jobs.create_job(prompt="bounded", schedule="every 1m", repeat=5, deliver="local")
    stored = next(row for row in jobs.load_jobs() if row["id"] == job["id"])
    assert stored["repeat"]["times"] == 5


def test_explicit_forever_word_counts_as_no_budget_and_is_refused():
    with pytest.raises(ValueError, match="no repeat budget"):
        jobs.create_job(prompt="probe", schedule="every 1m", repeat="forever", deliver="local")


def test_the_ordinary_monitor_lane_is_untouched():
    forever = jobs.create_job(prompt="watch", schedule="every 5m", deliver="local")
    assert forever["repeat"]["times"] is None
    two = jobs.create_job(prompt="beat", schedule="every 2m", deliver="local")
    assert two["repeat"]["times"] is None
    # Cron-kind schedules are outside this ask's class (unit-level: same one-minute
    # cadence, no refusal) — the guard only knows parsed interval records.
    jobs._reject_fast_forever_interval({"kind": "cron", "expr": "* * * * *"}, None)


def test_edit_paths_refuse_the_class_only_when_schedule_or_repeat_is_touched():
    legacy = jobs.create_job(prompt="legacy", schedule="every 1m", repeat=9, deliver="local")
    stored = jobs.load_jobs()
    row = next(r for r in stored if r["id"] == legacy["id"])
    row["repeat"] = {"times": None, "completed": 3}  # the stored shape of the legacy class
    jobs.save_jobs(stored)

    # A lifecycle/name edit on a legacy member still works (scoped to changed fields).
    jobs.update_job(legacy["id"], {"name": "renamed"})
    # Giving it the missing budget is always allowed.
    jobs.update_job(legacy["id"], {"repeat": 10})
    # Re-writing the fast schedule with no repeat in the update re-enters the class: refused.
    with pytest.raises(ValueError, match="update of every 1m"):
        jobs.update_job(legacy["id"], {"schedule": "every 1m", "repeat": "forever"})
    # A once-job flipped into a fast forever interval (derived forever) is refused the same way.
    once = jobs.create_job(prompt="once", schedule="in 10 minutes", deliver="local")
    with pytest.raises(ValueError, match="update of every 1m"):
        jobs.update_job(once["id"], {"schedule": "every 1m"})
