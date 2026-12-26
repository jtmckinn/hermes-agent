"""Volatile-id coalescing of cron failure pings (t_a6eb07fa producer leg).

Failure mode this pins (fleet evidence, 2026-12-16/17): one broken upstream produced ~124 owner
alerts in a day for a handful of jobs. The alert-once incident gate keys on the *error text*, so a
failure whose message carries a per-run identifier — ``ISS-2026-00010`` then ``ISS-2026-00011``,
PVE task ``130091474``, an admission uuid — minted a NEW incident every run. The gate never
engaged, and each ping rendered ``failure_streak + 1``, a number that can only ever grow, on a
target FIFO that was already saturated by its own alerts.

The fix masks volatile identifiers before the incident key is derived (``cron.scheduler.
_stable_failure_fingerprint``). These tests pin both halves of the contract: identical classes
coalesce, and a real change still speaks up.
"""

from __future__ import annotations

import sys
from datetime import timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from cron import incidents
import cron.jobs as cron_jobs
import cron.scheduler as sched
from hermes_time import now as _hermes_now


def _point_db(monkeypatch, tmp_path):
    monkeypatch.setattr(incidents, "EXECUTIONS_FILE", tmp_path / "cron" / "executions.db")
    return incidents


def _job(**overrides):
    job = {
        "id": "streak-coalescing-test",
        "name": "streak coalescing test",
        "prompt": "hello",
        "enabled": True,
        "state": "scheduled",
        "schedule": {"kind": "interval", "minutes": 5, "display": "every 5m"},
        "deliver": "slack:alerts",
        "model": "test-model",
        "provider": None,
        "provider_snapshot": "openrouter",
        "base_url": None,
    }
    job.update(overrides)
    return job


def _tick_failing(job, tmp_path, deliveries, error, *, settle=True):
    """One failing run through the real scheduler; ``settle`` mimics the durable queue's drain
    marking the incident ``alerted`` after the ping left the process.

    The job is re-read from the store first, exactly as the ticker does, so the rendered failure
    streak reflects the runs that already happened instead of the caller's stale copy.
    """
    (tmp_path / "config.yaml").write_text(
        "platforms:\n  slack:\n    enabled: true\n    token: xoxb-test\n"
    )

    def fake_deliver(execution_id, jb, content, **kwargs):
        deliveries.append(content)
        if settle and kwargs.get("for_failure"):
            sched._mark_incident_alerted(jb.get("_failure_incident_id"))
        return {"status": "pending"}

    with cron_jobs.use_cron_store(tmp_path), \
         patch("cron.scheduler._hermes_home", tmp_path), \
         patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
         patch("hermes_cli.env_loader.load_hermes_dotenv"), \
         patch("hermes_cli.env_loader.reset_secret_source_cache"), \
         patch("tools.mcp.manager.discover_mcp_tools", return_value=[]), \
         patch("hermes_cli.runtime_provider.resolve_runtime_provider",
               return_value={
                   "api_key": "test-key",
                   "base_url": "https://example.invalid/v1",
                   "provider": "openrouter",
                   "api_mode": "chat_completions",
               }), \
         patch("cron.delivery_queue.enqueue", side_effect=fake_deliver), \
         patch("run_agent.AIAgent") as mock_agent_cls:
        mock_agent = MagicMock()
        mock_agent.run_conversation.side_effect = RuntimeError(error)
        mock_agent_cls.return_value = mock_agent
        current = next(
            (j for j in cron_jobs.load_jobs() if j["id"] == job["id"]), dict(job))
        sched.run_one_job(current)
    return deliveries


def _stored_job(job_id):
    return next(j for j in cron_jobs.load_jobs() if j["id"] == job_id)


# ── unit: what is volatile, what is meaning ────────────────────────────────


def test_fingerprint_masks_volatile_ids_only():
    fp = sched._stable_failure_fingerprint
    # Ticket/task ids coalesce; the letter prefix (the source system) survives.
    assert fp("ISS-2026-00010 sync failed") == fp("ISS-2026-00099 sync failed")
    assert fp("task 130091474 failed") == fp("task 130099999 failed")
    # Short numbers are meaning, not noise: a 401 is not a 429, 3 attempts is not 9.
    assert fp("HTTP 401 from upstream") != fp("HTTP 429 from upstream")
    assert fp("failed after 3 attempts") != fp("failed after 9 attempts")
    # A different target host is a different failure.
    assert fp("connection to 10.0.0.7 refused") != fp("connection to 10.1.2.9 refused")
    # Opaque ids (uuid / long hex) never carry meaning across runs.
    assert (fp("admission 59398f7e202f42f096e74daafc61bc9a lost")
            == fp("admission 11111111111142f096e74daafc61dead lost"))
    assert (fp("leg 223c01c4-d843-44a2-b0c6-40404a87af8f cancelled")
            == fp("leg 0000deed-0000-44a2-b0c6-40404a87beef cancelled"))
    # Same source system, different letter shape = different failure.
    assert fp("ISS-2026-00010 sync failed") != fp("WO-2026-00010 sync failed")
    assert fp("") == ""


# ── the reported case: volatile id per run must not re-ping ────────────────


def test_volatile_id_repeats_coalesce_to_one_ping(monkeypatch, tmp_path, cron_owner):
    inc = _point_db(monkeypatch, tmp_path)
    deliveries = []
    job = _job()
    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([job])
        for seq in (10, 11, 12):
            _tick_failing(job, tmp_path, deliveries,
                          f"ISS-2026-000{seq} feedback relay rejected the payload")
        assert len(deliveries) == 1, (
            f"a per-run identifier must not mint a new incident per run: {deliveries}")
        rows = inc.list_incidents()
        assert len(rows) == 1 and rows[0]["state"] == "alerted"
        # The delivered ping keeps the REAL identifier — masking is for the key, not the message.
        assert "ISS-2026-00010" in deliveries[0]
        # Durable record survives the withheld runs.
        stored = _stored_job(job["id"])
        assert stored["last_status"] == "error"
        assert int(stored.get("failure_streak") or 0) == 3


# ── coalescing must not swallow a real change ─────────────────────────────


def test_different_failure_alerets_through_an_alerted_class(monkeypatch, tmp_path, cron_owner):
    inc = _point_db(monkeypatch, tmp_path)
    deliveries = []
    job = _job()
    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([job])
        _tick_failing(job, tmp_path, deliveries, "ISS-2026-00010 relay rejected the payload")
        _tick_failing(job, tmp_path, deliveries, "Gateway timed out after 30m contacting the model")
        _tick_failing(job, tmp_path, deliveries, "connection to 10.1.2.9 refused")
        assert len(deliveries) == 3, "a genuinely new failure class must still speak up"
        assert len(inc.list_incidents()) == 3


def test_same_class_different_host_stays_distinct(monkeypatch, tmp_path, cron_owner):
    inc = _point_db(monkeypatch, tmp_path)
    deliveries = []
    job = _job()
    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([job])
        _tick_failing(job, tmp_path, deliveries, "connection to 10.0.0.7 refused")
        _tick_failing(job, tmp_path, deliveries, "connection to 10.1.2.9 refused")
        assert len(deliveries) == 2
        assert len(inc.list_incidents()) == 2


# ── the retained semantics ────────────────────────────────────────────────


def test_streak_count_survives_coalescing_and_reminder_renders_it(monkeypatch, tmp_path, cron_owner):
    """Coalescing suppresses pings, never the durable count: the streak keeps growing and the
    first ping after the cooldown renders the true number."""
    _point_db(monkeypatch, tmp_path)
    deliveries = []
    job = _job()
    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([job])
        for seq in (1, 2, 3):
            _tick_failing(job, tmp_path, deliveries, f"ISS-2026-000{seq} relay down")
        assert len(deliveries) == 1
        with incidents._transaction() as conn:
            conn.execute("UPDATE cron_incidents SET alerted_at=?",
                         ((_hermes_now() - timedelta(hours=7)).isoformat(),))
        _tick_failing(job, tmp_path, deliveries, "ISS-2026-00004 relay down")
        assert len(deliveries) == 2, "one reminder after the cooldown, not one per run"
        assert "failed 4 runs in a row" in deliveries[1], deliveries[1]


def test_recovery_resolves_the_coalesced_incident(monkeypatch, tmp_path, cron_owner):
    inc = _point_db(monkeypatch, tmp_path)
    deliveries = []
    job = _job()
    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([job])
        _tick_failing(job, tmp_path, deliveries, "ISS-2026-00010 relay down")
        _tick_failing(job, tmp_path, deliveries, "ISS-2026-00011 relay down")
        assert len(deliveries) == 1
        sched._resolve_incidents_for_recovered_job(job)
        assert inc.count_incidents("resolved") == 1
        # Re-armed: the same class alerts again immediately after a green run.
        _tick_failing(job, tmp_path, deliveries, "ISS-2026-00012 relay down")
        assert len(deliveries) == 2


def test_opaque_id_repeats_coalesce(monkeypatch, tmp_path, cron_owner):
    inc = _point_db(monkeypatch, tmp_path)
    deliveries = []
    job = _job()
    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([job])
        _tick_failing(job, tmp_path, deliveries,
                      "Live delivery admission could not be confirmed: "
                      "59398f7e202f42f096e74daafc61bc9a")
        _tick_failing(job, tmp_path, deliveries,
                      "Live delivery admission could not be confirmed: "
                      "11e0e8f7bc3046561ee7168a88898cd7")
        assert len(deliveries) == 1
        assert len(inc.list_incidents()) == 1


def test_empty_error_still_records_without_crashing(monkeypatch, tmp_path, cron_owner):
    inc = _point_db(monkeypatch, tmp_path)
    deliveries = []
    job = _job()
    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([job])
        _tick_failing(job, tmp_path, deliveries, "")
        assert len(inc.list_incidents()) == 1


def test_coalesced_incident_row_keeps_the_verbatim_error(monkeypatch, tmp_path, cron_owner):
    """Coalescing suppresses pings, it never rewrites evidence.

    The incident row an operator opens must carry the RAW error with the real identifier — not
    the masked fingerprint. A first cut of this fix passed the fingerprint as the ``error``
    argument to ``upsert_incident``, and the ledger row silently arrived masked/lowercased;
    three unrelated ledger-pinning tests (test_run_one_job verbatim + incident-type,
    test_restart_safe_worker) caught it in the parity census. This pins the contract at the
    coalescing lane itself: identity via ``error_key``, evidence verbatim in the row."""
    inc = _point_db(monkeypatch, tmp_path)
    deliveries = []
    job = _job()
    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([job])
        for seq in (10, 11):
            _tick_failing(job, tmp_path, deliveries,
                          f"ISS-2026-000{seq} Relay REJECTED the payload")
        assert len(deliveries) == 1
        rows = inc.list_incidents()
        assert len(rows) == 1
        # The row refreshes with the LATEST RAW error: real id, original case, nothing masked.
        assert "ISS-2026-00011" in rows[0]["error"], rows[0]["error"]
        assert "Relay REJECTED" in rows[0]["error"], "case must survive — raw text, not the fingerprint"
        assert "ISS-#" not in rows[0]["error"] and "<id>" not in rows[0]["error"]
