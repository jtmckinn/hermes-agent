"""One dead execution, one failure notice.

A restart-safe worker dies during a gateway restart: the waiter's
``record_unknown_worker_outcome`` delivers the failure notice and books the job run
while the ledger row stays ``unknown``. After the restart, ``reconcile_pending`` finds
that fire's admission and the new owner's receipt says the turn was interrupted. The
receipt must settle the row and lift the pause WITHOUT a second failure notice or a
second failure-streak count (cron 8cc7ecede424, 2026-12-18 07:55 + 08:00:45).
A successful receipt still delivers: it is the run's real result, not a repeat notice.
"""
from contextlib import asynccontextmanager
import json

import pytest

from cron import executions, jobs, scheduler, scheduler_authority
from hermes_cli import gateway_client


def _peer(monkeypatch, result):
    class Peer:
        async def rpc(self, method, **params):
            return {'status': 'terminal', 'job': jobs.get_job(params['job_id']), 'result': result}

    @asynccontextmanager
    async def connected():
        yield Peer()
    monkeypatch.setattr(gateway_client, 'connect_gateway', connected)


def _notified_unknown_fire(monkeypatch, tmp_path, sent):
    from cron.scheduler_worker_failure import record_unknown_worker_outcome
    monkeypatch.setattr(scheduler, '_deliver_crash_failure',
                        lambda job, err, **k: (sent.append(('crash', err)), (None, 'delivered'))[1])
    monkeypatch.setattr(scheduler, '_deliver_result',
                        lambda *a, **k: sent.append(('result', None)))
    from cron import delivery_queue
    monkeypatch.setattr(delivery_queue, 'enqueue', lambda eid, job, content, for_failure=False: (
        sent.append(('queued', content)), {'status': 'queued'})[1])
    job = jobs.create_job(prompt='report', schedule='every 1h', deliver='telegram:123')
    fire = executions.create_execution(job['id'], source='test')['id']
    journal = scheduler_authority.journal_path(job['id'], fire)

    def run_job(job, **kwargs):
        journal.parent.mkdir(parents=True, exist_ok=True)
        journal.write_text(json.dumps({'params': {'job_id': job['id'], 'request_id': fire,
                                                  'extra_prompt': None}, 'receipt': None}))
        raise scheduler_authority.CronExecutionUnknown('Cron execution unverified: Gateway disconnected')
    monkeypatch.setattr(scheduler, 'run_job', run_job)
    # The fire claim is taken before the run and outlives the worker's CronExecutionUnknown.
    claimed = jobs.claim_job_for_fire(job['id'], manual=True, return_job=True)
    assert claimed
    claimed['execution_id'] = fire
    assert scheduler._run_one_job_body(dict(claimed)) is False
    assert executions.get_execution(fire)['status'] == 'unknown'
    assert record_unknown_worker_outcome(claimed, error="worker exited with status 1")
    assert [k for k, _ in sent] == ['crash']
    return job, fire, journal


def test_interrupted_receipt_after_worker_death_notice_is_not_redelivered(tmp_path, monkeypatch):
    sent = []
    with jobs.use_cron_store(tmp_path / 'cron'):
        job, fire, journal = _notified_unknown_fire(monkeypatch, tmp_path, sent)
        streak = jobs.get_job(job['id']).get('failure_streak')
        _peer(monkeypatch, [False, f"# Cron Job: {job['id']} (FAILED)\n\ninterrupted\n", '', 'interrupted'])
        scheduler_authority.reconcile_pending()
        assert [k for k, _ in sent] == ['crash'], sent
        saved = jobs.get_job(job['id'])
        assert saved.get('failure_streak') == streak
        assert (saved['state'], saved['enabled']) == ('scheduled', True)
        assert executions.get_execution(fire)['status'] == 'failed'
        assert not journal.exists()


def test_successful_receipt_after_worker_death_notice_still_delivers(tmp_path, monkeypatch):
    sent = []
    with jobs.use_cron_store(tmp_path / 'cron'):
        job, fire, journal = _notified_unknown_fire(monkeypatch, tmp_path, sent)
        _peer(monkeypatch, [True, '# Cron Job: ok\n\nreal report\n', 'real report', None])
        scheduler_authority.reconcile_pending()
        assert executions.get_execution(fire)['status'] == 'completed'
        assert len(sent) == 2 and sent[0][0] == 'crash', sent
        assert not journal.exists()
