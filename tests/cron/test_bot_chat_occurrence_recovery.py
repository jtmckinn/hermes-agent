"""Failed/held Bot Chat reports recover by occurrence, never by executing the job again."""
import json
import sqlite3

import pytest

from bots import live_delivery as mailbox
from cron import executions, jobs, scheduler
from persistence.core.errors import AuthorityRefusal


def rows(home):
    path = home / 'cron' / 'deliveries.db'
    if not path.exists():
        return []
    with sqlite3.connect(path) as db:
        db.row_factory = sqlite3.Row
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='bot_chat_occurrences'").fetchone():
            return []
        return [dict(r) for r in db.execute('SELECT * FROM bot_chat_occurrences')]


@pytest.fixture
def lane(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.delenv('_HERMES_CRON_EXTERNAL_WORKER', raising=False)
    from gateway.config import GatewayConfig
    monkeypatch.setattr('gateway.config.load_gateway_config', GatewayConfig)
    monkeypatch.setattr(scheduler, 'load_config', dict)
    (tmp_path / 'state.db').touch()
    state = {'refuse': 'admission_conflict', 'receipts': {}, 'sends': [], 'runs': []}

    def run(job, **kwargs):
        state['runs'].append(job['execution_id'])
        return True, 'raw report', 'weekly report', None

    def send(home, owner, message, *, delivery_id, notification_category='result', **kwargs):
        state['sends'].append(delivery_id)
        if state['refuse']:
            raise AuthorityRefusal(state['refuse'])
        receipt = state['receipts'].setdefault(delivery_id, {
            'delivery_id': delivery_id, 'message': message, 'status': 'queued',
            'notification_category': notification_category, 'admission_id': 'a-' + delivery_id,
            'session_id': 'fixture-bot',
        })
        return dict(receipt)

    monkeypatch.setattr(scheduler, 'run_job', run)
    monkeypatch.setattr(mailbox, 'find_canonical_live_owner', lambda home: {'session_id': 'fixture-bot'})
    monkeypatch.setattr(mailbox, 'deliver_to_live_owner', send)
    monkeypatch.setattr(mailbox, 'read_delivery_result', lambda home, key: state['receipts'].get(key))
    return tmp_path, state


def test_conflict_run_has_durable_occurrence_and_settled_writeback(lane):
    home, state = lane
    job = jobs.create_job(prompt='p', schedule='every 1d', deliver='bot-chat')
    scheduler.run_one_job(job)
    assert scheduler.drain_delivery_queue({}, None) == 1
    assert state['sends'], 'fixture must exercise the actual Bot Chat admission seam'
    saved = jobs.get_job(job['id'])
    before_schedule = saved['next_run_at'], saved['repeat']['completed']
    original = executions.latest_execution(job['id'])
    tracked = rows(home)
    assert len(tracked) == 1, 'held report must survive independently of next fire and jobs last-status mirror'
    assert tracked[0]['execution_id'] == original['id']
    from cron.bot_chat_occurrences import reconcile
    from cron.bot_chat_legacy import drain_quarantined
    state['refuse'] = None
    drain_quarantined()
    reconcile()
    assert rows(home)[0]['state'] != 'settled', 'queue admission is not consumer completion'
    assert jobs.get_job(job['id'])['last_status'] == 'delivery_queued'
    for receipt in state['receipts'].values():
        receipt['status'] = 'settled'
    reconcile()
    saved = jobs.get_job(job['id'])
    assert (saved['last_status'], saved['last_delivery_error']) == ('ok', None)
    assert executions.get_execution(original['id'])['delivery_outcome'] == 'delivered'
    assert rows(home)[0]['state'] == 'settled'
    assert (saved['next_run_at'], saved['repeat']['completed']) == before_schedule
    assert state['runs'] == [original['id']]
    sends = list(state['sends'])
    reconcile()
    drain_quarantined()
    assert state['sends'] == sends, 'settlement must not mint a new wake'


def test_failed_mirror_reingests_missing_quarantine_without_refiring(lane):
    home, state = lane
    job = jobs.create_job(prompt='p', schedule='every 1d', deliver='bot-chat')
    scheduler.run_one_job(job)
    scheduler.drain_delivery_queue({}, None)
    tracked = rows(home)[0]
    jobs.update_job(job['id'], {'last_status': 'delivery_failed',
                               'last_delivery_error': 'admission_conflict'})
    # Exercise persisted occurrence ingestion, not the earlier quarantine writer.
    path = home / 'cron' / 'bot_chat_quarantine' / (tracked['delivery_id'] + '.json')
    path.unlink()
    from cron.bot_chat_occurrences import reconcile
    from cron.bot_chat_legacy import drain_quarantined
    reconcile()
    assert path.is_file(), 'a failed run must be re-enqueued independently of next schedule'
    state['refuse'] = None
    drain_quarantined()
    for receipt in state['receipts'].values():
        receipt['status'] = 'settled'
    reconcile()
    assert jobs.get_job(job['id'])['last_delivery_error'] is None
    assert len(state['runs']) == 1


def test_unbound_receiving_turn_is_feedback_not_a_fresh_wake(lane):
    home, state = lane
    state['refuse'] = None
    job = jobs.create_job(prompt='p', schedule='every 1d', deliver='bot-chat')
    scheduler.run_one_job(job)
    scheduler.drain_delivery_queue({}, None)
    from gateway.session_results import fail_unbound_inbound_delivery_result
    for key, receipt in state['receipts'].items():
        value = {'_compressed': True, 'messages': [], 'current_turn_user_idx': None,
                 'final_response': 'unrelated text'}
        assert fail_unbound_inbound_delivery_result({'request_id': 'bot:' + key}, value)
        receipt.update(status='failed', error=value['error'])
    from cron.bot_chat_occurrences import reconcile
    from cron.bot_chat_legacy import drain_quarantined
    sends = list(state['sends'])
    reconcile()
    drain_quarantined()
    reconcile()
    assert state['sends'] == sends
    assert rows(home)[0]['state'] == 'held'
    saved = jobs.get_job(job['id'])
    assert saved['last_status'] == 'delivery_failed'
    assert 'not bound' in saved['last_delivery_error']
    assert executions.latest_execution(job['id'])['delivery_outcome'] == 'failed'


def test_old_report_settlement_cannot_clear_new_run_failure(lane):
    home, state = lane
    state['refuse'] = None
    job = jobs.create_job(prompt='p', schedule='every 1d', deliver='bot-chat')
    scheduler.run_one_job(job)
    scheduler.drain_delivery_queue({}, None)
    original = executions.latest_execution(job['id'])['id']
    old_ids = set(state['receipts'])
    state['refuse'] = 'admission_conflict'
    scheduler.run_one_job(jobs.get_job(job['id']))
    scheduler.drain_delivery_queue({}, None)
    newer = executions.latest_execution(job['id'])['id']
    assert newer != original
    jobs.update_job(job['id'], {'last_status': 'delivery_failed',
                               'last_delivery_error': 'newer report still refused'})
    for key in old_ids:
        state['receipts'][key]['status'] = 'settled'
    from cron.bot_chat_occurrences import reconcile
    reconcile()
    assert executions.get_execution(original)['delivery_outcome'] == 'delivered'
    assert jobs.get_job(job['id'])['last_delivery_error'] == 'newer report still refused'
    assert len(state['runs']) == 2


def test_wrong_receipt_bytes_never_prove_settlement(lane):
    home, state = lane
    state['refuse'] = None
    job = jobs.create_job(prompt='p', schedule='every 1d', deliver='bot-chat')
    scheduler.run_one_job(job)
    scheduler.drain_delivery_queue({}, None)
    for receipt in state['receipts'].values():
        receipt.update(status='settled', message='different payload')
    from cron.bot_chat_occurrences import reconcile
    reconcile()
    assert rows(home)[0]['state'] == 'held'
    assert jobs.get_job(job['id'])['last_status'] != 'ok'


def test_refused_original_can_follow_declared_winner_but_acted_original_cannot(lane):
    home, state = lane
    job = jobs.create_job(prompt='p', schedule='every 1d', deliver='bot-chat')
    scheduler.run_one_job(job)
    scheduler.drain_delivery_queue({}, None)
    original = rows(home)[0]
    from cron.bot_chat_legacy import drain_quarantined
    from cron.scheduler_delivery import bot_chat_message
    state['receipts'][original['delivery_id']] = {
        'delivery_id': original['delivery_id'], 'status': 'failed', 'refused': True,
        'message': bot_chat_message(json.loads(original['job_json']), original['content']),
        'reason': 'admission_conflict', 'notification_category': 'result'}
    state['refuse'] = None
    drain_quarantined()
    for key, receipt in state['receipts'].items():
        if key != original['delivery_id']:
            receipt['status'] = 'settled'
    from cron.bot_chat_occurrences import reconcile
    reconcile()
    assert rows(home)[0]['state'] == 'settled'


def test_lost_spent_chain_does_not_reset_retry_budget(lane):
    home, state = lane
    job = jobs.create_job(prompt='p', schedule='every 1d', deliver='bot-chat')
    scheduler.run_one_job(job)
    scheduler.drain_delivery_queue({}, None)
    from cron.bot_chat_legacy import drain_quarantined
    from cron.bot_chat_occurrences import reconcile
    drain_quarantined()  # spends rung 1, still refused
    row = rows(home)[0]
    assert row['attempts_spent'] == 1
    path = home / 'cron' / 'bot_chat_quarantine' / (row['delivery_id'] + '.json')
    path.unlink()
    calls = list(state['sends'])
    reconcile()
    drain_quarantined()
    assert not path.exists()
    assert rows(home)[0]['state'] == 'held'
    assert state['sends'] == calls


def test_all_original_targets_must_settle(lane, monkeypatch):
    home, state = lane
    other = home / 'profiles' / 'other'
    other.mkdir(parents=True)
    (other / 'state.db').touch()
    monkeypatch.setattr('hermes_cli.profiles.get_profile_dir', lambda profile: other)
    state['refuse'] = None
    job = jobs.create_job(prompt='p', schedule='every 1d', deliver='bot-chat,bot-chat:other')
    scheduler.run_one_job(job)
    scheduler.drain_delivery_queue({}, None)
    assert len(rows(home)) == 2
    first, second = state['receipts'].values()
    first['status'] = 'settled'
    from cron.bot_chat_occurrences import reconcile
    reconcile()
    assert jobs.get_job(job['id'])['last_status'] == 'delivery_queued'
    second['status'] = 'settled'
    reconcile()
    assert jobs.get_job(job['id'])['last_status'] == 'ok'


def test_new_fire_claim_blocks_old_mirror_writeback(lane):
    home, state = lane
    state['refuse'] = None
    job = jobs.create_job(prompt='p', schedule='every 1d', deliver='bot-chat')
    scheduler.run_one_job(job)
    scheduler.drain_delivery_queue({}, None)
    jobs.update_job(job['id'], {'fire_claim': {'by': 'new-owner', 'at': 'now'},
        'last_status': 'delivery_failed', 'last_delivery_error': 'new run owns the mirror'})
    for receipt in state['receipts'].values():
        receipt['status'] = 'settled'
    from cron.bot_chat_occurrences import reconcile
    reconcile()
    assert jobs.get_job(job['id'])['last_delivery_error'] == 'new run owns the mirror'


def test_script_only_report_has_same_execution_fence(lane):
    home, state = lane
    (home / 'scripts').mkdir(exist_ok=True)
    (home / 'scripts' / 'probe.py').write_text("print('weekly report')\n")
    job = jobs.create_job(prompt=None, schedule='every 1d', script='probe.py', no_agent=True,
                          deliver='bot-chat')
    scheduler.run_one_job(job)  # no-agent delivery is inline, unlike the agent queue
    row = rows(home)[0]
    assert jobs.get_job(job['id'])['last_status'] == 'delivery_queued'
    assert jobs.get_job(job['id'])['canonical_completions'][-1] == row['execution_id']
    state['refuse'] = None
    from cron.bot_chat_legacy import drain_quarantined
    from cron.bot_chat_occurrences import reconcile
    drain_quarantined()
    for receipt in state['receipts'].values():
        receipt['status'] = 'settled'
    reconcile()
    assert jobs.get_job(job['id'])['last_status'] == 'ok'
    assert len(state['runs']) == 1


def test_profile_source_reconciles_without_root_store_leak(lane):
    home, state = lane
    source = home / 'profiles' / 'source'
    source.mkdir(parents=True)
    (source / 'state.db').touch()
    from cron.scheduler_provider import _profile_cron_scope
    with _profile_cron_scope(source):
        job = jobs.create_job(prompt='p', schedule='every 1d', deliver='bot-chat')
        scheduler.run_one_job(job)
        scheduler.drain_delivery_queue({}, None)
    assert len(rows(source)) == 1 and rows(home) == []
    state['refuse'] = None
    from cron.bot_chat_legacy import drain_quarantined
    from cron.bot_chat_occurrences import reconcile
    drain_quarantined()  # root visits source profile's existing quarantine
    for receipt in state['receipts'].values():
        receipt['status'] = 'settled'
    reconcile()
    with _profile_cron_scope(source):
        assert jobs.get_job(job['id'])['last_status'] == 'ok'
    assert jobs.get_job(job['id']) is None


def test_report_recovery_preserves_redelivered_occurrence_guard(lane):
    home, state = lane
    from datetime import timedelta
    from hermes_time import now
    from cron.scheduler_provider import InProcessCronScheduler
    instant = (now() - timedelta(seconds=1)).isoformat()
    job = jobs.create_job(prompt='p', schedule='every 1d', deliver='bot-chat')
    jobs.update_job(job['id'], {'next_run_at': instant})
    provider = InProcessCronScheduler()
    claimed = provider.claim_fire(job['id'], occurrence=instant)
    assert claimed is not None
    scheduler.run_one_job(claimed)
    scheduler.drain_delivery_queue({}, None)
    state['refuse'] = None
    from cron.bot_chat_legacy import drain_quarantined
    from cron.bot_chat_occurrences import reconcile
    drain_quarantined()
    for receipt in state['receipts'].values():
        receipt['status'] = 'settled'
    reconcile()
    before = jobs.get_job(job['id'])
    assert provider.claim_fire(job['id'], occurrence=instant) is None
    assert len(state['runs']) == 1
    after = jobs.get_job(job['id'])
    assert before['repeat'] == after['repeat']
    assert before['next_run_at'] == after['next_run_at']


def test_identical_report_text_from_distinct_occurrences_is_not_the_same_envelope():
    from cron.scheduler_delivery import bot_chat_message
    first = {'id': 'j', 'name': 'daily report', 'execution_id': 'run-one'}
    second = {**first, 'execution_id': 'run-two'}
    assert bot_chat_message(first, 'unchanged') != bot_chat_message(second, 'unchanged')


def test_every_hand_off_of_one_run_carries_the_same_run_time(lane):
    """The stamp is in the message, so in the delivery id: a replay must not re-date the report."""
    from datetime import datetime
    home, state = lane
    job = jobs.create_job(prompt='p', schedule='every 1d', deliver='bot-chat')
    scheduler.run_one_job(job)
    scheduler.drain_delivery_queue({}, None)
    row = rows(home)[0]
    claimed = datetime.fromisoformat(executions.get_execution(row['execution_id'])['claimed_at'])
    stamp = claimed.isoformat(timespec='seconds')
    assert json.loads(row['job_json'])['_report_ran_at'] == stamp
    state['refuse'] = None
    from cron.bot_chat_legacy import drain_quarantined
    from cron.bot_chat_occurrences import reconcile
    drain_quarantined()
    (receipt,) = state['receipts'].values()
    assert f"(execution {row['execution_id']}), run at {stamp} — " in receipt['message']
    receipt['status'] = 'settled'
    reconcile()
    assert rows(home)[0]['state'] == 'settled'  # its digest still matches the original intent

    from cron.scheduler_delivery import _deliver_to_bot_chat
    fired = {'id': job['id'], 'name': job['name'], 'execution_id': row['execution_id']}
    sent = []
    for _ in range(2):
        before = len(state['sends'])
        _deliver_to_bot_chat(dict(fired), 'same run', '')
        sent += state['sends'][before:]
    assert len(set(sent)) == 1


@pytest.mark.parametrize('withdrawn, outcome', [(True, 'suppressed'), (None, 'failed')])
def test_a_withdrawn_report_is_a_choice_but_a_stopped_turn_is_not(lane, withdrawn, outcome):
    """Clearing a stale copy from the queue must not raise a fresh delivery-failure alert."""
    home, state = lane
    state['refuse'] = None
    job = jobs.create_job(prompt='p', schedule='every 1d', deliver='bot-chat')
    scheduler.run_one_job(job)
    scheduler.drain_delivery_queue({}, None)
    (receipt,) = state['receipts'].values()
    receipt.update(status='cancelled', admission_id='a', **({'withdrawn': True} if withdrawn else {}))
    from cron.bot_chat_occurrences import reconcile
    reconcile()
    row = rows(home)[0]
    assert row['state'] == ('suppressed' if withdrawn else 'held')
    assert executions.get_execution(row['execution_id'])['delivery_outcome'] == outcome
    assert bool(jobs.get_job(job['id']).get('last_delivery_error')) is not bool(withdrawn)


def test_a_missing_run_time_never_costs_the_report(lane, monkeypatch):
    _home, state = lane
    state['refuse'] = None
    from cron.scheduler_delivery import _deliver_to_bot_chat

    def broken(execution_id):
        raise sqlite3.OperationalError('locked')

    monkeypatch.setattr(executions, 'get_execution', broken)
    _deliver_to_bot_chat({'id': 'j', 'name': 'audit', 'execution_id': 'exec'}, 'notice', '')
    (receipt,) = state['receipts'].values()
    assert '(execution exec) — ' in receipt['message'] and receipt['message'].endswith('notice')


def test_closed_unadmitted_twin_follows_only_its_declared_winner(lane):
    home, state = lane
    job = jobs.create_job(prompt='p', schedule='every 1d', deliver='bot-chat')
    scheduler.run_one_job(job)
    scheduler.drain_delivery_queue({}, None)
    row = rows(home)[0]
    state['refuse'] = None
    from cron.bot_chat_legacy import drain_quarantined
    from cron.bot_chat_occurrences import reconcile
    drain_quarantined()
    for receipt in state['receipts'].values():
        receipt['status'] = 'settled'
    from cron.scheduler_delivery import bot_chat_message
    state['receipts'][row['delivery_id']] = {
        'delivery_id': row['delivery_id'], 'message': bot_chat_message(json.loads(row['job_json']), row['content']),
        'status': 'cancelled', 'reason': 'superseded', 'notification_category': 'result'}
    reconcile()
    assert rows(home)[0]['state'] == 'settled'


def test_policy_suppression_is_not_a_failed_or_delivered_turn(lane, monkeypatch):
    home, state = lane
    monkeypatch.setattr('gateway.warning_notifications.warning_notifications_enabled', lambda *a: False)
    from cron.scheduler_delivery import _deliver_to_bot_chat
    job = {'id': 'j', 'name': 'audit', 'execution_id': 'exec'}
    assert _deliver_to_bot_chat(job, 'notice', '', for_failure=True) is None
    from cron.bot_chat_occurrences import reconcile
    reconcile()
    assert state['sends'] == []
    assert rows(home)[0]['state'] == 'suppressed'


@pytest.mark.parametrize('transport_ok', [True, False])
def test_bot_settlement_does_not_infer_other_transport_success(lane, monkeypatch, transport_ok):
    home, state = lane
    state['refuse'] = None
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    config = GatewayConfig()
    config.platforms[Platform.TELEGRAM] = PlatformConfig(enabled=True)
    monkeypatch.setattr('gateway.config.load_gateway_config', lambda: config)
    async def send(*args, **kwargs):
        return {'success': transport_ok, 'message_id': 'physical-id',
                'error': None if transport_ok else 'other transport refused'}
    monkeypatch.setattr('gateway.outbound.send._send_to_platform', send)
    job = jobs.create_job(prompt='p', schedule='every 1d', deliver='bot-chat,telegram:fixture')
    scheduler.run_one_job(job)
    scheduler.drain_delivery_queue({}, None)
    for receipt in state['receipts'].values():
        receipt['status'] = 'settled'
    from cron.bot_chat_occurrences import reconcile
    reconcile()
    saved = jobs.get_job(job['id'])
    assert saved['last_status'] == ('ok' if transport_ok else 'delivery_failed')
    if not transport_ok:
        assert 'other transport refused' in saved['last_delivery_error']


def test_recovery_claim_watermark_never_moves_backwards(lane):
    home, state = lane
    job = jobs.create_job(prompt='p', schedule='every 1d', deliver='bot-chat')
    scheduler.run_one_job(job)
    scheduler.drain_delivery_queue({}, None)
    key = rows(home)[0]['delivery_id']
    from cron.bot_chat_occurrences import note_redrive_claim
    note_redrive_claim(home, key, 2, 'newer-winner')
    with pytest.raises(ValueError, match='stale'):
        note_redrive_claim(home, key, 1, 'older-winner')
    assert rows(home)[0]['winner_id'] == 'newer-winner'
    assert rows(home)[0]['attempts_spent'] == 2


def test_persisted_payload_uses_same_redaction_as_the_admitted_envelope(lane, monkeypatch):
    home, state = lane
    from cron import scheduler_delivery as delivery
    monkeypatch.setattr(delivery, '_redact_cron_payload',
                        lambda text, label: str(text).replace('sensitive_canary', '[REDACTED]'))
    job = {'id': 'j', 'name': 'audit', 'execution_id': 'exec'}
    delivery._deliver_to_bot_chat(job, 'sensitive_canary', '')
    row = rows(home)[0]
    assert row['content'] == '[REDACTED]'
    for path in (home / 'cron' / 'bot_chat_quarantine').glob('*.json'):
        assert 'sensitive_canary' not in path.read_text()


def test_observation_cannot_overwrite_a_newer_inflight_claim(lane, monkeypatch):
    home, state = lane
    job = jobs.create_job(prompt='p', schedule='every 1d', deliver='bot-chat')
    scheduler.run_one_job(job)
    scheduler.drain_delivery_queue({}, None)
    import cron.bot_chat_occurrences as tracker
    key = rows(home)[0]['delivery_id']
    tracker.note_redrive_claim(home, key, 1, 'older-winner')
    def stale_observation(source, row):
        tracker.note_redrive_claim(home, key, 2, 'newer-winner')
        return 'pending', 'older-winner', None
    monkeypatch.setattr(tracker, '_observe', stale_observation)
    tracker.reconcile()
    assert rows(home)[0]['winner_id'] == 'newer-winner'


def test_housekeeping_query_excludes_closed_history(lane, monkeypatch):
    home, state = lane
    job = jobs.create_job(prompt='p', schedule='every 1d', deliver='bot-chat')
    scheduler.run_one_job(job)
    scheduler.drain_delivery_queue({}, None)
    import cron.bot_chat_occurrences as tracker
    connect = tracker.sqlite3.connect
    statements = []
    def traced(*args, **kwargs):
        connection = connect(*args, **kwargs)
        connection.set_trace_callback(statements.append)
        return connection
    monkeypatch.setattr(tracker.sqlite3, 'connect', traced)
    tracker.reconcile()
    reads = [q for q in statements if q.startswith('SELECT * FROM bot_chat_occurrences')]
    assert reads and all('WHERE writeback_done=0' in q for q in reads), 'history growth must not grow each housekeeping scan'


def _held_run(lane):
    """One report whose admitted receiving turn failed: the steady 'held' occurrence."""
    home, state = lane
    state['refuse'] = None
    job = jobs.create_job(prompt='p', schedule='every 1d', deliver='bot-chat')
    scheduler.run_one_job(job)
    scheduler.drain_delivery_queue({}, None)
    for receipt in state['receipts'].values():
        receipt.update(status='failed', error='turn never completed')
    import cron.bot_chat_occurrences as tracker
    tracker.reconcile()
    assert rows(home)[0]['state'] == 'held'
    return job, tracker


def test_steady_held_occurrence_costs_no_writes_per_tick(lane, monkeypatch):
    home, _ = lane
    job, tracker = _held_run(lane)
    before = rows(home)[0]
    assert jobs.get_job(job['id'])['last_status'] == 'delivery_failed'
    settles = []
    real_settle = executions.settle_report_delivery_outcome
    monkeypatch.setattr(executions, 'settle_report_delivery_outcome',
                        lambda *a, **k: settles.append(a) or real_settle(*a, **k))
    for _ in range(3):
        tracker.reconcile()
    assert rows(home)[0]['updated_at'] == before['updated_at'], 'unchanged observation must not be rewritten'
    assert settles == [], 'an identical held settlement already landed; re-issuing it every tick is pure load'
    assert rows(home)[0]['writeback_done'] == 0, 'held observation stays open for authoritative correction'


def test_changed_held_observation_settles_again(lane):
    home, state = lane
    job, tracker = _held_run(lane)
    for receipt in state['receipts'].values():
        receipt.update(error='a different authoritative failure')
    tracker.reconcile()
    assert 'a different authoritative failure' in jobs.get_job(job['id'])['last_delivery_error']


def test_pruned_execution_closes_writeback_once_stable(lane, monkeypatch):
    home, _ = lane
    job, tracker = _held_run(lane)
    with sqlite3.connect(home / 'cron' / 'executions.db') as db:
        db.execute('DELETE FROM executions')  # the ledger's MAX_TERMINAL_EXECUTIONS pruning
    tracker.reconcile()
    assert rows(home)[0]['writeback_done'] == 0, 'a fresh observation is never closed on absence alone'
    monkeypatch.setattr(tracker, 'ORPHAN_CLOSE_AFTER_NS', 0)
    tracker.reconcile()
    closed = rows(home)[0]
    assert (closed['writeback_done'], closed['state']) == (1, 'held'), 'closed for polling, state kept for readers'
    reads = []
    real_records = tracker.records
    monkeypatch.setattr(tracker, 'records', lambda *a, **k: reads.extend(real_records(*a, **k)) or reads)
    tracker.reconcile()
    assert reads == [], 'a closed orphan is no longer scanned each tick'


def test_pending_delivery_of_pruned_execution_stays_observed(lane, monkeypatch):
    home, state = lane
    state['refuse'] = None
    job = jobs.create_job(prompt='p', schedule='every 1d', deliver='bot-chat')
    scheduler.run_one_job(job)
    scheduler.drain_delivery_queue({}, None)
    import cron.bot_chat_occurrences as tracker
    tracker.reconcile()
    assert rows(home)[0]['state'] == 'pending'
    with sqlite3.connect(home / 'cron' / 'executions.db') as db:
        db.execute('DELETE FROM executions')
    monkeypatch.setattr(tracker, 'ORPHAN_CLOSE_AFTER_NS', 0)
    tracker.reconcile()
    assert rows(home)[0]['writeback_done'] == 0, 'an unresolved delivery keeps being observed'


@pytest.mark.parametrize('status, state', [('failed', 'held'), ('ambiguous', 'held'), ('expired', 'held'),
                                           ('suppressed', 'suppressed'), ('queued', 'pending')])
def test_a_park_that_ended_without_admission_is_not_in_flight(lane, status, state):
    """A refused park kept its file, and the file alone read as pending: the run showed "delivery in
    progress" forever and its loss was never booked."""
    home, lane_state = lane
    lane_state['refuse'] = 'queue_full'
    job = jobs.create_job(prompt='p', schedule='every 1d', deliver='bot-chat')
    scheduler.run_one_job(job)
    scheduler.drain_delivery_queue({}, None)
    [path] = (home / 'cron' / 'bot_chat_pending').glob('*.json')
    record = json.loads(path.read_text(encoding='utf-8'))
    path.write_text(json.dumps(dict(record, status=status, error='refused for good')), encoding='utf-8')
    from cron.bot_chat_occurrences import reconcile
    reconcile()
    assert rows(home)[0]['state'] == state
    saved = jobs.get_job(job['id'])
    expected = {'held': 'delivery_failed', 'suppressed': 'ok', 'pending': 'delivery_queued'}[state]
    assert saved['last_status'] == expected
    if state == 'held':
        assert 'refused for good' in saved['last_delivery_error']


def test_settled_wake_gate_occurrence_records_the_ledger(lane):
    """wake-gate (t_7e89faf3): the ledger must be booked where SETTLE is actually
    observed — the async reconcile — not only on the sender's synchronous receipt
    read, which sees 'queued/claimed' for recurring wakes and therefore never
    recorded, leaving suppression permanently inert (live proof 2026-12-25 20:36)."""
    home, lane_state = lane
    lane_state['refuse'] = None
    job = jobs.create_job(prompt='p', schedule='every 1d', deliver='bot-chat')
    job['wake_gate'] = {'mode': 'ledger'}
    scheduler.run_one_job(job)
    assert scheduler.drain_delivery_queue({}, None) == 1
    assert lane_state['sends'], 'gate must have let the first fresh line through'
    ledger = home / 'cron' / 'wake_gate' / (job['id'] + '.ledger')
    assert not ledger.exists(), 'no ledger before settle: record belongs to settle, not send'
    for r in lane_state['receipts'].values():
        r['status'] = 'settled'
    from cron.bot_chat_occurrences import reconcile
    reconcile()
    assert rows(home)[0]['state'] == 'settled'
    assert ledger.exists(), 'settled admitted wake must book the wake-gate ledger'
    assert ledger.read_text(encoding='utf-8').split(), 'ledger must carry the digest lines'
