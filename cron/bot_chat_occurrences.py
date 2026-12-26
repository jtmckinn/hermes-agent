"""Occurrence-bound Bot Chat report recovery, using the existing delivery store/drains.

This never fires a job. Admission is not consumption. A definite refused payload
continues through bot_chat_legacy's bounded ladder; unknown/acted turns stay held.
The original per-target identity survives later normal fires and job mirror resets.
"""
from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

from hermes_constants import get_hermes_home
from hermes_cli.sqlite_util import open_db, transaction

logger = logging.getLogger(__name__)


def _schema(db):
    db.execute('''CREATE TABLE IF NOT EXISTS bot_chat_occurrences (
        delivery_id TEXT PRIMARY KEY, execution_id TEXT NOT NULL, job_id TEXT NOT NULL,
        target_home TEXT NOT NULL, job_json TEXT NOT NULL, content TEXT NOT NULL,
        message_digest TEXT NOT NULL, category TEXT NOT NULL,
        receipt_json TEXT NOT NULL DEFAULT '{}', state TEXT NOT NULL DEFAULT 'pending',
        target_count INTEGER, bot_only INTEGER NOT NULL DEFAULT 0,
        others_confirmed INTEGER NOT NULL DEFAULT 0,
        winner_id TEXT, error TEXT, updated_at INTEGER NOT NULL,
        attempts_spent INTEGER NOT NULL DEFAULT 0,
        writeback_done INTEGER NOT NULL DEFAULT 0)''')
    db.execute('CREATE INDEX IF NOT EXISTS bot_chat_occurrence_run ON bot_chat_occurrences(execution_id)')
    db.execute('CREATE INDEX IF NOT EXISTS bot_chat_occurrence_open ON bot_chat_occurrences(writeback_done)')
    from hermes_cli.sqlite_util import add_column_if_missing
    columns = {r[1] for r in db.execute('PRAGMA table_info(bot_chat_occurrences)')}
    for field in ('attempts_spent', 'others_confirmed'):
        if field not in columns:
            add_column_if_missing(db, 'bot_chat_occurrences', field, f'{field} INTEGER NOT NULL DEFAULT 0')


@contextmanager
def _db(home=None):
    path = (Path(home) if home is not None else get_hermes_home()).resolve() / 'cron' / 'deliveries.db'
    db = open_db(path, db_label='cron/bot_chat_occurrences', synchronous_full=True, initialize=_schema)
    try:
        path.chmod(0o600)
        with transaction(db) as conn:
            yield conn
    finally:
        db.close()


def records(home=None, *, pending_only=False, execution_id=None):
    """Read-only detector interface; inspection never creates/migrates a store."""
    home = Path(home) if home is not None else get_hermes_home()
    if not (home / 'cron' / 'deliveries.db').is_file():
        return []
    path = home.resolve() / 'cron' / 'deliveries.db'
    db = sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)
    db.row_factory = sqlite3.Row
    try:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='bot_chat_occurrences'").fetchone():
            return []
        clauses, parameters = [], []
        if pending_only:
            clauses.append('writeback_done=0')
        if execution_id is not None:
            clauses.append('execution_id=?')
            parameters.append(execution_id)
        query = 'SELECT * FROM bot_chat_occurrences'
        if clauses:
            query += ' WHERE ' + ' AND '.join(clauses)
        return [dict(r) for r in db.execute(query, parameters)]
    finally:
        db.close()


def prepare(key, job, content, target_home, message, *, for_failure=False):
    """Fsync intent BEFORE touching admission. No execution id means a non-cron helper."""
    execution_id = job.get('execution_id')
    if not execution_id:
        return
    digest = hashlib.sha256(message.encode('utf-8')).hexdigest()
    category = 'diagnostic' if for_failure else 'result'
    snapshot = {k: job[k] for k in ('id', 'name', 'execution_id', '_scheduled_instant', '_report_ran_at',
                                    'wake_gate') if k in job}
    if 'name' in snapshot:
        from cron.scheduler_delivery import _redact_cron_payload
        snapshot['name'] = _redact_cron_payload(snapshot['name'], 'job name')
    with _db() as db:
        db.execute('''INSERT OR IGNORE INTO bot_chat_occurrences
            (delivery_id,execution_id,job_id,target_home,job_json,content,message_digest,category,updated_at)
            VALUES (?,?,?,?,?,?,?,?,?)''', (key, str(execution_id), job['id'], str(target_home),
            json.dumps(snapshot), content, digest, category, time.time_ns()))
        row = db.execute('SELECT * FROM bot_chat_occurrences WHERE delivery_id=?', (key,)).fetchone()
        if (row['execution_id'], row['job_id'], row['target_home'], row['message_digest'], row['category']) != (
                str(execution_id), job['id'], str(target_home), digest, category):
            raise ValueError('cron Bot Chat occurrence identity conflict; admission withheld')


def note_result(key, receipt):
    if not key:
        return
    with _db() as db:
        db.execute('''UPDATE bot_chat_occurrences SET receipt_json=?, updated_at=?
            WHERE delivery_id=? AND state!='settled' ''',
            (json.dumps(receipt or {}), time.time_ns(), key))


def finalize_targets(job, targets, *, skipped=False, errors=False, unverified=False):
    """Bind the full target denominator; a Bot Chat recovery cannot clear another transport's error."""
    if not job.get('execution_id') or not job.get('_bot_chat_delivery_receipts'):
        return
    bot_only = not skipped and all(t['platform'] == 'bot-chat' for t in targets)
    with _db() as db:
        db.execute('''UPDATE bot_chat_occurrences SET target_count=?, bot_only=?, others_confirmed=?
            WHERE execution_id=?''', (sum(t['platform'] == 'bot-chat' for t in targets),
            int(bot_only), int(not skipped and not errors and not unverified), job['execution_id']))


def note_redrive_claim(home, key, rung, winner):
    """Fence re-ingestion BEFORE a fresh-id attempt, even if its chain file is lost."""
    with _db(home) as db:
        cur = db.execute('''UPDATE bot_chat_occurrences SET attempts_spent=?,
            winner_id=? WHERE delivery_id=? AND attempts_spent<=?''', (rung, winner, key, rung))
        if not cur.rowcount and db.execute(
                'SELECT 1 FROM bot_chat_occurrences WHERE delivery_id=?', (key,)).fetchone():
            raise ValueError('stale redrive claim; a newer rung already owns the occurrence')


def pending_delivery(execution_id):
    """A transport hand-off must not turn a still-held Bot Chat occurrence green."""
    group = records(execution_id=execution_id)
    return bool(group) and any(r['state'] not in ('settled', 'suppressed') for r in group)


def _receipt_matches(row, receipt, key):
    if not (isinstance(receipt, dict) and receipt.get('delivery_id') == key
            and receipt.get('notification_category', 'result') == row['category']):
        return False
    from cron.scheduler_delivery import strip_park_note
    message = str(receipt.get('message', ''))
    digest = hashlib.sha256(message.encode('utf-8')).hexdigest()
    if digest == row['message_digest']:
        return True
    # A park/redrive hand-off stamps its age into the admitted envelope header. The parked
    # payload's identity is the ORIGINAL envelope (the digest was taken before any redrive), so
    # an annotated receipt of this very payload must still settle it: strip the header note and
    # compare again (card t_0a2a9f05 — without this, a settled annotated redelivery would keep
    # its occurrence pending forever).
    return hashlib.sha256(strip_park_note(message).encode('utf-8')).hexdigest() == row['message_digest']


def _observe(home, row):
    """Resolve only declared identity links. Never pair same-text/timing twins."""
    from bots.live_delivery import read_delivery_result
    from cron import bot_chat_legacy as legacy
    key, target = row['delivery_id'], Path(row['target_home'])
    receipt = read_delivery_result(target, key)
    decision = json.loads(row['receipt_json'])
    if receipt is None and decision.get('status') == 'suppressed':
        return 'suppressed', None, None
    if _receipt_matches(row, receipt, key):
        if receipt['status'] == 'settled':
            return 'settled', key, None
        if receipt['status'] in ('queued', 'claimed'):
            return 'pending', None, None
        if receipt['status'] == 'cancelled' and receipt.get('withdrawn') is True:
            return 'suppressed', None, None  # its sender withdrew it before any turn started
        # A failed/cancelled/unbound turn may have acted. Keep polling it for
        # authoritative correction; never create a fresh wake from its reply.
        if (receipt.get('admission_id') or not (
                receipt.get('refused') is True
                or (receipt['status'] == 'cancelled' and receipt.get('reason') == 'superseded'))):
            return 'held', None, str(receipt.get('error') or receipt.get('reason') or receipt['status'])[:1000]
        # Explicit refused/no-admission predecessors may follow their declared
        # chain. A failed admitted turn above never earns another wake.
    if row.get('winner_id'):
        winner = row['winner_id']
        result = read_delivery_result(target, winner)
        if _receipt_matches(row, result, winner):
            if result['status'] == 'settled':
                return 'settled', winner, None
            if result['status'] in ('queued', 'claimed'):
                return 'pending', winner, None
            return 'held', winner, str(result.get('error') or result.get('reason') or result['status'])[:1000]
    path = home / 'cron' / 'bot_chat_quarantine' / (key + '.json')
    try:
        chain = json.loads(path.read_text(encoding='utf-8-sig'))
    except FileNotFoundError:
        chain = None
    if chain is not None:
        job = json.loads(row['job_json'])
        from cron.scheduler_delivery import bot_chat_message
        if (chain.get('id') != key or chain.get('home') != row['target_home'] or chain.get('raw')
                or hashlib.sha256(bot_chat_message(job, chain.get('content', '')).encode('utf-8')).hexdigest()
                != row['message_digest']):
            return 'held', None, 'quarantine identity mismatch; no replay authorized'
        winner = chain.get('replay_id')
        if winner:
            result = read_delivery_result(target, winner)
            if _receipt_matches(row, result, winner):
                if result['status'] == 'settled':
                    return 'settled', winner, None
                if result['status'] in ('queued', 'claimed'):
                    return 'pending', winner, None
                return 'held', winner, str(result.get('error') or result.get('reason') or result['status'])[:1000]
        if chain.get('replay_exhausted') or not chain.get('replay'):
            return 'held', winner, str(chain.get('error') or chain.get('reason') or 'redrive exhausted')[:1000]
        return 'pending', winner, None
    park = home / 'cron' / 'bot_chat_pending' / (key + '.json')
    try:
        parked = json.loads(park.read_text(encoding='utf-8-sig'))
    except FileNotFoundError:
        parked = None
    if parked is not None:
        # The same-id park owns admission until it ends without one: refused for good, uncertain,
        # or expired with no redrive chain. Reading that as pending hid the lost report forever.
        status = parked.get('status')
        if status in ('failed', 'ambiguous', 'expired'):
            return 'held', None, str(parked.get('error') or f'parked delivery {status}')[:1000]
        return ('suppressed' if status == 'suppressed' else 'pending'), None, None
    if (decision.get('status') == 'quarantined' and decision.get('replay') is True
            and decision.get('reason') in legacy.QUARANTINE_REPLAY_REFUSALS
            and not row['attempts_spent']):
        # Re-ingest an exact persisted definite-refusal occurrence, not the
        # job's mutable last error or a next schedule fire. Every new redrive
        # claim increments attempts_spent first, so losing a chain never resets it.
        legacy.quarantine(key, json.loads(row['job_json']), row['content'], target,
            for_failure=row['category'] == 'diagnostic', reason=decision['reason'],
            source_root=home / 'cron' / 'bot_chat_quarantine')
        return 'pending', None, None
    # Crash between durable intent and the disposition write: preserve the SAME
    # id (idempotent at the authority). Never reset a lifetime ladder or invent
    # a fresh id from missing evidence. Unknown intent remains visible as held.
    return 'held', None, 'admission outcome unconfirmed; occurrence retained without a fresh wake'


# (home, execution_id, held detail) whose failed-report settlement already landed in this process.
# Both settlement writes are idempotent for identical inputs, so re-issuing them on every tick only
# re-opens two ledgers per held run; a changed observation changes the detail and settles again,
# and a restart re-settles once. The value is when that full check ran: it is redone after
# ORPHAN_CLOSE_AFTER_NS so a held run whose execution was since pruned still gets closed.
_HELD_SETTLED: dict = {}
ORPHAN_CLOSE_AFTER_NS = 3600 * 10**9


def _held_detail(group):
    return '; '.join(f"Bot Chat {r['delivery_id']}: {r['error']}" for r in group if r['state'] == 'held')


def _writeback(home, execution_id, group):
    if (not group
            or any(r['target_count'] != len(group) for r in group)):
        return
    held_key = (str(home), execution_id, _held_detail(group))
    if held_key[2] and time.monotonic_ns() - _HELD_SETTLED.get(held_key, -ORPHAN_CLOSE_AFTER_NS - 1) < ORPHAN_CLOSE_AFTER_NS:
        return
    # Scope all existing ledger/job helpers without mutating HERMES_HOME or
    # process-global database overrides. This is the scheduler's native scope.
    from cron.scheduler_provider import _profile_cron_scope
    from cron.executions import get_execution, settle_report_delivery_outcome
    from cron.delivery_outcome import _settle_job_record
    with _profile_cron_scope(home):
        execution = get_execution(execution_id)
        pruned = execution is None and all(r['state'] != 'pending' for r in group) and (
            max(r['updated_at'] for r in group) < time.time_ns() - ORPHAN_CLOSE_AFTER_NS)
        if pruned:
            # The execution row is created before dispatch, so absence after a stable hour means the
            # ledger pruned it (MAX_TERMINAL_EXECUTIONS). Nothing can be written back any more (the run's
            # receipt is gone and the job mirror only accepts its latest run); polling it forever made
            # open occurrences grow without bound and stalled every profile's cron tick. Keep the row
            # and its last observed state for readers; stop re-polling it. A still-pending delivery
            # keeps being observed until it resolves.
            logger.info('Bot Chat occurrence writeback closed for pruned execution %s (%d row(s), state=%s)',
                        execution_id, len(group), ','.join(sorted({r['state'] for r in group})))
        elif (not execution or execution['job_id'] != group[0]['job_id']
                or execution['status'] not in ('completed', 'failed', 'unknown')):
            return  # run not booked yet; next housekeeping pass finishes it
        held = [] if pruned else [r for r in group if r['state'] == 'held']
        if held:
            detail = held_key[2]
            settle_report_delivery_outcome(execution_id, group[0]['job_id'], outcome='failed')
            _settle_job_record(group[0]['job_id'], execution_id, detail, recovered_report=True)
            _HELD_SETTLED[held_key] = time.monotonic_ns()
            return  # retain observation: no terminal-replay permission was granted
        if not pruned:
            if any(r['state'] not in ('settled', 'suppressed') for r in group):
                return
            if not all(r['bot_only'] or r['others_confirmed'] for r in group):
                return  # other transport's failure/unverified result is NOT ours to clear
            outcome = 'suppressed' if all(r['state'] == 'suppressed' for r in group) else 'delivered'
            if not settle_report_delivery_outcome(execution_id, group[0]['job_id'], outcome=outcome):
                return
            _settle_job_record(group[0]['job_id'], execution_id, None, recovered_report=True)
    with _db(home) as db:
        db.execute('UPDATE bot_chat_occurrences SET writeback_done=1 WHERE execution_id=?', (execution_id,))


def reconcile():
    """Existing housekeeping calls this after the existing park/quarantine drain.

    No schedule/claim/repeat changes, job execution, or uncertain fresh-id send.
    A completed older report updates its own ledger, never a later job mirror.
    """
    root = get_hermes_home().resolve()
    homes = [root]
    if (root / 'profiles').is_dir():
        homes.extend(p for p in sorted((root / 'profiles').iterdir()) if p.is_dir())
    for home in homes:
        group_map = {}
        for row in records(home, pending_only=True):
            if row['writeback_done']:
                continue
            try:
                if row['state'] not in ('settled', 'suppressed'):
                    state, winner, error = _observe(home, row)
                    if (state, error) == (row['state'], row['error']) and winner in (None, row['winner_id']):
                        # Unchanged observation (the steady state of a held occurrence): the UPDATE
                        # would rewrite identical values with a full fsync on every tick of every profile.
                        group_map.setdefault(row['execution_id'], []).append(row)
                        continue
                    with _db(home) as db:
                        cur = db.execute('''UPDATE bot_chat_occurrences SET state=?, winner_id=COALESCE(?,winner_id), error=?,
                            updated_at=?, content=CASE WHEN ? IN ('settled','suppressed') THEN '' ELSE content END
                            WHERE delivery_id=? AND attempts_spent=? AND state NOT IN ('settled','suppressed')
                              AND writeback_done=0''', (state, winner, error, time.time_ns(), state,
                                                       row['delivery_id'], row['attempts_spent']))
                        if not cur.rowcount:
                            continue  # a concurrent drain advanced the exact occurrence; re-observe next tick
                    if state == 'settled':
                        # wake-gate (t_7e89faf3): this is where settle is actually observed for
                        # recurring wakes — the sender's synchronous receipt read sees
                        # queued/claimed and never recorded, leaving suppression inert. Record
                        # on the RECEIVER's home, exactly where evaluate() reads the ledger.
                        # Failure is safe-direction: no record => same line may wake again.
                        try:
                            from cron.wake_gate import record as _wake_gate_record
                            _wake_gate_record(json.loads(row['job_json']), row['content'],
                                              Path(row['target_home']))
                        except Exception:
                            logger.warning('wake-gate record skipped for settled occurrence %s',
                                           row['delivery_id'], exc_info=True)
                    row.update(state=state, winner_id=winner, error=error)
                group_map.setdefault(row['execution_id'], []).append(row)
            except Exception:
                logger.warning('Bot Chat occurrence %s not reconciled; retained', row['delivery_id'], exc_info=True)
        for execution_id, group in group_map.items():
            try:
                _writeback(home, execution_id, group)
            except Exception:
                logger.warning('Bot Chat occurrence %s writeback pending', execution_id, exc_info=True)
