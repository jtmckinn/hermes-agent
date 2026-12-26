"""Kanban wakes that pile up behind a busy turn run as ONE turn, and a card's ending retires its queued interim wakes."""
import pytest

from gateway.config import Platform
from gateway.kanban_watchers_notifier import _KanbanNotification, _notifier_collect
from gateway.wake import deliver_wake
from tests.gateway.test_completion_fold import _discord_session
from tests.gateway.test_session_end_delegations import _local, _record_turns

HEADER = '[kanban] {} task update(s) arrived while this session was busy.'


def _notice(task, event, *kinds, diagnostic=False, board='b'):
    return {'board': board, 'task': task, 'event': event, 'kinds': list(kinds), 'at': f'2026-12-23 21:{event:02d} EST',
            'text': f'[kanban] Task {task} {kinds[-1]}.', 'diagnostic': diagnostic}


class _Chat:
    """A busy chat: ``wake`` delivers as the notifier does, ``queued`` reads the ledger."""

    def __init__(self, authority, human, wake, session_id):
        self.authority, self.human, self.wake, self.session_id = authority, human, wake, session_id

    def rows(self):
        return self.authority.persistence.admissions.list(session_id=self.session_id, pending_only=False)

    def wakes(self):
        return [row for row in self.rows() if row.request_id.startswith('["kanban-wake"')]

    def queued(self):
        return [row for row in self.rows() if row.status == 'queued']

    def first_lines(self):
        return [row.payload['text'].split('\n')[0] for row in self.queued()]


async def _native(tmp_path, monkeypatch):
    authority, human, complete, _queued = await _discord_session(tmp_path, monkeypatch)
    adapter = authority.runner.adapters[Platform.DISCORD]
    adapter.gateway_runner = authority.runner  # as the runner's own adapter factory sets it
    source = adapter.build_source(chat_id='42', chat_type='dm', user_id='42')
    route = authority.runner.session_store._generate_session_key(source)
    owner = authority.logical_owner(authority.runner.session_store.peek_session_id(route))
    return _chat(authority, adapter, source, human, owner), complete


def _chat(authority, adapter, source, human, session_id):
    async def wake(task, event, *kinds, **extra):
        notice = _notice(task, event, *kinds, **extra)
        await deliver_wake(adapter, text=notice['text'] + '\n\nguidance', source=source, display_text=notice['text'],
                           notification_category='diagnostic' if notice['diagnostic'] else 'result', notice=notice)
    return _Chat(authority, human, wake, session_id)


async def _local_chat(tmp_path, monkeypatch):
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    source = authority.sessions[ref.session_id].source
    return runner, ref, _chat(authority, runner._delivery_adapter_for(source), source, None, ref.session_id)


@pytest.mark.asyncio
async def test_a_pile_of_wakes_runs_as_one_turn(tmp_path, monkeypatch):
    runner, ref, chat = await _local_chat(tmp_path, monkeypatch)
    try:
        await chat.wake('t_a', 1, 'completed')
        assert chat.queued()[0].payload['text'].startswith('[kanban] Task t_a completed.')  # alone: its own text
        await chat.wake('t_b', 2, 'blocked', diagnostic=True)
        await chat.wake('t_c', 3, 'review_requested')
        turns = _record_turns(runner)
        await chat.authority._drain(ref)
        assert len(turns) == 1
        assert turns[0].startswith(HEADER.format(3)) and turns[0].count('arrived while this session was busy') == 1
        entries = [turns[0].index(line) for line in ('(1) 2026-12-23 21:01 EST | t_a | completed',
                                                     '(2) 2026-12-23 21:02 EST | t_b | blocked',
                                                     '(3) 2026-12-23 21:03 EST | t_c | review_requested')]
        assert entries == sorted(entries)
        assert [row.outcome for row in chat.wakes()] == ['cancelled', 'cancelled', 'completed']
        descriptor = chat.wakes()[-1].payload['local_automation_v1']
        assert descriptor['display_text'] == '[kanban] 3 task update(s)' and 'notification_category' not in descriptor
        assert not any('kanban' in row.payload['local_automation_v1'] for row in chat.wakes()[:2])  # stored once
    finally:
        chat.authority.persistence.close()


@pytest.mark.asyncio
async def test_a_wake_on_an_idle_session_is_unchanged(tmp_path, monkeypatch):
    runner, ref, chat = await _local_chat(tmp_path, monkeypatch)
    try:
        turns = _record_turns(runner)
        for event in (1, 2):  # the same card, twice: the second is a new admission, not the settled first
            await chat.wake('t_a', event, 'completed')
            await chat.authority._drain(ref)
        assert turns == ['[kanban] Task t_a completed.\n\nguidance'] * 2
    finally:
        chat.authority.persistence.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('ending', ['completed', 'gave_up', 'crashed', 'timed_out'])
async def test_a_cards_ending_retires_its_queued_block(tmp_path, monkeypatch, caplog, ending):
    chat, _ = await _native(tmp_path, monkeypatch)
    try:
        with caplog.at_level('INFO', logger='gateway.session_automation'):
            await chat.wake('t_x', 1, 'changes_requested')
            await chat.wake('t_x', 2, ending)
        assert chat.first_lines() == ['running turn', f'[kanban] Task t_x {ending}.']
        old = chat.wakes()[0]
        assert (old.status, old.outcome) == ('terminal', 'cancelled')
        assert old.payload['text'].startswith('[kanban] Task t_x changes_requested.')  # the evidence stays
        assert f'{ending} of t_x superseded it' in caplog.text
    finally:
        chat.authority.persistence.close()


@pytest.mark.asyncio
async def test_a_digest_loses_only_the_superseded_card_and_keeps_its_place(tmp_path, monkeypatch):
    chat, _ = await _native(tmp_path, monkeypatch)
    try:
        await chat.wake('t_x', 1, 'crashed')
        await chat.wake('t_x', 2, 'blocked')
        await chat.wake('t_y', 3, 'blocked')
        await chat.wake('t_x', 4, 'review_requested', board='other')  # another board's card
        await chat.human('question')
        await chat.wake('t_x', 5, 'completed')
        assert chat.first_lines()[0] == 'running turn' and chat.first_lines()[2:] == ['question', '[kanban] Task t_x completed.']
        digest = chat.queued()[1].payload
        assert digest['text'].startswith(HEADER.format(3))
        assert [(n['board'], n['task'], n['event']) for n in digest['native_text_v1']['automation']['kanban']] == [
            ('b', 't_x', 1), ('b', 't_y', 3), ('other', 't_x', 4)]
        assert 't_x | blocked' not in digest['text'] and 't_x | crashed' in digest['text']
    finally:
        chat.authority.persistence.close()


@pytest.mark.asyncio
async def test_only_an_ending_supersedes(tmp_path, monkeypatch):
    chat, _ = await _native(tmp_path, monkeypatch)
    try:
        await chat.wake('t_x', 1, 'completed')
        await chat.wake('t_x', 2, 'blocked')  # reopened: both stand
        await chat.wake('t_x', 3, 'crashed', 'review_requested')  # ends on an interim kind
        kinds = [n['kinds'] for n in chat.queued()[1].payload['native_text_v1']['automation']['kanban']]
        assert kinds == [['completed'], ['blocked'], ['crashed', 'review_requested']]
    finally:
        chat.authority.persistence.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('stale_read', [False, True])
async def test_a_prompt_between_wakes_keeps_its_place(tmp_path, monkeypatch, stale_read):
    from gateway import session_automation
    chat, _ = await _native(tmp_path, monkeypatch)
    try:
        await chat.wake('t_a', 1, 'completed')
        if stale_read:  # the prompt commits after the tail was read, before the fold is written
            tail = chat.queued()[-1].admission_id
            monkeypatch.setattr(session_automation, '_waiting_kanban_wake', lambda *args: (tail, [_notice('t_a', 1, 'completed')]))
        await chat.human('question')
        await chat.wake('t_b', 2, 'completed')
        assert chat.first_lines() == ['running turn', '[kanban] Task t_a completed.', 'question', '[kanban] Task t_b completed.']
    finally:
        chat.authority.persistence.close()


@pytest.mark.asyncio
async def test_a_claimed_wake_is_never_touched(tmp_path, monkeypatch):
    chat, _ = await _native(tmp_path, monkeypatch)
    store, epoch = chat.authority.persistence.admissions, chat.authority.epoch
    try:
        first = store.claim(epoch=epoch, session_id=chat.session_id)
        await chat.wake('t_x', 1, 'blocked')
        store.settle(epoch=epoch, admission_id=first.admission_id, generation=first.generation, outcome='completed')
        assert store.claim(epoch=epoch, session_id=chat.session_id).payload['text'].startswith('[kanban] Task t_x blocked.')
        await chat.wake('t_x', 2, 'completed')
        assert [(row.status, row.payload['text'].split('\n')[0]) for row in chat.wakes()] == [
            ('started', '[kanban] Task t_x blocked.'), ('queued', '[kanban] Task t_x completed.')]
    finally:
        chat.authority.persistence.close()


@pytest.mark.asyncio
async def test_process_results_and_wakes_keep_their_own_batches(tmp_path, monkeypatch):
    chat, complete = await _native(tmp_path, monkeypatch)
    try:
        await chat.wake('t_a', 1, 'completed')
        await complete('proc_a')
        await complete('proc_b')
        await chat.wake('t_b', 2, 'completed')
        lines = chat.first_lines()
        assert lines[1] == '[kanban] Task t_a completed.' and lines[3] == '[kanban] Task t_b completed.'
        assert lines[2].startswith('[IMPORTANT: 2 background process results arrived') and len(lines) == 4
    finally:
        chat.authority.persistence.close()


@pytest.mark.asyncio
async def test_a_retried_wake_is_admitted_once(tmp_path, monkeypatch):
    """The notifier retries when its cursor write is lost: the wake may be queued, folded away or pruned by then."""
    chat, _ = await _native(tmp_path, monkeypatch)
    try:
        await chat.wake('t_a', 1, 'blocked')
        await chat.wake('t_b', 2, 'completed')
        before = chat.rows()
        await chat.wake('t_a', 1, 'blocked')
        await chat.wake('t_b', 2, 'completed')
        assert chat.rows() == before
    finally:
        chat.authority.persistence.close()


@pytest.mark.asyncio
async def test_hidden_warnings_keep_diagnostics_out_of_a_result_turn(tmp_path, monkeypatch):
    from gateway import warning_notifications
    monkeypatch.setattr(warning_notifications, 'warning_notifications_enabled', lambda *_a, **_k: False)
    chat, _ = await _native(tmp_path, monkeypatch)
    try:
        await chat.wake('t_a', 1, 'crashed', diagnostic=True)
        await chat.wake('t_b', 2, 'crashed', diagnostic=True)
        await chat.wake('t_c', 3, 'completed')
        rows = [row.payload['native_text_v1']['automation'] for row in chat.queued()[1:]]
        assert [(len(row['kanban']), row.get('notification_category')) for row in rows] == [(2, 'diagnostic'), (1, None)]
    finally:
        chat.authority.persistence.close()


@pytest.mark.asyncio
async def test_a_digest_stops_growing_at_its_cap(tmp_path, monkeypatch):
    from gateway import session_automation
    monkeypatch.setattr(session_automation, '_KANBAN_DIGEST_MAX', 2)
    chat, _ = await _native(tmp_path, monkeypatch)
    try:
        for event in (1, 2, 3):
            await chat.wake(f't_{event}', event, 'completed')
        assert [len(row.payload['native_text_v1']['automation']['kanban']) for row in chat.queued()[1:]] == [2, 1]
    finally:
        chat.authority.persistence.close()


@pytest.mark.asyncio
async def test_the_notifier_names_its_wakes_and_settles_its_cursors(tmp_path, monkeypatch):
    """Real board, real notifier, real session FIFO: a card's BLOCK then its completion, and another card."""
    import asyncio
    from hermes_cli import kanban_db as kb, kanban_db_connect as kbc, kanban_db_notify as kbn
    runner, ref, chat = await _local_chat(tmp_path, monkeypatch)
    source = chat.authority.sessions[ref.session_id].source
    monkeypatch.setenv('HERMES_KANBAN_DB', str(tmp_path / 'board.db'))
    runner._kanban_dispatcher_lock_handle = object()

    async def tick():
        claimed = await asyncio.to_thread(_notifier_collect, runner, kb, notifier_profile=None, gc_due=False, gc_retention_days=30)
        for delivery in claimed:
            await _KanbanNotification(runner, delivery, platform_cls=Platform, sub_fail_counts={}).deliver()
        return len(claimed)
    try:
        kb.init_db()
        conn = kbc.connect()
        tasks = [kb.create_task(conn, title=title, assignee='worker') for title in ('x', 'y')]
        for task in tasks:
            kbn.add_notify_sub(conn, task_id=task, platform='local', chat_id=source.chat_id, chat_type=source.chat_type,
                               user_id=source.user_id, delivery_mode='wake')
        kb._append_event(conn, tasks[0], kind='changes_requested', payload={'reason': 'STOP: fix it'})
        conn.commit()
        assert await tick() == 1
        kb.complete_task(conn, tasks[1], summary='y is done')
        assert await tick() == 1
        kb.complete_task(conn, tasks[0], summary='x is done')
        assert await tick() == 1
        conn.close()
        assert await tick() == 0  # every cursor settled: nothing is sent again
        turns = _record_turns(runner)
        await chat.authority._drain(ref)
        assert len(turns) == 1 and turns[0].startswith(HEADER.format(2))
        assert 'STOP: fix it' not in turns[0] and 'y is done' in turns[0] and 'x is done' in turns[0]
    finally:
        chat.authority.persistence.close()
