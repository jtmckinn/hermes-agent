"""A served profile whose chats had all ended when the gateway booted still gets its Kanban wakes."""
import pytest

from gateway.config import Platform
from hermes_cli import kanban_db as kb, kanban_db_connect as kbc, kanban_db_notify as kbn
from persistence_assembly import close_stores_under
from tests.gateway.test_kanban_notifier import _run_one_notifier_tick
from tests.gateway.test_session_authorities_multiplex import _reserve_homes, _runner


async def _boot(root, homes, monkeypatch):
    from gateway.run_runtime import initialize_gateway_runtime
    from gateway.session_authority import SessionAuthority
    monkeypatch.setattr(SessionAuthority, '_schedule', lambda self, ref: None)  # admitted rows stay queued
    runner = _runner(root, homes)
    await initialize_gateway_runtime(runner)
    runner._running = True
    runner._kanban_dispatcher_lock_handle = object()
    return runner


def _close(runner):
    for authority in list(runner.session_authorities):
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
@pytest.mark.parametrize('ended', [True, False])
async def test_a_profile_idle_since_boot_is_woken_on_the_next_tick(tmp_path, monkeypatch, ended):
    from gateway.run import _profile_runtime_scope
    from gateway.runtime_ownership import process_ownership
    from gateway.session_contract import SessionActor
    from gateway.session_local import create_local_session
    root, homes = _reserve_homes(tmp_path, monkeypatch, names=('alpha',))
    alpha = homes[1][1]
    monkeypatch.setenv('HERMES_KANBAN_DB', str(tmp_path / 'board.db'))
    process_ownership.reserve([home for _, home in homes])
    try:
        runner = await _boot(root, homes, monkeypatch)
        authority = runner.session_authorities.for_home(alpha)
        actor = SessionActor('uid:1', authority.profile_id, frozenset({'session:create', 'session:submit', 'session:read'}), 'fixture')
        with _profile_runtime_scope(alpha, {}):
            ref = create_local_session(authority, actor, dict(request_id='idle', source='cli', model='fixture', toolsets=[]))
        if ended:
            assert authority.persistence.bindings.end_idle(
                epoch=authority.epoch, session_id=ref.session_id, target_id=ref.session_id, reason='idle')
        _close(runner)

        runner = await _boot(root, homes, monkeypatch)
        authority = runner.session_authorities.for_home(alpha)
        assert (Platform.LOCAL in runner._profile_adapters.get('alpha', {})) is not ended  # what boot restored
        kb.init_db()
        conn = kbc.connect()
        task = kb.create_task(conn, title='x', assignee='worker')
        kbn.add_notify_sub(conn, task_id=task, platform='local', chat_id=ref.session_id, chat_type='dm', user_id='uid:1',
                           notifier_profile='alpha', delivery_mode='wake')
        kb.complete_task(conn, task, summary='x is done')
        conn.close()
        await _run_one_notifier_tick(monkeypatch, runner)
        rows = authority.persistence.admissions.list(session_id=ref.session_id, pending_only=False)
        assert [row.payload['text'].split('\n')[0] for row in rows] == [f'[kanban] Task {task} completed.']
    finally:
        _close(runner)
        for _, home in homes:
            process_ownership.release(home)
