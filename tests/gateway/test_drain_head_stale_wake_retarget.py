"""t_7259080e: a twice-conflicted queued wake must never end silently cancelled at the drain head.

A completion/A2A reply notice is admitted as a ``local_automation_v1`` row pinned to the transcript
its route named (``target``). A route reset rotates the route to a reset-fork session, which the
compression-lineage resolver never follows, so every claim of the still-queued row conflicts
(``check_local_automation``); the drain then refuses the head (``_refuse_head``) and the decision
wake ends terminal/cancelled with no waiter, no retry and no alert — the pve 12-17 burst, seq
2137-2150 (proc_dab9d961def3). The repair retargets the row at the route's live owner with the
same store verb the compression-exhaustion auto-reset uses
(``admissions.retarget_local_automation``); a row whose route names no live session still fails
closed as cancelled (the wake watchdog alerts on that class).

No store monkeypatching: real ``SessionStore``/persistence, real drain, runner turns recorded.
"""
import pytest

from tests.gateway.test_kanban_wake_fold import _local_chat
from tests.gateway.test_session_end_delegations import _record_turns

WAKE_TEXT = '[kanban] Task t_a completed.\n\nguidance'


@pytest.mark.asyncio
async def test_a_wake_staled_by_a_route_reset_is_retargeted_and_runs(tmp_path, monkeypatch):
    runner, ref, chat = await _local_chat(tmp_path, monkeypatch)
    try:
        turns = _record_turns(runner)
        await chat.wake('t_a', 1, 'completed')
        route = chat.authority.sessions[ref.session_id].route
        stale_target = runner.session_store.lookup_by_session_key(route).session_id
        fresh = runner.session_store.reset_session(route)
        assert fresh is not None and fresh.session_id != stale_target
        # The defect itself: the lineage resolver cannot map the stale target to the live route
        # session, so the queued wake's preflight conflicts on every claim.
        from gateway.session_automation import check_local_automation
        from persistence.core.errors import AuthorityRefusal
        from tests.gateway.test_session_end_delegations import _admissions
        wake = _admissions(chat.authority, ref)[-1]  # already an admission row dict
        assert wake['payload']['local_automation_v1']['target'] == stale_target
        with pytest.raises(AuthorityRefusal, match='admission_conflict'):
            check_local_automation(chat.authority, ref, wake)

        await chat.authority._drain(ref)

        rows = [r for r in chat.rows() if r.principal_id.startswith('automation:')]
        assert [r.outcome for r in rows] == ['completed'], rows[-1].payload['local_automation_v1']
        assert rows[-1].payload['local_automation_v1']['target'] == fresh.session_id
        assert turns == [WAKE_TEXT]  # ran once, on the route's fresh transcript
    finally:
        chat.authority.persistence.close()


@pytest.mark.asyncio
async def test_a_wake_whose_route_is_gone_still_fails_closed(tmp_path, monkeypatch):
    """#55578's doctrine survives: retargeting is only for a route that still names a live
    session; a decision notice for a chat that is gone stays cancelled (never executed)."""
    runner, ref, chat = await _local_chat(tmp_path, monkeypatch)
    try:
        turns = _record_turns(runner)
        await chat.wake('t_a', 1, 'completed')
        # The conflict itself, injected: the route resolves to nothing (entry gone) — the row's
        # stale target can then never be validated.
        import gateway.session_detached as session_detached
        monkeypatch.setattr(session_detached, 'route_entry', lambda authority, route: None)
        await chat.authority._drain(ref)
        rows = [r for r in chat.rows() if r.principal_id.startswith('automation:')]
        assert [(r.status, r.outcome) for r in rows] == [('terminal', 'cancelled')]
        assert turns == []
    finally:
        chat.authority.persistence.close()
