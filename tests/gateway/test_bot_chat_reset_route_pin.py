"""A Bot Chat whose route was reset (``/new`` in the chat) still admits its producers' deliveries.

The title "Bot Chat" stays on the row the chat began as; the route now serves a newer session.
Every producer (cron ``deliver: bot-chat``, ``message_agent``) pins ``_bot_chat_tip`` -- the title
row -- so the door compared that pin with the route's current session and refused
``admission_conflict`` on every beat, for good: 1up, llmops, operator and behavior-correction lost
every cron result and peer message for days (2026-12-14 .. 12-17).
"""
from pathlib import Path

import pytest

from persistence.core.errors import AuthorityRefusal

from tests.gateway import test_peer_dm_bot_chat_headless as _headless_gateway

headless = _headless_gateway.headless
_local_owner = _headless_gateway._local_owner


async def _deliver(authority, key, *, pin=True, session_id=None):
    from gateway.session_authorities import served_profile_name
    from gateway.session_bot import deliver
    from persistence_assembly import store_location
    from bots.live_delivery import _bot_chat_tip
    home = Path(store_location(authority.persistence.scope)).parent.resolve()
    params = dict(id=key * 32, profile=served_profile_name(home), message=f'beat {key}')
    if session_id is not None:
        params['session_id'] = session_id
    elif pin:
        tip = _bot_chat_tip(home)
        if tip:
            params['session_id'] = tip
    return await deliver(_local_owner(authority), params)


async def _reset_route(headless, session_id):
    """``/new`` in the Bot Chat, once its first turn has settled."""
    import asyncio
    from tests.waiting import async_wait_until
    authority = headless.authority
    await async_wait_until(lambda: headless.executed, timeout=10, interval=.05)
    live = authority.sessions[session_id]
    store = authority.runner.session_store
    for _ in range(200):
        try:
            entry = store.reset_session(live.route)
            break
        except AuthorityRefusal as refused:
            if 'session_busy' not in str(refused):
                raise
            await asyncio.sleep(.05)
    else:
        raise AssertionError('the first Bot Chat turn never settled')
    assert entry is not None and entry.session_id != session_id
    return entry.session_id


@pytest.mark.asyncio
async def test_a_reset_bot_chat_still_admits_a_delivery_pinned_to_its_title_row(headless):
    from tests.waiting import async_wait_until
    first = await _deliver(headless.authority, 'a', pin=False)
    titled = first['session_id']
    current = await _reset_route(headless, titled)
    # The route's live segment moved on; the chat (the title row's id) is what every producer pins.
    entry = headless.authority.runner.session_store.lookup_by_session_key(
        headless.authority.sessions[titled].route)
    assert entry.session_id == current != titled
    second = await _deliver(headless.authority, 'b')  # pinned to the title row, as every producer is
    assert second['status'] == 'queued' and second['session_id'] == titled, second
    await async_wait_until(lambda: len(headless.executed) == 2, timeout=10, interval=.05)
    assert [text for _, _, text in headless.executed] == ['beat a', 'beat b']


@pytest.mark.asyncio
async def test_a_pin_naming_some_other_session_is_still_refused(headless):
    first = await _deliver(headless.authority, 'c', pin=False)
    await _reset_route(headless, first['session_id'])
    with pytest.raises(AuthorityRefusal) as refused:
        await _deliver(headless.authority, 'd', session_id='20990101_000000_deadbe')
    assert str(refused.value.code if hasattr(refused.value, 'code') else refused.value) == 'admission_conflict'
