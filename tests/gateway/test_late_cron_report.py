"""A cron report that waited in a busy Bot Chat says so when its turn starts (t_8212cef0).

An 11:20 failure page was admitted at 13:30 on 2026-12-20, after the fault had recovered, and read
exactly like a live one. The run time rides the producer's header; the wait is added at turn start,
and the stored admission and receipt keep the exact text the producer sent.
"""
import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from cron.scheduler_delivery import bot_chat_message
from gateway.session_finite import execute_finite_admission as real_execute
from tests.gateway import test_session_bot_retry as retry_suite
from tests.gateway.test_session_bot_retry import KEY, _admissions, _settle_quietly

bot = retry_suite.bot  # a real authority, FIFO and Bot Chat

RUN = datetime(2026, 12, 20, 11, 20, 23, tzinfo=timezone(timedelta(hours=-5)))


def report(ran_at=RUN, body='disk pressure', name='detector'):
    return bot_chat_message({'id': 'j', 'name': name, 'execution_id': 'c90d27db',
                             '_report_ran_at': ran_at.isoformat(timespec='seconds')}, body)


async def _run_turn(bot, monkeypatch, message):
    """Deliver through the real door and drain; what the runner was handed, and the stored row."""
    from gateway.session_bot import deliver
    seen = []

    async def handle(event):
        seen.append(event.text)
        return 'ok'

    monkeypatch.setattr('gateway.session_finite.execute_finite_admission', real_execute)
    bot.authority.runner._handle_message = handle
    await deliver(bot.connection, dict(id=KEY, profile='default', message=message))
    from tests.waiting import async_wait_until
    await async_wait_until(lambda: seen, timeout=10, what='the delivered turn to start')
    await _settle_quietly(bot)
    return seen, _admissions(bot)[0]


@pytest.mark.asyncio
async def test_a_report_that_waited_is_marked_late_and_its_stored_text_is_untouched(bot, monkeypatch):
    from bots.live_delivery import read_delivery_result
    from hermes_time import now
    message = report(now() - timedelta(hours=2, minutes=10, seconds=5))
    seen, row = await _run_turn(bot, monkeypatch, message)
    assert len(seen) == 1 and '2h 10m after the run' in seen[0], seen
    assert seen[0].startswith('[Cronjob "detector" output (execution c90d27db), run at ')
    assert seen[0].endswith('\n\ndisk pressure')
    assert row['payload']['text'] == message
    receipt = await asyncio.to_thread(read_delivery_result, bot.home, KEY)
    assert receipt['message'] == message


@pytest.mark.asyncio
async def test_a_prompt_report_reaches_its_turn_verbatim(bot, monkeypatch):
    from hermes_time import now
    message = report(now() - timedelta(seconds=30))
    seen, _row = await _run_turn(bot, monkeypatch, message)
    assert seen == [message]


def test_the_retry_of_a_late_report_is_marked_too():
    from gateway.late_report import note_late_report
    assert '45m after the run' in note_late_report(report(), f'bot:{KEY}:retry', now=RUN + timedelta(minutes=45))


@pytest.mark.parametrize('text, request_id', [
    ('Message from a teammate', 'bot:' + KEY),
    ('quoting [Cronjob "x" output (execution a), run at 2026-12-20T11:20:23-05:00 — y]\n\nz', 'bot:' + KEY),
    (bot_chat_message({'id': 'j', 'name': 'old build', 'execution_id': 'e'}, 'body'), 'bot:' + KEY),
    (report().replace('2026-12-20T11:20:23-05:00', 'garbage'), 'bot:' + KEY),
    (report().replace('-05:00', ''), 'bot:' + KEY),
    (report(), 'typed-by-a-human'),
    (None, 'bot:' + KEY),
])
def test_anything_but_a_stamped_cron_delivery_is_left_alone(text, request_id):
    from gateway.late_report import note_late_report
    assert note_late_report(text, request_id, now=RUN + timedelta(days=1)) == text


@pytest.mark.asyncio
async def test_a_queued_cron_report_can_be_withdrawn_by_its_delivery_id(bot, monkeypatch):
    """The supported drain for a queued copy: ``bot_relay.cancel`` without an ``author_id``."""
    from gateway.session_controls import AuthorityConnection
    from gateway.session_bot import deliver
    from gateway.session_bot_cancel import cancel
    from tests.waiting import async_wait_until
    gate, started = asyncio.Event(), []

    async def held(authority, ref, row):
        started.append(row['request_id'])
        await gate.wait()
        return 'pong'

    monkeypatch.setattr('gateway.session_finite.execute_finite_admission', held)
    # One local principal delivers and withdraws, as every process of the owning user does.
    connection = AuthorityConnection(bot.authority, None, {'user_id': 'owner'}, operator=True)
    second = 'd' * 32
    await deliver(connection, dict(id=KEY, profile='default', message=report(body='one')))
    await async_wait_until(lambda: started, timeout=10, what='the first report to occupy the chat')
    await deliver(connection, dict(id=second, profile='default', message=report(body='two')))
    answer = await cancel(connection, dict(id=second, profile='default'))
    gate.set()
    await _settle_quietly(bot)
    assert answer == {'delivery_id': second, 'status': 'cancelled', 'receipt_status': 'cancelled'}
    assert started == ['bot:' + KEY]
    from bots.live_delivery import read_delivery_result
    assert (await asyncio.to_thread(read_delivery_result, bot.home, second))['withdrawn'] is True
