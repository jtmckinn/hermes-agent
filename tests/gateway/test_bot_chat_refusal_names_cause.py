"""A refused Bot Chat delivery tells its sender which check fired.

A bare ``admission_conflict`` was diagnosed as a saturated queue for three days (2026-12-14 .. 12-17), and
a bare ``queue_full`` left the sender retrying blind. The wire code is unchanged;
the cause rides in ``error.data``, and a receipt keeps the moment it was admitted.
"""
import logging
import time

import pytest

from gateway.session_controls import _log_refusal, _refusal_data
from hermes_cli.gateway_client import rpc_error
from persistence.authority.vocabulary import ADMISSION_QUEUE_MAX
from persistence.core.errors import AuthorityRefusal

pytest_plugins = ['tests.gateway.test_session_bot_retry']


def _wire(exc):
    """The refusal as the sending client receives it."""
    return rpc_error({'code': 4000, 'message': exc.reason, 'data': _refusal_data(exc)})


def _fill(bot, count):
    for i in range(count):
        bot.authority.persistence.admissions.admit(epoch=bot.authority.epoch, principal_id='uid:1000',
            session_id=bot.chat, request_id=f'fill{i}', payload={'text': f'f{i}'})


async def _send(bot, key, message='ping', **extra):
    from gateway.session_bot import deliver
    return await deliver(bot.connection, dict(id=key * 32, profile='default', message=message, **extra))


@pytest.mark.asyncio
async def test_queue_full_reports_depth_and_the_oldest_wait(bot, monkeypatch):
    from bots import live_delivery
    bot.authority._schedule = lambda ref: None
    await _send(bot, 'a')
    receipt = live_delivery.read_delivery_result(bot.home, 'a' * 32)
    assert abs(receipt['admitted_at'] - time.time()) < 60
    live_delivery._write(live_delivery._root(bot.home) / f"{'a' * 32}.json",
                         {**receipt, 'admitted_at': time.time() - 7200})
    _fill(bot, ADMISSION_QUEUE_MAX - 1)
    with pytest.raises(AuthorityRefusal) as refused:
        await _send(bot, 'b', 'pong')
    error = _wire(refused.value)
    assert str(error) == 'queue_full'
    assert error.data['queue_depth'] == ADMISSION_QUEUE_MAX
    assert 7200 <= error.data['oldest_queued_seconds'] < 7260
    assert live_delivery.read_delivery_result(bot.home, 'b' * 32) is None  # the same-id retry still admits


@pytest.mark.asyncio
async def test_queue_full_without_a_dated_delivery_omits_the_age(bot):
    bot.authority._schedule = lambda ref: None
    _fill(bot, ADMISSION_QUEUE_MAX)
    with pytest.raises(AuthorityRefusal) as refused:
        await _send(bot, 'b')
    data = _wire(refused.value).data
    assert data['queue_depth'] == ADMISSION_QUEUE_MAX and 'oldest_queued_seconds' not in data


@pytest.mark.asyncio
async def test_a_failing_description_never_replaces_the_refusal(bot, monkeypatch):
    import gateway.session_bot as session_bot
    bot.authority._schedule = lambda ref: None
    await _send(bot, 'a')
    _fill(bot, ADMISSION_QUEUE_MAX - 1)
    real = session_bot.read_receipt

    async def broken(home, key):
        if key == 'a' * 32:
            raise OSError('mailbox gone')
        return await real(home, key)
    monkeypatch.setattr(session_bot, 'read_receipt', broken)
    with pytest.raises(AuthorityRefusal, match='^queue_full$'):
        await _send(bot, 'b', 'pong')


@pytest.mark.asyncio
async def test_a_stale_pin_and_a_reused_id_are_told_apart_from_a_full_queue(bot):
    bot.authority._schedule = lambda ref: None
    with pytest.raises(AuthorityRefusal) as pin:
        await _send(bot, 'c', session_id='20990101_000000_deadbe')
    await _send(bot, 'd', 'first')
    with pytest.raises(AuthorityRefusal) as reused:
        await _send(bot, 'd', 'second')
    pin, reused = _wire(pin.value), _wire(reused.value)
    assert str(pin) == 'admission_conflict'  # ``_pin_conflict`` names a proven reset; others stay unnamed
    assert (str(reused), reused.data['field']) == ('admission_conflict', 'delivery_id')
    assert 'queue_depth' not in pin.data


def test_a_described_full_queue_stays_out_of_the_error_log(caplog):
    with caplog.at_level(logging.INFO, logger='gateway.session_controls'):
        _log_refusal('default', 'bot_relay.deliver', AuthorityRefusal('queue_full', detail='32 inputs queued'))
        _log_refusal('default', 'bot_relay.deliver', AuthorityRefusal('admission_conflict', field='session_id'))
    assert [r.levelno for r in caplog.records] == [logging.INFO, logging.WARNING]


def test_cron_log_cause_reads_both_sides_of_the_wire():
    from cron.scheduler_delivery import _refusal_cause
    refusal = AuthorityRefusal('queue_full', detail='32 inputs queued')
    assert _refusal_cause(refusal) == _refusal_cause(_wire(refusal)) == ': 32 inputs queued'
    assert _refusal_cause(ValueError('x')) == ''
