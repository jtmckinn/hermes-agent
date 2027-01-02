"""Named refusals stay bounded and structural — never an echo of supplied values (sweeper, Jan 2).

``gateway/session_controls._log_refusal`` warns with ``field=... detail=...`` verbatim, so every
guard message a caller can shape lands in the gateway warning log. The old guards echoed the raw
unsupported ``role`` value and entire unknown-key lists; the repair keeps the check *named* (the
first offending key lives in ``field`` — what made run 2014 attributable) while the rest survives
only as a count. These tests drive the real owner guards through the worker store and tie the
result back to the warning line through ``_log_refusal`` itself.
"""
import logging

import pytest

from gateway.session_controls import _log_refusal
from persistence.core.errors import AuthorityRefusal
from persistence.sqlite.workers import _context
from tests.persistence_sqlite.workers._runtime_worker import worker  # noqa: F401

ROLE_SENTINEL = 'ROLE-SENTINEL-untrusted-caller-value'


def test_a_refused_role_names_the_check_without_echoing_the_value(worker, caplog):
    _, store = worker
    with caplog.at_level(logging.WARNING):
        with pytest.raises(AuthorityRefusal) as refusal:
            store.append_messages_batch('owned', [{'role': ROLE_SENTINEL, 'content': 'c'}])
    assert refusal.value.reason == 'invalid_params'
    assert refusal.value.field == 'messages[0].role'
    assert ROLE_SENTINEL not in refusal.value.detail
    assert ROLE_SENTINEL not in caplog.text  # the store's own refusal warning
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger='gateway.session_controls'):
        _log_refusal('test-profile', 'worker.persist', refusal.value)
    line = next(record.getMessage() for record in caplog.records
                if 'worker.persist refused' in record.getMessage())
    assert 'field=messages[0].role' in line
    assert ROLE_SENTINEL not in line and ROLE_SENTINEL not in caplog.text


def test_unknown_message_keys_are_named_beyond_the_first_only_as_a_count(worker, caplog):
    _, store = worker
    with caplog.at_level(logging.WARNING):
        with pytest.raises(AuthorityRefusal) as refusal:
            store.append_messages_batch('owned', [{'role': 'user', 'content': 'c',
                                                   'alpha_key': 1, 'bravo_key': 2, 'charlie_key': 3}])
    assert refusal.value.field == 'messages[0].alpha_key'  # the first offender is named
    assert refusal.value.detail == '3 unknown message fields'  # counts, not a list
    for echo in ('bravo_key', 'charlie_key'):
        assert echo not in refusal.value.detail
        assert echo not in caplog.text


def test_a_stale_owner_sidecar_refusal_names_the_key_and_counts_the_rest(worker, monkeypatch, caplog):
    from agent.runtime_session_store import WorkerPersistenceError

    _, store = worker
    monkeypatch.setattr(_context, 'SIDECAR_KEYS', frozenset({'_usage_anchor'}))
    with caplog.at_level(logging.WARNING):
        with pytest.raises(WorkerPersistenceError, match='_fallback_probe_at') as refusal:
            store.patch_session_model_config('owned', {'_fallback_probe_at': 1.0, '_zeta_key': 2})
    message = str(refusal.value) + caplog.text
    assert '+1 more' in message  # the list survives as a count
    assert '_zeta_key' not in message  # ...never as an echo of the caller's key
    assert store.failure is None  # still origin-aware: the released sidecar latches nothing


def test_a_closed_payload_guard_counts_extra_keys_instead_of_listing_them(worker):
    _, store = worker
    with pytest.raises(AuthorityRefusal) as refusal:
        store._apply('compression.lock.acquire',
                     {'holder': 'h', 'ttl_seconds': 300.0, 'aaa_bad': 1, 'zzz_bad': 2})
    assert refusal.value.field == 'payload.aaa_bad'
    assert 'zzz_bad' not in refusal.value.detail
    assert '2 unexpected' in refusal.value.detail
