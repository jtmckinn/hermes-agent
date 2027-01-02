"""An abandoned acquisition must not replay as an unexpected acquisition (hermes-sweeper review, Jan 2).

The retry gate keeps ``turn.acquire`` (and the compression lock's ``compression.lock.acquire``)
re-probeable after a busy-writer refusal. That is right while a waiter is still waiting — but when
the wait itself is cancelled or expires (``acquire_turn_lease_waiting`` returns False, and
``turn_facade_lease.admit_durable_turn_lease`` returns before any lease or cleanup exists), a kept
entry lets a later ``flush_token_counts``/``close`` send an acquisition nobody expects to hold.

These tests drive the real SQLite receipt owner: busy -> cancel -> flush asserts no lease row was
acquired and nothing was replayed, and the compression-lock sibling (``agent/compaction/turn/
runtime_bridge.py``) behaves the same for the lock row. The unknown-outcome fence is pinned in the
other direction: after an unanswered send, a later busy answer may NOT retire the entry.
"""
import pytest

from agent.runtime_session_store import WorkerReceiptTimeout, WorkerStoreContention
from tests.persistence_sqlite.workers._runtime_worker import worker  # noqa: F401


def _busy_once(store, operation):
    """The owner answers *operation*'s next send with the wire's busy-writer refusal, then serves
    normally. Returns every ``(operation, sequence)`` sent from here on."""
    owner, sent, busy = store.rpc, [], [True]

    def rpc(method, **params):
        sent.append((params['operation'], params['sequence']))
        if busy and params['operation'] == operation:
            busy.clear()
            raise WorkerStoreContention('storage_unavailable')
        return owner(method, **params)

    store.rpc = rpc
    return sent


def _lease_holders(persistence):
    """Holders of any unexpired turn lease row in the fixture database."""
    import time
    return [row[0] for row in persistence.holder()._read_all(
        'SELECT holder FROM session_turn_leases WHERE expires_at>?', (time.time(),))]


def test_a_cancelled_lease_wait_leaves_no_lease_for_the_end_of_turn_flush(worker):
    """Busy, then the waiter cancels: the refused acquisition is retired, and the end-of-turn
    flush must not replay it into a lease nobody installed cleanup for."""
    persistence, store = worker
    sent = _busy_once(store, 'turn.acquire')
    attempts = {'n': 0}

    def should_abort():
        # Let the first attempt meet the busy writer, then cancel like an agent interrupt.
        attempts['n'] += 1
        return attempts['n'] > 1

    assert not store.acquire_session_turn_lease(
        'owned', 'holder', wait_seconds=30, poll_interval_seconds=0.01,
        should_abort=should_abort, on_contended=lambda: None)
    assert [op for op, _ in sent] == ['turn.acquire']  # only the one refused send ever ran

    assert store.flush_token_counts() is True  # end of turn: the flush must stay silent
    assert [op for op, _ in sent] == ['turn.acquire']  # RED: the flush replayed the abandoned entry
    assert store.journal['pending'] == [] and store.failure is None
    assert _lease_holders(persistence) == []  # RED: the replay claimed a lease
    # And the next real admission still gets in cleanly.
    assert store.try_acquire_session_turn_lease('owned', 'next-turn-holder') is True


def test_a_busy_refused_compression_lock_try_leaves_no_lock_for_later_writes(worker):
    """The runtime-bridge sibling: the compaction attempt's one try met a busy writer and is
    abandoned (the attempt rolls back); a later flush must not commit a lock nobody releases."""
    _, store = worker
    sent = _busy_once(store, 'compression.lock.acquire')
    with pytest.raises(WorkerStoreContention):
        store.try_acquire_compression_lock('owned', 'lease-1')
    assert store.flush_token_counts() is True
    assert [op for op, _ in sent] == ['compression.lock.acquire']  # RED: replayed at flush
    assert store.get_compression_lock_holder('owned') is None  # RED: the replay took the lock
    assert store.try_acquire_compression_lock('owned', 'lease-2') is True  # the lock is free


def test_a_busy_answer_after_an_unanswered_lock_try_keeps_the_fence(worker):
    """The fence direction: an unanswered attempt may still commit, so the entry is NOT retired —
    it stays pending as the exact next thing the replay rules must resolve."""
    _, store = worker
    owner, answers = store.rpc, [WorkerReceiptTimeout('no answer'), WorkerStoreContention('storage_unavailable')]

    def rpc(method, **params):
        if params['operation'] == 'compression.lock.acquire' and answers:
            raise answers.pop(0)
        return owner(method, **params)

    store.rpc = rpc
    with pytest.raises(WorkerStoreContention):
        store.try_acquire_compression_lock('owned', 'lease-1')
    assert answers == []
    assert [entry['operation'] for entry in store.journal['pending']] == ['compression.lock.acquire']
