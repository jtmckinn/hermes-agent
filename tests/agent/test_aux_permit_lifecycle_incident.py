"""Auxiliary ownership, task-queue cancellation, and stream cleanup regressions.
No provider calls; events witness task-pool wait before cancellation.
"""
import asyncio
import threading
from unittest.mock import Mock
import pytest
from agent import auxiliary_client as aux

@pytest.fixture(autouse=True)
def isolated_pools(monkeypatch):
    aux._reset_aux_semaphores()
    monkeypatch.setattr(aux, '_get_auxiliary_global_max_concurrency', lambda: 1)
    monkeypatch.setattr(aux, '_get_task_max_concurrency', lambda task: None)
    yield
    aux._reset_aux_semaphores()

def test_each_call_owns_its_global_token(monkeypatch):
    monkeypatch.setattr(aux, '_get_auxiliary_global_max_concurrency', lambda: 2)
    first = aux._acquire_aux_global_permit()
    second = aux._acquire_aux_global_permit()
    first.acquire()
    second.acquire()
    first.release()
    second.release()
    async def check():
        a = aux._acquire_aux_global_permit()
        b = aux._acquire_aux_global_permit()
        try:
            await asyncio.wait_for(a.acquire_async(), 0.5)
            await asyncio.wait_for(b.acquire_async(), 0.5)
        finally:
            b.release()
            a.release()
    asyncio.run(check())

def test_task_queue_does_not_hold_compaction_global_slot(monkeypatch):
    entered, unblock = threading.Event(), threading.Event()
    failures = []
    class TaskPool:
        def acquire(self, timeout=None):
            entered.set()
            return unblock.wait(timeout)
        def release(self):
            pass
    monkeypatch.setattr(aux, '_acquire_sync_aux_semaphore', lambda task: TaskPool() if task == 'review' else None)
    monkeypatch.setattr(aux, '_call_llm_impl', lambda **kw: 'done')
    def low():
        try:
            aux.call_llm('review', messages=[])
        except BaseException as exc:
            failures.append(exc)
    thread = threading.Thread(target=low)
    thread.start()
    assert entered.wait(2)
    async def compaction():
        permit = aux._acquire_aux_global_permit()
        try:
            await asyncio.wait_for(permit.acquire_async(), 0.5)
        finally:
            permit.release()
    try:
        asyncio.run(compaction())
    finally:
        unblock.set()
        thread.join(3)
    assert not thread.is_alive()
    assert not failures

def test_cancel_at_actual_task_pool_wait_conserves_global_slot(monkeypatch):
    async def run():
        entered = asyncio.Event()
        class TaskPool:
            async def acquire(self):
                entered.set()
                await asyncio.Event().wait()
            def release(self):
                pytest.fail('never-acquired task token released')
        monkeypatch.setattr(aux, '_acquire_async_aux_semaphore', lambda task: TaskPool())
        transport = Mock()
        monkeypatch.setattr(aux, '_async_call_llm_impl', transport)
        worker = asyncio.create_task(aux.async_call_llm('review', messages=[]))
        await asyncio.wait_for(entered.wait(), 2)
        worker.cancel()
        with pytest.raises(asyncio.CancelledError):
            await worker
        transport.assert_not_called()
        probe = aux._acquire_aux_global_permit()
        try:
            await asyncio.wait_for(probe.acquire_async(), 0.5)
        finally:
            probe.release()
    asyncio.run(run())

@pytest.mark.parametrize('consume', ['none', 'partial', 'all', 'error'])
def test_stream_close_releases_slots_even_before_first_next(monkeypatch, consume):
    class Stream:
        closed = 0
        emitted = 0
        def __iter__(self):
            return self
        def __next__(self):
            if consume == 'error':
                raise RuntimeError('offline transport failure')
            if self.emitted == 2:
                raise StopIteration
            self.emitted += 1
            return self.emitted
        def close(self):
            self.closed += 1
    provider = Stream()
    task = threading.BoundedSemaphore(1)
    monkeypatch.setattr(aux, '_acquire_sync_aux_semaphore', lambda name: task)
    monkeypatch.setattr(aux, '_call_llm_impl', lambda **kwargs: provider)
    result = aux.call_llm('review', messages=[], stream=True)
    assert not task.acquire(blocking=False)
    if consume == 'partial':
        assert next(result) == 1
    elif consume == 'all':
        assert list(result) == [1, 2]
    elif consume == 'error':
        with pytest.raises(RuntimeError, match='offline transport failure'):
            next(result)
    result.close()
    result.close()
    assert provider.closed == 1
    assert task.acquire(blocking=False)
    task.release()
    probe = aux._acquire_aux_global_permit()
    assert probe._sem.acquire(blocking=False)
    probe._sem.release()
