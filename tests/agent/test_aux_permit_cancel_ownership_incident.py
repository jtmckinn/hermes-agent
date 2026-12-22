"""Default-cap counterexample: cancelling a waiter cannot release another call."""
import asyncio
import threading
import pytest
from agent import auxiliary_client as aux


def test_cancelled_global_waiter_cannot_release_live_holder(monkeypatch):
    async def run():
        waiting = asyncio.Event()
        native_type = threading.BoundedSemaphore
        made = []

        class WitnessedSemaphore(native_type):
            def __init__(self, value):
                super().__init__(value)
                made.append(self)

            def acquire(self, blocking=True, timeout=None):
                acquired = super().acquire(blocking=blocking, timeout=timeout)
                if not blocking and not acquired:
                    waiting.set()
                return acquired

        monkeypatch.setattr(aux.threading, 'BoundedSemaphore', WitnessedSemaphore)
        monkeypatch.setattr(aux, '_get_auxiliary_global_max_concurrency', lambda: 1)
        aux._reset_aux_semaphores()
        holder = aux._acquire_aux_global_permit()
        holder.acquire()
        waiter = aux._acquire_aux_global_permit()
        pending = asyncio.create_task(waiter.acquire_async())
        try:
            await asyncio.wait_for(waiting.wait(), 1)
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
            available = made[0].acquire(blocking=False)
            if available:
                made[0].release()
            assert not available, 'cancelled waiter released another call\'s live token'
        finally:
            pending.cancel()
            holder.release()
            aux._reset_aux_semaphores()

    asyncio.run(run())
