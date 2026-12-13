"""Tests for concurrency limiting on auxiliary LLM calls (#23324).

Two layers, by design:
- ``auxiliary.<task>.max_concurrency`` — per-task caps (home/loop-keyed tables).
- ``auxiliary.max_concurrency`` — ONE shared ceiling across ALL tasks, both
  sync/async entry points, the vision task's LLM request, and every event loop
  in the process. Default 1 serializes auxiliary traffic; effective ceiling is
  min(per-task, shared).
"""

import asyncio
import threading
import time
from unittest.mock import MagicMock, AsyncMock, patch

import pytest

from agent.auxiliary_client import (
    call_llm,
    async_call_llm,
    _acquire_sync_aux_semaphore,
    _acquire_async_aux_semaphore,
    _get_task_max_concurrency,
    _reset_aux_semaphores,
)


@pytest.fixture(autouse=True)
def _clean_semaphore_cache():
    _reset_aux_semaphores()
    yield
    _reset_aux_semaphores()


class TestGetTaskMaxConcurrency:


    def test_does_not_reuse_vision_cpu_limit_for_llm_calls(self):
        with patch(
            "agent.auxiliary_client._get_auxiliary_task_config",
            return_value={"max_concurrency": 1},
        ):
            assert _get_task_max_concurrency("vision") is None

    def test_returns_int_when_configured(self):
        with patch(
            "agent.auxiliary_client._get_auxiliary_task_config",
            return_value={"max_concurrency": 3},
        ):
            assert _get_task_max_concurrency("compression") == 3

    def test_returns_none_for_non_numeric(self):
        with patch(
            "agent.auxiliary_client._get_auxiliary_task_config",
            return_value={"max_concurrency": "not-a-number"},
        ):
            assert _get_task_max_concurrency("compression") is None

    def test_returns_none_for_zero_or_negative(self):
        with patch(
            "agent.auxiliary_client._get_auxiliary_task_config",
            return_value={"max_concurrency": 0},
        ):
            assert _get_task_max_concurrency("compression") is None
        with patch(
            "agent.auxiliary_client._get_auxiliary_task_config",
            return_value={"max_concurrency": -2},
        ):
            assert _get_task_max_concurrency("compression") is None


class TestSemaphoreCache:
    def test_sync_returns_none_when_unset(self):
        with patch(
            "agent.auxiliary_client._get_auxiliary_task_config", return_value={}
        ):
            assert _acquire_sync_aux_semaphore("title_generation") is None




    def test_async_returns_none_with_no_running_loop(self):
        with patch(
            "agent.auxiliary_client._get_auxiliary_task_config",
            return_value={"max_concurrency": 2},
        ):
            # Called outside an asyncio loop — should bail rather than crash.
            assert _acquire_async_aux_semaphore("compression") is None


class TestSyncCallEnforcesLimit:
    def test_call_llm_caps_concurrent_inflight(self):
        limit = 2
        n_callers = 6

        active = 0
        max_active = 0
        lock = threading.Lock()

        def fake_create(**kwargs):
            nonlocal active, max_active
            with lock:
                active += 1
                max_active = max(max_active, active)
            try:
                time.sleep(0.05)
            finally:
                with lock:
                    active -= 1
            return MagicMock()

        client = MagicMock()
        client.base_url = "https://example.test/v1"
        client.chat.completions.create.side_effect = fake_create

        with (
            patch(
                "agent.auxiliary_client._resolve_task_provider_model",
                return_value=("openrouter", "test-model", None, None, None),
            ),
            patch(
                "agent.auxiliary_client._get_cached_client",
                return_value=(client, "test-model"),
            ),
            patch(
                "agent.auxiliary_client._validate_llm_response",
                side_effect=lambda resp, _task, **_kwargs: resp,
            ),
            patch(
                "agent.auxiliary_client._get_auxiliary_task_config",
                return_value={"max_concurrency": limit},
            ),
            patch(
                "agent.auxiliary_client._get_auxiliary_global_max_concurrency",
                return_value=None,
                create=True,
            ),
        ):
            threads = [
                threading.Thread(
                    target=lambda: call_llm(
                        task="title_generation",
                        messages=[{"role": "user", "content": "hi"}],
                    )
                )
                for _ in range(n_callers)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5)

        assert max_active <= limit, f"observed {max_active} > limit {limit}"
        assert client.chat.completions.create.call_count == n_callers


    def test_semaphore_released_on_exception(self):
        """Errors inside call_llm must release the semaphore so the next call proceeds."""
        client = MagicMock()
        client.base_url = "https://example.test/v1"
        client.chat.completions.create.side_effect = RuntimeError("boom")

        with (
            patch(
                "agent.auxiliary_client._resolve_task_provider_model",
                return_value=("openrouter", "test-model", None, None, None),
            ),
            patch(
                "agent.auxiliary_client._get_cached_client",
                return_value=(client, "test-model"),
            ),
            patch(
                "agent.auxiliary_client._validate_llm_response",
                side_effect=lambda resp, _task, **_kwargs: resp,
            ),
            patch(
                "agent.auxiliary_client._get_auxiliary_task_config",
                return_value={"max_concurrency": 1},
            ),
        ):
            for _ in range(3):
                with pytest.raises(RuntimeError, match="boom"):
                    call_llm(
                        task="title_generation",
                        messages=[{"role": "user", "content": "hi"}],
                    )

    def test_stream_holds_permit_until_consumed_and_preserves_options(self):
        client = MagicMock()
        client.base_url = "https://example.test/v1"
        client.chat.completions.create.side_effect = [iter(["chunk"]), MagicMock()]
        second_call_started = threading.Event()

        def make_second_call():
            second_call_started.set()
            call_llm(
                task="compression",
                messages=[{"role": "user", "content": "second"}],
            )

        with (
            patch(
                "agent.auxiliary_client._resolve_task_provider_model",
                return_value=("openrouter", "test-model", None, None, None),
            ),
            patch(
                "agent.auxiliary_client._get_cached_client",
                return_value=(client, "test-model"),
            ),
            patch(
                "agent.auxiliary_client._validate_llm_response",
                side_effect=lambda response, _task, **_kwargs: response,
            ),
            patch(
                "agent.auxiliary_client._get_auxiliary_task_config",
                return_value={"max_concurrency": 1},
            ),
            patch(
                "agent.auxiliary_client._get_auxiliary_global_max_concurrency",
                return_value=None,
                create=True,
            ),
        ):
            stream = call_llm(
                task="compression",
                messages=[{"role": "user", "content": "first"}],
                stream=True,
                stream_options={"include_usage": True},
            )
            thread = threading.Thread(target=make_second_call)
            thread.start()
            assert second_call_started.wait(timeout=1)
            time.sleep(0.05)
            assert client.chat.completions.create.call_count == 1
            assert list(stream) == ["chunk"]
            thread.join(timeout=1)

        assert not thread.is_alive()
        assert client.chat.completions.create.call_count == 2
        assert client.chat.completions.create.call_args_list[0].kwargs["stream"] is True
        assert client.chat.completions.create.call_args_list[0].kwargs["stream_options"] == {
            "include_usage": True
        }



class TestAsyncCallEnforcesLimit:
    @pytest.mark.asyncio
    async def test_async_call_llm_caps_concurrent_inflight(self):
        limit = 2
        n_callers = 6

        active = 0
        max_active = 0

        async def fake_create(**kwargs):
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            try:
                await asyncio.sleep(0.05)
            finally:
                active -= 1
            return MagicMock()

        client = MagicMock()
        client.base_url = "https://example.test/v1"
        client.chat.completions.create = AsyncMock(side_effect=fake_create)

        with (
            patch(
                "agent.auxiliary_client._resolve_task_provider_model",
                return_value=("openrouter", "test-model", None, None, None),
            ),
            patch(
                "agent.auxiliary_client._get_cached_client",
                return_value=(client, "test-model"),
            ),
            patch(
                "agent.auxiliary_client._validate_llm_response",
                side_effect=lambda resp, _task, **_kwargs: resp,
            ),
            patch(
                "agent.auxiliary_client._get_auxiliary_task_config",
                return_value={"max_concurrency": limit},
            ),
            patch(
                "agent.auxiliary_client._get_auxiliary_global_max_concurrency",
                return_value=None,
                create=True,
            ),
        ):
            await asyncio.gather(*[
                async_call_llm(
                    task="compression",
                    messages=[{"role": "user", "content": "hi"}],
                )
                for _ in range(n_callers)
            ])

        assert max_active <= limit, f"observed {max_active} > limit {limit}"
        assert client.chat.completions.create.await_count == n_callers

    @pytest.mark.asyncio
    async def test_async_semaphore_released_on_exception(self):
        client = MagicMock()
        client.base_url = "https://example.test/v1"
        client.chat.completions.create = AsyncMock(side_effect=RuntimeError("boom"))

        with (
            patch(
                "agent.auxiliary_client._resolve_task_provider_model",
                return_value=("openrouter", "test-model", None, None, None),
            ),
            patch(
                "agent.auxiliary_client._get_cached_client",
                return_value=(client, "test-model"),
            ),
            patch(
                "agent.auxiliary_client._validate_llm_response",
                side_effect=lambda resp, _task, **_kwargs: resp,
            ),
            patch(
                "agent.auxiliary_client._get_auxiliary_task_config",
                return_value={"max_concurrency": 1},
            ),
        ):
            for _ in range(3):
                with pytest.raises(RuntimeError, match="boom"):
                    await async_call_llm(
                        task="compression",
                        messages=[{"role": "user", "content": "hi"}],
                    )


class _InflightTracker:
    """Counts simultaneous in-flight fake LLM calls across threads and loops."""

    def __init__(self, hold: float = 0.06):
        self.hold = hold
        self.active = 0
        self.max_active = 0
        self.calls = 0
        self._lock = threading.Lock()

    def _enter(self):
        with self._lock:
            self.active += 1
            self.calls += 1
            self.max_active = max(self.max_active, self.active)

    def _exit(self):
        with self._lock:
            self.active -= 1

    def create(self, **kwargs):
        self._enter()
        try:
            time.sleep(self.hold)
        finally:
            self._exit()
        return MagicMock()

    async def acreate(self, **kwargs):
        self._enter()
        try:
            await asyncio.sleep(self.hold)
        finally:
            self._exit()
        return MagicMock()


def _shared_layer_patches(tracker, *, task_cfg=None, global_limit=1, create=None):
    """Patch the routing/config seams so ONLY the shared ceiling limits traffic.
    Returns one context manager (an EnterStack) so callers can enter every seam at once."""
    import contextlib

    client = MagicMock()
    client.base_url = "https://example.test/v1"
    if create is not None:
        client.chat.completions.create = create
    else:
        client.chat.completions.create = tracker.create
    stack = contextlib.ExitStack()
    for cm in (
        patch(
            "agent.auxiliary_client._resolve_task_provider_model",
            return_value=("openrouter", "test-model", None, None, None),
        ),
        patch(
            "agent.auxiliary_client._get_cached_client",
            return_value=(client, "test-model"),
        ),
        # Vision LLM calls resolve through their own provider chain; route it to
        # the same fake client so a vision call exercises the ceiling like any task.
        patch(
            "agent.auxiliary_client.resolve_vision_provider_client",
            return_value=("openrouter", client, "test-model"),
        ),
        patch(
            "agent.auxiliary_client._validate_llm_response",
            side_effect=lambda resp, _task, **_kwargs: resp,
        ),
        patch(
            "agent.auxiliary_client._get_auxiliary_task_config",
            return_value=task_cfg if task_cfg is not None else {},
        ),
        patch(
            "agent.auxiliary_client._get_auxiliary_global_max_concurrency",
            return_value=global_limit,
            create=True,
        ),
    ):
        stack.enter_context(cm)
    return stack


class TestSharedGlobalCeiling:
    """``auxiliary.max_concurrency``: ONE ceiling shared across tasks, the sync
    and async entry points, vision's LLM request, and every event loop in the
    process. Tests import the new seam inside the function bodies so each test
    is absence-red on the base revision instead of failing collection."""

    # ── resolver semantics ────────────────────────────────────────────────

    def test_default_is_serialized_when_key_absent(self):
        from agent.auxiliary_client import _get_auxiliary_global_max_concurrency

        with patch(
            "agent.auxiliary_client._get_auxiliary_section", return_value={}, create=True
        ):
            assert _get_auxiliary_global_max_concurrency() == 1

    def test_malformed_value_falls_back_to_serialized_default(self):
        from agent.auxiliary_client import _get_auxiliary_global_max_concurrency

        with patch(
            "agent.auxiliary_client._get_auxiliary_section",
            return_value={"max_concurrency": "not-a-number"},
            create=True,
        ):
            assert _get_auxiliary_global_max_concurrency() == 1

    def test_numeric_string_is_accepted(self):
        # `hermes config set auxiliary.max_concurrency 2` may store a string.
        from agent.auxiliary_client import _get_auxiliary_global_max_concurrency

        with patch(
            "agent.auxiliary_client._get_auxiliary_section",
            return_value={"max_concurrency": "3"},
            create=True,
        ):
            assert _get_auxiliary_global_max_concurrency() == 3

    def test_explicit_value_used(self):
        from agent.auxiliary_client import _get_auxiliary_global_max_concurrency

        with patch(
            "agent.auxiliary_client._get_auxiliary_section",
            return_value={"max_concurrency": 4},
            create=True,
        ):
            assert _get_auxiliary_global_max_concurrency() == 4

    def test_zero_or_negative_disables_shared_ceiling(self):
        from agent.auxiliary_client import _get_auxiliary_global_max_concurrency

        for raw in (0, -3):
            with patch(
                "agent.auxiliary_client._get_auxiliary_section",
                return_value={"max_concurrency": raw},
                create=True,
            ):
                assert _get_auxiliary_global_max_concurrency() is None

    def test_shared_permit_rebuilt_when_limit_changes(self):
        from agent.auxiliary_client import _acquire_aux_global_permit

        with patch(
            "agent.auxiliary_client._get_auxiliary_global_max_concurrency",
            return_value=2,
            create=True,
        ):
            permit_a = _acquire_aux_global_permit()
            permit_a.release()
        with patch(
            "agent.auxiliary_client._get_auxiliary_global_max_concurrency",
            return_value=3,
            create=True,
        ):
            permit_b = _acquire_aux_global_permit()
            permit_b.release()
        assert permit_a is not permit_b

    def test_reset_aux_semaphores_clears_shared_permit(self):
        from agent.auxiliary_client import (
            _acquire_aux_global_permit,
            _reset_aux_semaphores,
        )

        with patch(
            "agent.auxiliary_client._get_auxiliary_global_max_concurrency",
            return_value=1,
            create=True,
        ):
            permit_a = _acquire_aux_global_permit()
            permit_a.release()
            _reset_aux_semaphores()
            permit_b = _acquire_aux_global_permit()
            permit_b.release()
        assert permit_a is not permit_b

    # ── behaviour: one ceiling across mixed traffic ───────────────────────

    def test_sync_calls_across_tasks_share_one_permit(self):
        # No per-task caps at all — including vision, whose LLM request is
        # exempt from the per-task cap but must queue behind the shared one.
        from agent.auxiliary_client import call_llm

        tracker = _InflightTracker()
        with _shared_layer_patches(tracker, global_limit=1):
            threads = [
                threading.Thread(
                    target=call_llm,
                    kwargs={
                        "task": task,
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                )
                for task in ("compression", "title_generation", "vision")
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10)
        assert tracker.calls == 3
        assert tracker.max_active == 1, (
            f"observed {tracker.max_active} concurrent aux calls > shared limit 1"
        )

    def test_shared_ceiling_clamps_below_per_task_limit(self):
        # Effective ceiling is min(per-task, shared): per-task 3 must not
        # outrank the shared 1.
        from agent.auxiliary_client import call_llm

        tracker = _InflightTracker()
        with _shared_layer_patches(
            tracker, task_cfg={"max_concurrency": 3}, global_limit=1,
        ):
            threads = [
                threading.Thread(
                    target=call_llm,
                    kwargs={
                        "task": "compression",
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                )
                for _ in range(4)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10)
        assert tracker.calls == 4
        assert tracker.max_active == 1

    @pytest.mark.asyncio
    async def test_async_calls_share_one_permit(self):
        from agent.auxiliary_client import async_call_llm

        tracker = _InflightTracker()

        async def create(**kwargs):
            return await tracker.acreate(**kwargs)

        client = MagicMock()
        client.base_url = "https://example.test/v1"
        client.chat.completions.create = AsyncMock(side_effect=create)

        with _shared_layer_patches(tracker, global_limit=1, create=client.chat.completions.create):
            await asyncio.gather(*[
                async_call_llm(
                    task=task,
                    messages=[{"role": "user", "content": "hi"}],
                )
                for task in ("compression", "title_generation", "session_naming")
            ])
        assert tracker.calls == 3
        assert tracker.max_active == 1

    def test_sync_and_async_share_one_permit(self):
        # One sync worker thread and one event-loop thread issuing aux calls
        # simultaneously must still serialize through the single permit.
        from agent.auxiliary_client import async_call_llm, call_llm

        tracker = _InflightTracker(hold=0.08)
        start = threading.Barrier(3, timeout=10)

        sync_client = MagicMock()
        sync_client.base_url = "https://example.test/v1"
        sync_client.chat.completions.create = tracker.create

        async_client = MagicMock()
        async_client.base_url = "https://example.test/v1"

        async def acreate(**kwargs):
            return await tracker.acreate(**kwargs)

        async_client.chat.completions.create = AsyncMock(side_effect=acreate)

        def sync_call():
            start.wait()
            call_llm(
                task="compression",
                messages=[{"role": "user", "content": "hi"}],
            )

        def loop_call(client):
            async def main():
                await async_call_llm(
                    task="vision",
                    messages=[{"role": "user", "content": "hi"}],
                )

            start.wait()
            asyncio.run(main())

        with (
            patch(
                "agent.auxiliary_client._resolve_task_provider_model",
                return_value=("openrouter", "test-model", None, None, None),
            ),
            patch(
                "agent.auxiliary_client._get_auxiliary_task_config",
                return_value={},
            ),
            patch(
                "agent.auxiliary_client._get_auxiliary_global_max_concurrency",
                return_value=1,
                create=True,
            ),
            patch(
                "agent.auxiliary_client._validate_llm_response",
                side_effect=lambda resp, _task, **_kwargs: resp,
            ),
            patch(
                "agent.auxiliary_client._get_cached_client",
                side_effect=lambda *a, **k: (
                    (async_client, "test-model")
                    if threading.current_thread().name.startswith("loop-")
                    else (sync_client, "test-model")
                ),
            ),
            # Vision resolves through its own provider chain; route it to the
            # async client so the loop thread's vision call exercises the ceiling.
            patch(
                "agent.auxiliary_client.resolve_vision_provider_client",
                side_effect=lambda **_kw: ("openrouter", async_client, "test-model"),
            ),
        ):
            t1 = threading.Thread(target=sync_call)
            t2 = threading.Thread(target=sync_call)
            t3 = threading.Thread(target=loop_call, args=(async_client,), name="loop-1")
            for t in (t1, t2, t3):
                t.start()
            for t in (t1, t2, t3):
                t.join(timeout=15)
        assert tracker.calls == 3
        assert tracker.max_active == 1

    def test_permit_is_shared_across_event_loops(self):
        # Two separate asyncio.run loops (as gateway profiles/threads run) see
        # ONE count — this is why the permit is a loop-agnostic threading
        # semaphore, not an asyncio.Semaphore.
        from agent.auxiliary_client import async_call_llm

        tracker = _InflightTracker(hold=0.08)

        async def acreate(**kwargs):
            return await tracker.acreate(**kwargs)

        client = MagicMock()
        client.base_url = "https://example.test/v1"
        client.chat.completions.create = AsyncMock(side_effect=acreate)

        start = threading.Barrier(2)

        def loop_call():
            async def main():
                await async_call_llm(
                    task="compression",
                    messages=[{"role": "user", "content": "hi"}],
                )

            start.wait()
            asyncio.run(main())

        # Patches are process-global: they must outlive BOTH threads, or the
        # first thread to finish restores the unpatched auto-detect under the
        # still-running second thread (racy whole-suite failures).
        with (
            patch(
                "agent.auxiliary_client._resolve_task_provider_model",
                return_value=("openrouter", "test-model", None, None, None),
            ),
            patch(
                "agent.auxiliary_client._get_cached_client",
                return_value=(client, "test-model"),
            ),
            patch(
                "agent.auxiliary_client._validate_llm_response",
                side_effect=lambda resp, _task, **_kwargs: resp,
            ),
            patch(
                "agent.auxiliary_client._get_auxiliary_task_config",
                return_value={},
            ),
            patch(
                "agent.auxiliary_client._get_auxiliary_global_max_concurrency",
                return_value=1,
                create=True,
            ),
        ):
            threads = [threading.Thread(target=loop_call) for _ in range(2)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=15)
        assert tracker.calls == 2
        assert tracker.max_active == 1

    def test_shared_permit_released_on_error(self):
        # A failing call must return the shared permit; with the serialized
        # default, a leak would deadlock every later auxiliary call.
        from agent.auxiliary_client import call_llm

        tracker = _InflightTracker(hold=0.01)
        responses = [RuntimeError("boom"), MagicMock(), MagicMock()]

        def create(**kwargs):
            tracker._enter()
            try:
                if tracker.calls == 1:
                    raise RuntimeError("boom")
                return responses[tracker.calls - 1]
            finally:
                tracker._exit()

        with _shared_layer_patches(tracker, global_limit=1, create=create):
            with pytest.raises(RuntimeError, match="boom"):
                call_llm(
                    task="compression",
                    messages=[{"role": "user", "content": "hi"}],
                )
            for _ in range(2):
                call_llm(
                    task="vision",
                    messages=[{"role": "user", "content": "hi"}],
                )
        assert tracker.calls == 3

    @pytest.mark.asyncio
    async def test_cancelled_async_waiter_does_not_leak_permit(self):
        from agent.auxiliary_client import async_call_llm

        tracker = _InflightTracker(hold=0.25)

        async def create(**kwargs):
            return await tracker.acreate(**kwargs)

        client = MagicMock()
        client.base_url = "https://example.test/v1"
        client.chat.completions.create = AsyncMock(side_effect=create)

        with _shared_layer_patches(tracker, global_limit=1, create=client.chat.completions.create):
            holder = asyncio.create_task(
                async_call_llm(
                    task="compression",
                    messages=[{"role": "user", "content": "hold"}],
                )
            )
            await asyncio.sleep(0.02)  # holder holds the permit and is in flight
            waiter = asyncio.create_task(
                async_call_llm(
                    task="title_generation",
                    messages=[{"role": "user", "content": "wait"}],
                )
            )
            await asyncio.sleep(0.02)  # waiter is queued in the poll loop
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter
            await holder
            # If the cancelled waiter had leaked the permit, this would hang.
            await asyncio.wait_for(
                async_call_llm(
                    task="vision",
                    messages=[{"role": "user", "content": "after"}],
                ),
                timeout=5,
            )
        assert tracker.max_active == 1

    def test_stream_holds_shared_permit_until_consumed(self):
        # Vision's LLM request has no per-task permit — only the shared one can
        # hold the line until the stream is consumed.
        from agent.auxiliary_client import call_llm

        client = MagicMock()
        client.base_url = "https://example.test/v1"
        client.chat.completions.create.side_effect = [iter(["chunk"]), MagicMock()]

        second_started = threading.Event()

        def second_call():
            second_started.set()
            call_llm(
                task="compression",
                messages=[{"role": "user", "content": "second"}],
            )

        # Route the harness client's create onto this local client so the call
        # counts below observe both the vision stream and the queued second call.
        def create(*args, **kwargs):
            return client.chat.completions.create(*args, **kwargs)

        with _shared_layer_patches(_InflightTracker(), global_limit=1, create=create):
            stream = call_llm(
                task="vision",
                messages=[{"role": "user", "content": "first"}],
                stream=True,
            )
            thread = threading.Thread(target=second_call)
            thread.start()
            assert second_started.wait(timeout=1)
            time.sleep(0.05)
            assert client.chat.completions.create.call_count == 1, (
                "second aux call started while the stream still held the shared permit"
            )
            assert list(stream) == ["chunk"]
            thread.join(timeout=5)
        assert not thread.is_alive()
        assert client.chat.completions.create.call_count == 2

    def test_completed_response_to_stream_request_releases_permit_now(self):
        # A stream request can return a COMPLETED object (the codex Responses shim
        # consumes its stream internally, #74903). It must pass through as-is and
        # release the permits immediately — nothing will ever iterate it, so
        # holding-until-consumed would strand the single shared token forever.
        from types import SimpleNamespace

        from agent.auxiliary_client import call_llm

        completed = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="OK"))]
        )
        client = MagicMock()
        client.base_url = "https://example.test/v1"
        client.chat.completions.create.return_value = completed

        def second_call(results):
            results.append(
                call_llm(
                    task="compression",
                    messages=[{"role": "user", "content": "second"}],
                )
            )

        with _shared_layer_patches(_InflightTracker(), global_limit=1,
                                   create=client.chat.completions.create):
            result = call_llm(
                task="vision",
                messages=[{"role": "user", "content": "first"}],
                stream=True,
            )
            assert result is completed, "completed response must pass through un-wrapped"
            results: list = []
            thread = threading.Thread(target=second_call, args=(results,), daemon=True)
            thread.start()
            thread.join(timeout=5)
            assert not thread.is_alive(), (
                "shared permit stayed held after a completed stream-request response"
            )
            assert results and results[0] is completed