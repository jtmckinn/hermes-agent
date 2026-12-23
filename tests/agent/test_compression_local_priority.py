"""Compression priority is for local models only.

1. ``compression.threshold_tokens`` (a cap sized for a 262K local model) binds only local/LAN
   inference-server routes when ``compression.threshold_tokens_scope: local`` (the fork default).
   A 1M hosted route compacts on its own window's ratio instead of attempting compaction on
   every call past the cap.
2. The bounded compress-timeout pool protects the local server's slots. A compaction whose
   summary goes to a hosted route uses its own equally bounded lane, so local summaries holding
   every local slot cannot refuse it (``pool_saturated``).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import agent.conversation_compression as cc
from agent.context_compressor import (
    ContextCompressor,
    normalize_threshold_tokens_scope,
    pin_summary_route,
)
from agent.conversation_compression import (
    CompressionCommitFence,
    run_compress_context_with_progress_timeout,
    summary_route_is_hosted,
)

LOCAL_URL = "http://127.0.0.1:8091/v1"
LOCAL_PROVIDER = "custom:served-local-orca"
CLOUD_URL = "https://api.anthropic.com"
CLOUD_PROVIDER = "anthropic"
CAP = 65536


def _compressor(base_url: str, provider: str, ctx: int, scope: str = "local") -> ContextCompressor:
    model = "orca-qfn-electro" if base_url == LOCAL_URL else "claude-opus-5-5"
    return ContextCompressor(
        model=model, base_url=base_url, provider=provider, config_context_length=ctx,
        threshold_tokens_cap=CAP, threshold_tokens_scope=scope, quiet_mode=True,
    )


class TestThresholdTokensScope:
    def test_local_route_keeps_the_cap(self):
        assert _compressor(LOCAL_URL, LOCAL_PROVIDER, 262144).threshold_tokens == CAP

    def test_hosted_route_ignores_the_cap_under_local_scope(self):
        comp = _compressor(CLOUD_URL, CLOUD_PROVIDER, 1_000_000)
        assert comp.threshold_tokens > 400_000
        assert comp._effective_threshold_cap(comp.context_length) is None

    def test_scope_all_is_upstream_behaviour(self):
        assert _compressor(CLOUD_URL, CLOUD_PROVIDER, 1_000_000, scope="all").threshold_tokens == CAP

    def test_unknown_scope_value_keeps_the_cap(self):
        assert normalize_threshold_tokens_scope("locl") == "all"
        assert _compressor(CLOUD_URL, CLOUD_PROVIDER, 1_000_000, scope="locl").threshold_tokens == CAP

    def test_switch_local_to_hosted_and_back(self):
        comp = _compressor(LOCAL_URL, LOCAL_PROVIDER, 262144)
        comp.update_model(model="claude-opus-5-5", context_length=1_000_000, base_url=CLOUD_URL,
                          provider=CLOUD_PROVIDER)
        assert comp.threshold_tokens > 400_000
        comp.update_model(model="orca-qfn-electro", context_length=262144, base_url=LOCAL_URL,
                          provider=LOCAL_PROVIDER)
        assert comp.threshold_tokens == CAP

    def test_switch_preview_uses_the_target_route(self):
        comp = _compressor(LOCAL_URL, LOCAL_PROVIDER, 262144)
        assert comp.preview_threshold_tokens("claude-opus-5-5", 1_000_000, CLOUD_PROVIDER,
                                             base_url=CLOUD_URL) > 400_000
        assert comp.preview_threshold_tokens("orca-qfn-electro", 262144, LOCAL_PROVIDER) == CAP

    def test_fork_default_scope_is_local(self):
        from hermes_cli.config_defaults import DEFAULT_CONFIG

        assert DEFAULT_CONFIG["compression"]["threshold_tokens_scope"] == "local"

    def test_agent_init_parses_scope(self):
        from agent.agent_init import _parse_compression_config

        agent = SimpleNamespace(model="m", provider="openrouter", api_mode="chat_completions", quiet_mode=True)
        assert _parse_compression_config(agent, {}).threshold_tokens_scope == "local"
        scoped = _parse_compression_config(agent, {"compression": {"threshold_tokens_scope": "all"}})
        assert scoped.threshold_tokens_scope == "all"


@pytest.fixture
def aux_auto(monkeypatch):
    from agent.auxiliary_task_config import session_auxiliary_scope

    with session_auxiliary_scope({"compression": {"provider": "auto"}}):
        yield


class TestConfiguredSummaryRoute:
    def test_configured_block_decides_lane_without_plugin_discovery(self, monkeypatch):
        import hermes_cli.plugins as plugins
        from agent.auxiliary_task_config import session_auxiliary_scope

        # Plugin lookup errors are swallowed by the aux resolver, so count calls instead of raising.
        calls = []
        monkeypatch.setattr(plugins, "get_plugin_auxiliary_tasks", lambda *a, **k: calls.append(1) or [])
        agent = SimpleNamespace(base_url=LOCAL_URL, provider=LOCAL_PROVIDER)
        with session_auxiliary_scope({"compression": {"provider": CLOUD_PROVIDER, "base_url": f" {CLOUD_URL} "}}):
            assert summary_route_is_hosted(agent) is True
        with session_auxiliary_scope({"compression": {"provider": LOCAL_PROVIDER, "base_url": LOCAL_URL}}):
            assert summary_route_is_hosted(SimpleNamespace(base_url=CLOUD_URL, provider=CLOUD_PROVIDER)) is False
        with session_auxiliary_scope({"compression": {"provider": "main"}}):
            assert summary_route_is_hosted(SimpleNamespace(base_url=CLOUD_URL, provider=CLOUD_PROVIDER)) is True
        assert calls == [], "lane classification must not trigger plugin discovery (cold cost measured 11s)"


class TestHostedSummaryLane:
    def test_classification_is_conservative(self, aux_auto):
        assert summary_route_is_hosted(None) is False
        assert summary_route_is_hosted(SimpleNamespace(base_url=LOCAL_URL, provider=LOCAL_PROVIDER)) is False
        assert summary_route_is_hosted(SimpleNamespace(base_url=object(), provider=None)) is False
        assert summary_route_is_hosted(SimpleNamespace(base_url=CLOUD_URL, provider=CLOUD_PROVIDER)) is True

    def test_pinned_retry_route_decides_the_lane(self, aux_auto):
        hosted_agent = SimpleNamespace(base_url=CLOUD_URL, provider=CLOUD_PROVIDER)
        with pin_summary_route({"provider": LOCAL_PROVIDER, "model": "orca", "base_url": LOCAL_URL}):
            assert summary_route_is_hosted(hosted_agent) is False

    @staticmethod
    def _run(agent):
        original = [{"role": "user", "content": "a"}]
        compressed = [{"role": "user", "content": "summarized"}]

        def worker(fence: CompressionCommitFence):
            if not fence.begin_commit():
                return (original, "aborted")
            try:
                return (compressed, "ok-prompt")
            finally:
                fence.finish_commit()

        return run_compress_context_with_progress_timeout(
            worker=worker, messages=original, system_prompt_fallback="fallback",
            idle_timeout_seconds=5.0, total_ceiling_seconds=5.0, telemetry_agent=agent, stall_fallback=False,
        ), compressed

    def test_hosted_compaction_is_admitted_while_local_slots_are_full(self, aux_auto, monkeypatch):
        monkeypatch.setattr(cc, "_compress_admitted_count", cc._COMPRESS_EXECUTOR_MAX_WORKERS)
        (msgs, prompt), compressed = self._run(SimpleNamespace(base_url=CLOUD_URL, provider=CLOUD_PROVIDER))
        assert msgs == compressed and prompt == "ok-prompt"
        assert cc._compress_admitted_count == cc._COMPRESS_EXECUTOR_MAX_WORKERS  # local lane untouched

    def test_local_compaction_still_fails_fast_when_local_slots_are_full(self, aux_auto, monkeypatch):
        monkeypatch.setattr(cc, "_compress_admitted_count", cc._COMPRESS_EXECUTOR_MAX_WORKERS)
        (msgs, prompt), _ = self._run(SimpleNamespace(base_url=LOCAL_URL, provider=LOCAL_PROVIDER))
        assert prompt == "fallback" and msgs[0]["content"] == "a"

    def test_hosted_lane_is_bounded_too(self, aux_auto, monkeypatch):
        monkeypatch.setattr(cc, "_compress_cloud_admitted_count", cc._COMPRESS_EXECUTOR_MAX_WORKERS)
        (msgs, prompt), _ = self._run(SimpleNamespace(base_url=CLOUD_URL, provider=CLOUD_PROVIDER))
        assert prompt == "fallback" and msgs[0]["content"] == "a"
