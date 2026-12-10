"""Destination guard for the task-body scheduling key ``priority`` (2026-12-09 compaction storm).

Every QFN-main home pins ``auxiliary.compression.extra_body = {priority: -25}`` so human-chat
compactions get the reserved slot at the QFN admission front. The task provider is ``auto``, which
follows the SESSION main route: a cloud-main session on such a home sends the summary call to the
cloud leg, and ``_prepare_aux_request`` applied the task body to every destination with no guard.
The Anthropic API answered 400 "priority: Extra inputs are not permitted" and the
claude-subscription directsdk plugin raised "Unsupported extra_body fields: priority"; two
failures bench the summary model and every later compaction is a deterministic fallback.

Contract pinned here (the guard lands in ``_prepare_aux_request``):
* ``priority`` from the TASK body reaches the wire only when the RESOLVED destination is a custom
  OpenAI-compatible endpoint (custom-prefixed provider + real base_url — the same per-destination
  rule as ``_with_custom_endpoint_extra_body``); first-party transports get a debug line naming
  task, provider and dropped key, and nothing else in the task body is touched.
* Neighbors (green on base, inertness contract): a custom-endpoint destination keeps the tier,
  both via auto-resolution to the QFN route and via an explicitly configured provider route
  (where the entry's own extra_body additionally merges under the task body).

Resolution is stubbed at ``_resolve_call_client`` so each test pins the RESOLVED destination;
task config is stubbed at ``_get_auxiliary_task_config`` so no test reads a real profile config.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

import agent.auxiliary_client as aux

# The exact production fleet shape (29 homes, 2026-12-09 census).
COMPRESSION_TASK_CONFIG = {"provider": "auto", "model": "", "extra_body": {"priority": -25}}

QFN_BASE_URL = "http://127.0.0.1:8091/v1/"
QFN_MODEL = "orca-qfn-electro"


class _FakeClient:
    """Minimal client stand-in: ``_prepare_aux_request`` only reads ``client.base_url`` off it."""

    def __init__(self, base_url):
        if base_url is not None:
            self.base_url = base_url


class _RecordingLogger:
    def __init__(self):
        self.records: list[tuple[str, tuple]] = []

    def _log(self, level):
        def emit(msg, *args, **kwargs):
            self.records.append((level, (msg, args)))
        return emit

    def __getattr__(self, name):
        if name in {"debug", "info", "warning", "error"}:
            return self._log(name)
        raise AttributeError(name)

    def text(self) -> str:
        return "\n".join(str(msg) % args for _lvl, (msg, args) in self.records if args or "%" in str(msg))


def _prepare(monkeypatch, *, provider_label: str, base_url, model: str,
             task_config: dict | None = None, call_extra_body: dict | None = None):
    """Drive the real _prepare_aux_request with the resolved destination pinned."""
    cfg = COMPRESSION_TASK_CONFIG if task_config is None else task_config
    monkeypatch.setattr(aux, "_get_auxiliary_task_config",
                        lambda task: dict(cfg) if task == "compression" else {})

    def fake_resolve(_task, **_kwargs):
        return (_FakeClient(base_url), model, provider_label, provider_label)

    monkeypatch.setattr(aux, "_resolve_call_client", fake_resolve)
    return aux._prepare_aux_request(
        "compression", provider=None, model=None, base_url=None, api_key=None,
        main_runtime={}, messages=[{"role": "user", "content": "summarize the session"}],
        temperature=None, max_tokens=512, tools=None, timeout=None,
        extra_body=call_extra_body, reasoning_config=None, extra_headers=None,
        api_mode=None, route_info=None, async_mode=False)


def test_anthropic_resolved_compression_drops_task_priority(monkeypatch, caplog):
    """RED on base: the fleet tier reaches the Anthropic destination as extra_body.priority
    (HTTP 400 'priority: Extra inputs are not permitted') and benches the summary model."""
    logger = _RecordingLogger()
    monkeypatch.setattr(aux, "logger", logger)
    req = _prepare(monkeypatch, provider_label="anthropic",
                   base_url="https://api.anthropic.com", model="claude-opus-5-5")

    assert "priority" not in (req.kwargs.get("extra_body") or {})
    # The named key must survive on the sibling fields a retry/fallback rebuilds kwargs from.
    assert "priority" not in req.effective_extra_body
    # The task body's other keys keep flowing (this card guards `priority` only).
    debug_lines = [str(msg) % args for lvl, (msg, args) in logger.records if lvl == "debug"]
    assert any("compression" in line and "anthropic" in line and "priority" in line
               for line in debug_lines), f"no drop log naming task/provider/key: {debug_lines}"


def test_directsdk_resolved_compression_drops_task_priority(monkeypatch):
    """Sibling: the claude-subscription directsdk plugin transport (no OpenAI base_url) rejects
    'Unsupported extra_body fields: priority'; the task tier must not reach it either."""
    req = _prepare(monkeypatch, provider_label="claude-subscription-directsdk-experimental",
                   base_url=None, model="claude-opus-5-5[1m]")

    assert "priority" not in (req.kwargs.get("extra_body") or {})
    assert "priority" not in req.effective_extra_body


def test_other_first_party_transports_drop_task_priority(monkeypatch):
    """Siblings beyond the two realized failures: openai / openrouter / codex-Responses are
    first-party transports that never accept the scheduling key."""
    for label, base in (
        ("openai", "https://api.openai.com/v1"),
        ("openrouter", "https://openrouter.ai/api/v1"),
        ("gemini", "https://generativelanguage.googleapis.com/v1beta"),
    ):
        req = _prepare(monkeypatch, provider_label=label, base_url=base, model="some-model")
        assert "priority" not in (req.kwargs.get("extra_body") or {}), label


def test_auto_resolved_qfn_custom_endpoint_keeps_task_priority(monkeypatch):
    """Neighbor (green on base, inertness contract): auto following a QFN main route resolves the
    custom:served-local-orca destination; the admission-front tier must keep working untouched."""
    req = _prepare(monkeypatch, provider_label="custom:served-local-orca",
                   base_url=QFN_BASE_URL, model=QFN_MODEL)

    assert (req.kwargs.get("extra_body") or {}).get("priority") == -25
    assert req.effective_extra_body.get("priority") == -25


def test_explicit_custom_provider_route_keeps_task_body_and_merges_entry_under_it(monkeypatch):
    """Neighbor (green on base): an explicitly configured custom provider route keeps the task
    body, and the destination entry's own extra_body still merges UNDER it (#103738 contract)."""
    entry = {"provider_key": "served-local-orca", "name": "served-local-orca",
             "base_url": "http://127.0.0.1:8091/v1", "model": QFN_MODEL,
             "extra_body": {"user": "tier-qfn"}}
    with patch("hermes_cli.config.load_config_readonly", return_value={}), \
            patch("hermes_cli.config.get_compatible_custom_providers", return_value=[entry]):
        req = _prepare(monkeypatch, provider_label="custom:served-local-orca",
                       base_url=QFN_BASE_URL, model=QFN_MODEL,
                       task_config={"provider": "custom:served-local-orca", "model": QFN_MODEL,
                                    "extra_body": {"priority": -25, "user": "task-wins"}})

    eb = req.kwargs.get("extra_body") or {}
    assert eb.get("priority") == -25          # whole task body, not just priority
    assert eb.get("user") == "task-wins"      # task/caller keys win over the entry body
    assert req.effective_extra_body.get("priority") == -25


def test_caller_supplied_priority_is_not_dropped_by_the_task_guard(monkeypatch):
    """Scope restraint: the guard exists because the route-neutral-AT-ADMISSION TASK body leaked.
    A caller that explicitly passes priority on a custom transport (a proxy that understands it)
    keeps it — this card does not widen the guard beyond the task-body class it names."""
    req = _prepare(monkeypatch, provider_label="custom:my-proxy",
                   base_url="http://proxy.invalid/v1", model="m",
                   task_config={"provider": "auto", "model": "", "extra_body": {}},
                   call_extra_body={"priority": -25})
    assert (req.kwargs.get("extra_body") or {}).get("priority") == -25
