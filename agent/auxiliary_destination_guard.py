"""Per-destination guards over auxiliary request bodies (2026-12-09 compaction storm).

Every QFN-main home pins ``auxiliary.compression.extra_body = {priority: -25}`` so human-chat
compactions take the reserved slot at the QFN admission front. The key is admitted as
route-neutral by the runtime policy gate, but it is a vLLM-class scheduler hint: on a cloud-main
session an ``auto`` task followed the main route to the cloud leg and the task body reached the
wire unguarded — the Anthropic API answered 400 "priority: Extra inputs are not permitted" and
the claude-subscription directsdk plugin raised "Unsupported extra_body fields: priority". Two
such failures bench the summary model, so every later compaction became a deterministic
fallback (profiles claude, hermes-worker, llmops; root clean).

Both rules here judge the SAME question — what the call actually resolved to — so a fallback to
another provider never inherits a destination-specific request key. Moved out of
``agent/auxiliary_client.py`` by that module's FILE_LINES ratchet; both names stay importable
there because tests patch the ``agent.auxiliary_client`` binding and the logger keeps emitting
under that module's name.
"""

from __future__ import annotations

from typing import Any, Optional


def _client_logger():
    from agent import auxiliary_client  # runtime import: avoids a module-level cycle
    return auxiliary_client.logger


def _with_custom_endpoint_extra_body(
    extra_body: Optional[dict], provider: str, model: Optional[str], base_url: Optional[str],
) -> Optional[dict]:
    """Layer the destination custom provider's ``extra_body`` UNDER the task/caller body.

    The main agent merges a ``custom_providers`` / ``providers:`` entry's ``extra_body`` into every
    request to that endpoint (``agent_init._merge_custom_provider_extra_body``); an aux request routed
    to the same entry must carry it too, or a proxy that 400s without e.g. a ``user`` field breaks
    smart approval, titles and compression (#103738). Resolved per destination with the agent's own
    matcher, so a fallback to another provider never inherits it; ``auxiliary.<task>.extra_body`` and
    caller keys win on conflict, as request_overrides win over the entry on the main path."""
    if not base_url:
        return extra_body
    logger = _client_logger()
    try:
        from agent.agent_init import _custom_provider_extra_body_for_agent
        from hermes_cli.config import get_compatible_custom_providers, load_config_readonly
        inherited = _custom_provider_extra_body_for_agent(
            provider=provider or "", model=model or "", base_url=str(base_url),
            custom_providers=get_compatible_custom_providers(load_config_readonly()),
        )
    except Exception:
        logger.debug("custom provider extra_body lookup failed for aux request", exc_info=True)
        return extra_body
    if not inherited:
        return extra_body
    return {**inherited, **(extra_body or {})}


def _is_custom_endpoint_destination(provider: Any, base_url: Any) -> bool:
    """True when a RESOLVED destination is a custom OpenAI-compatible endpoint.

    The per-destination identity rule ``_with_custom_endpoint_extra_body`` applies through
    ``agent_init._custom_provider_extra_body_for_agent`` (its custom-prefix + real-base_url gate):
    judged on what the call actually resolved to, so a fallback to another provider never
    inherits destination-specific request keys."""
    norm = str(provider or "").strip().lower()
    return bool(str(base_url or "").strip()) and (norm == "custom" or norm.startswith("custom:"))


def _guard_task_scheduling_priority(task: Optional[str], task_extra_body: dict[str, Any],
                                    body: dict[str, Any], provider: Any, base_url: Any) -> None:
    """Keep the task-body scheduling tier ``priority`` only for custom OpenAI-compatible destinations.

    The key reaches the wire only when the RESOLVED destination is a custom endpoint
    (``_is_custom_endpoint_destination``, the same per-destination rule as
    _with_custom_endpoint_extra_body); it is dropped for first-party transports with one debug
    line naming task, provider and key. Caller-supplied keys are caller intent and untouched —
    this guard covers exactly the task-body class that leaked, nothing wider."""
    if "priority" not in task_extra_body or "priority" not in body:
        return
    if _is_custom_endpoint_destination(provider, base_url):
        return
    body.pop("priority", None)
    _client_logger().debug(
        "auxiliary.%s: dropped task extra_body key 'priority' for provider %s — the "
        "scheduling tier only reaches custom OpenAI-compatible endpoints",
        task or "call", str(provider or "auto"))
