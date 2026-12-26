"""Standing local-lane continuation for a cron agent leg behind a provider usage wall.

Doctrine (Justin 2026-12-07 plan-downgrade decision, carried in the fleet behavior files): a
cloud-plan wall means the work keeps running on the local route — it never waits for the plan's
reset, and an explicit user pin is met by the run actually calling the pinned route, so the pin
gets its full attempt, the wall is reported, and the run continues locally.

The pre-agent fallback ladder (#100437) covers resolve-time failures, and ``cron/quota_hold``
parks a job when the provider itself announces a retry-after window. Neither covers the proven
2026-12-10 shape: a job whose agent leg dies MID-run on a plan wall (HTTP 429 weekly limit
raised from inside the conversation turn, wrapped in a plain RuntimeError). The whole cron agent
leg was recorded as failed and the work the job existed to close rotted for 18 h.

This module owns the decision (wall class? local lane resolvable? retry allowed?); the scheduler
owns the retry seam in ``run_job``. The configured route pin is never mutated here.
"""
from __future__ import annotations

import logging
from typing import Any, Optional
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

# Usage/rate-limit walls only. ``overloaded``/``server_error``/``timeout`` are transient
# transport classes the existing backoff ladders own; retrying them on another route here
# would duplicate that machinery. ``billing`` (402 credit exhaustion) stays with quota_hold/
# rotation: swapping every credit wall onto the local lane is a policy the route owner sets,
# not this seam.
WALL_REASONS = frozenset({"rate_limit", "upstream_rate_limit"})

# The fleet's standing local serving lane is the named custom provider whose base_url is
# loopback. Preference order is deterministic: a name carrying this marker wins; otherwise a
# single unambiguous loopback entry; otherwise NO guess (an ambiguous fleet config must
# disable the seam rather than silently move a job onto one of two local engines).
_LOCAL_LANE_NAME_MARKER = "served-local"

_LOOPBACK_NAMES = frozenset({"localhost", "127.0.0.1", "::1", "[::1]"})


def is_loopback_base_url(url: Any) -> bool:
    """True for a loopback endpoint (the fleet's local serving engines are all on 127.0.0.1)."""
    host = (urlparse(str(url or "")).hostname or "").lower().rstrip(".")
    if host in _LOOPBACK_NAMES or host.endswith(".localhost"):
        return True
    if host.startswith("127."):
        parts = host.split(".")
        return len(parts) == 4 and all(p.isdigit() and 0 <= int(p) <= 255 for p in parts)
    return False


def classify_wall(exc: Exception, *, provider: str = "", model: str = "", base_url: str = ""):
    """The shared classifier's verdict when the failure is a usage wall, else None.

    Uses ``agent.error_classifier.classify_api_error`` (the same authority the interactive
    ladder trusts) rather than a parallel regex set; a classifier blowup means "not a wall"
    (fail toward the recorded failure, never toward an unreviewed route swap)."""
    try:
        from agent.error_classifier import classify_api_error
        verdict = classify_api_error(exc, provider=provider or "", model=model or "",
                                     base_url=base_url or "")
    except Exception:  # classifier must never turn a recorded failure into a new failure
        return None
    reason = getattr(getattr(verdict, "reason", None), "value", None)
    return verdict if reason in WALL_REASONS else None


def _custom_provider_entries(cfg: dict) -> list[tuple[str, dict]]:
    """(provider_key, entry) pairs from both config shapes: the ``providers`` map keyed
    ``custom:<name>`` and the legacy ``custom_providers`` list of dicts."""
    out: list[tuple[str, dict]] = []
    providers = cfg.get("providers")
    if isinstance(providers, dict):
        for key, entry in providers.items():
            if str(key).startswith("custom:") and isinstance(entry, dict):
                out.append((str(key), entry))
    legacy = cfg.get("custom_providers")
    if isinstance(legacy, list):
        for entry in legacy:
            if isinstance(entry, dict) and entry.get("name"):
                out.append((f"custom:{entry['name']}", entry))
    return out


def resolve_local_lane(cfg: dict, *, exclude_key: str = "") -> Optional[dict]:
    """The profile's local serving lane as {key, base_url, model}, or None when there is no
    unambiguous loopback custom provider. Ambiguity is a NO-GO, never a coin flip."""
    candidates: list[dict] = []
    for key, entry in _custom_provider_entries(cfg):
        base_url = str(entry.get("base_url") or "")
        if not is_loopback_base_url(base_url):
            continue
        model = str(entry.get("model") or entry.get("default_model") or "").strip()
        if not model:
            continue
        if exclude_key and key == exclude_key:
            continue
        candidates.append({"key": key, "base_url": base_url, "model": model})
    if not candidates:
        return None
    preferred = [c for c in candidates if _LOCAL_LANE_NAME_MARKER in c["key"]]
    if len(preferred) == 1:
        return preferred[0]
    if preferred:
        return None  # several marker lanes: ambiguous
    if len(candidates) == 1:
        return candidates[0]
    return None  # multiple loopback lanes without the marker name: ambiguous, do not guess


def wall_fallback_kwargs(exc: Exception, *, job: dict, cfg: dict, runtime: dict,
                         model: str, cancel_event: Any = None) -> Optional[dict]:
    """Decide whether a failed cron agent leg continues once on the local lane.

    Returns ``{"runtime", "model", "notice", "log_line", "audit"}`` when the retry must run,
    else None (the caller re-raises the original failure unchanged). Gates, in order:
    kill switch -> not cancelled -> wall class -> primary route is not itself local -> an
    unambiguous local lane resolves -> the lane differs from the failed route."""
    try:
        cron_cfg = cfg.get("cron") if isinstance(cfg, dict) else None
        if isinstance(cron_cfg, dict) and cron_cfg.get("local_wall_fallback", True) is False:
            return None
    except Exception:
        return None
    if cancel_event is not None and getattr(cancel_event, "is_set", lambda: False)():
        return None
    provider = str((runtime or {}).get("provider") or (runtime or {}).get("requested_provider") or "")
    base_url = str((runtime or {}).get("base_url") or "")
    if classify_wall(exc, provider=provider, model=str(model or ""), base_url=base_url) is None:
        return None
    if is_loopback_base_url(base_url):
        # A wall on the local engine is an engine incident (serving owner's class), not a
        # cloud-plan wall; re-running the same leg against the same engine is not recovery.
        return None
    lane = resolve_local_lane(cfg, exclude_key=provider)
    if lane is None:
        return None
    if lane["base_url"] == base_url and lane["model"] == str(model or ""):
        return None
    try:
        from hermes_cli.runtime_provider import resolve_runtime_provider
        lane_runtime = resolve_runtime_provider(requested=lane["key"], target_model=lane["model"])
        # Named custom entries resolve to the bare "custom" billing class; keep the configured
        # identity so the job session records the real lane name (same rule as the ladder, #98739).
        try:
            from hermes_cli.fallback_config import effective_runtime_provider
            lane_runtime["provider"] = effective_runtime_provider(
                {"provider": lane["key"], "model": lane["model"]}, lane_runtime)
        except Exception:
            pass
    except Exception as e:
        logger.info("cron wall-fallback: local lane %s did not resolve (%s); recording the wall",
                    lane["key"], e)
        return None
    lane_provider = str(lane_runtime.get("provider") or lane["key"])
    notice = (f"⚠️ Cron wall-fallback: route {provider or '?'}/{model or '?'} hit a rate/usage wall; "
              f"this run continued on the local lane {lane_provider}/{lane['model']} "
              f"(the configured pin is unchanged).")
    return {
        "runtime": lane_runtime,
        "model": lane["model"],
        "notice": notice,
        "log_line": (f"route wall on {provider or '?'}/{model or '?'} "
                     f"({type(exc).__name__}: {str(exc)[:200]}); continuing once on local lane "
                     f"{lane_provider}/{lane['model']}"),
        "audit": f"{provider}/{model} -> {lane_provider}/{lane['model']} (wall)",
    }
