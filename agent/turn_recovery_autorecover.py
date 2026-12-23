"""Bounded post-exhaustion auto-recovery ladder for a pre-delivery turn (#85426, #107307).

Runs from ``settle_unrecovered_error`` once ``max_retries`` is spent AND the fallback chain has
nothing left to move to (fallback stays first). While the provider is only *temporarily* away
(5xx, overloaded/529, connect/read timeouts) and no answer text has reached the user yet, the
turn parks with a visible countdown instead of ending in "API failed after N retries", then
re-enters the ordinary retry loop. Cycles: ``agent.auto_recovery_cycles`` (default 5) with a
jittered 15/30/60/60/60 s schedule; a provider ``Retry-After`` wins up to 120 s. Non-retryable
classes (auth, format, content policy, billing, entitlement) never enter, and an interrupt
cancels the wait cleanly. Overload-class errors use this same schedule — there is no separate
overload backoff path.

The cycle count alone is not a survivable outage bound. One cycle costs its 5 attempts (~40 s of
backoff even when every attempt fails instantly) plus its wait, so 5 cycles cover ~8 min. The
fleet's own self-hosted engine restarted for 0.1-31 min per event, and every longer outage
discarded the whole live worker population mid-session (t_5251b040 census: 74 of 84 rate_limited
exits fell inside an engine down-window — 19.8/h during outages vs 0.18/h otherwise — on sessions
that had already lived 1.5-19.5 h). So the counted cycles stay as a fast give-up floor, and the
ladder keeps going while ``agent.auto_recovery_seconds`` of recovery waiting is unspent (default
2400 s, covering the longest observed restart). Past the counted cycles the wait grows
60/120/240/300 s (capped) rather than polling every 60 s, so a 40-min budget costs ~14 wakes.
``agent.auto_recovery_seconds: 0`` restores the legacy count-only bound.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional

from agent.error_classifier import TRANSIENT_REASONS

logger = logging.getLogger("agent.conversation_loop")

_LADDER_BASE_DELAY_S = 15.0
_LADDER_CAP_S = 60.0
# Past the counted cycles the wait grows to this cap so a long budget stays cheap in wakes and
# does not hammer an engine that is still loading weights.
_TAIL_BASE_DELAY_S = 60.0
_TAIL_CAP_S = 300.0
# Cycles 1..this use the documented 15/30/60/60/60 schedule and count against
# ``agent.auto_recovery_cycles``; beyond them the ladder runs on the time budget alone.
_COUNTED_CYCLES = 5
# Shipped default for ``agent.auto_recovery_seconds``. Evidenced, not guessed: the fleet's QFN
# engine restarts measured up to 30.9 min of connection-refused (t_5251b040 census).
DEFAULT_RECOVERY_BUDGET_S = 2400.0
# A provider that names its own cooldown knows better than the schedule, within reason.
_RETRY_AFTER_CAP_S = 120.0

# How the user stops the wait on this surface; the ladder text must say so plainly.
_STOP_HINTS = {
    "cli": "press Esc to stop",
    "tui": "press Esc to stop",
    "desktop": "press Esc to stop",
    "api_server": "cancel the request to stop",
    "cron": "",
}
_DEFAULT_STOP_HINT = "send /stop to cancel"


def auto_recovery_cycles(agent: Any) -> int:
    """Configured ``agent.auto_recovery_cycles`` (0 disables the ladder)."""
    return max(int(getattr(agent, "_auto_recovery_cycles", 0) or 0), 0)


def auto_recovery_seconds(agent: Any) -> float:
    """Wall-clock recovery budget from ``agent.auto_recovery_seconds``.

    ``0`` — including an agent that never read config, such as a test double — keeps the legacy
    count-only bound. The production default lives in ``agent.agent_init`` /
    ``hermes_cli.config_defaults`` (``DEFAULT_RECOVERY_BUDGET_S``).
    """
    try:
        return max(float(getattr(agent, "_auto_recovery_seconds", 0) or 0), 0.0)
    except (TypeError, ValueError):
        return 0.0


def ladder_elapsed_seconds(retry_state: Any) -> float:
    """Recovery wait already spent on this call (0 before the first cycle)."""
    started = getattr(retry_state, "auto_recovery_started_at", None)
    if not started:
        return 0.0
    return max(time.monotonic() - float(started), 0.0)


def ladder_wait_seconds(cycle: int, api_error: Any) -> float:
    """Wait before recovery ``cycle`` (1-based): jittered 15/30/60/60/60 s, or the provider's
    ``Retry-After`` when present (honoured past the 60 s cap, up to 120 s). Past the counted
    cycles the schedule grows 60/120/240/300 s (capped) so a long budget stays cheap in wakes."""
    from agent.retry_utils import jittered_backoff, provider_retry_after_seconds
    retry_after = provider_retry_after_seconds(api_error)
    if retry_after is not None:
        return min(retry_after, _RETRY_AFTER_CAP_S)
    if cycle > _COUNTED_CYCLES:
        return jittered_backoff(cycle - _COUNTED_CYCLES, base_delay=_TAIL_BASE_DELAY_S,
                                max_delay=_TAIL_CAP_S, jitter_ratio=0.2)
    return jittered_backoff(cycle, base_delay=_LADDER_BASE_DELAY_S, max_delay=_LADDER_CAP_S, jitter_ratio=0.2)


def ladder_eligible(agent: Any, classified: Any) -> bool:
    """True when the ladder may engage: cycles configured, a transient transport verdict (auth, format,
    policy, billing, overflow ... are deterministic for this request), and no answer text streamed to
    the user yet (delivered text is never replayed by this path)."""
    if auto_recovery_cycles(agent) <= 0 or classified.reason not in TRANSIENT_REASONS:
        return False
    streamed = getattr(agent, "_current_streamed_assistant_text", "") or ""
    return not agent._has_content_after_think_block(streamed)


def ladder_notice(agent: Any, *, wait_s: float, cycle: int, total: int,
                  budget_s: float = 0.0, elapsed_s: float = 0.0) -> str:
    hint = _STOP_HINTS.get(str(getattr(agent, "platform", "") or "").lower(), _DEFAULT_STOP_HINT)
    if cycle <= total:
        tail = f"(cycle {cycle}/{total})"
    else:
        # Running on the time budget: state what is left rather than an impossible cycle count.
        tail = f"(cycle {cycle}, {max(budget_s - elapsed_s, 0.0):.0f}s of provider-recovery budget left)"
    text = f"⏳ Provider temporarily unavailable — retrying automatically in {wait_s:.0f}s {tail}"
    return f"{text}; {hint}" if hint else text


def auto_recover_after_exhaustion(
    agent: Any, api_error: Any, classified: Any, _retry: Any, *, messages: Any,
    conversation_history: Any, api_call_count: int,
) -> Optional[dict[str, Any]]:
    """Run one recovery cycle after retries + fallback exhausted. Returns ``{"action": "continue"}``
    when the wait completed (caller zeroes ``retry_count`` and re-enters the retry loop),
    ``{"action": "break"}`` when a steering correction arrived mid-wait, ``{"action": "return",
    "result": …}`` when the user interrupted, and ``None`` when the ladder does not apply or is spent.

    Spent means the counted cycles are used up AND the wall-clock budget is used up. Giving up
    after a few cycles is right for a plan quota (waiting buys nothing) and wrong for a
    self-hosted engine that is restarting (waiting is the whole point)."""
    from agent.turn_recovery import interruptible_backoff_sleep

    if not ladder_eligible(agent, classified):
        return None
    total = auto_recovery_cycles(agent)
    budget = auto_recovery_seconds(agent)
    used = int(getattr(_retry, "auto_recovery_cycles_used", 0) or 0)
    if getattr(_retry, "auto_recovery_started_at", None) is None:
        _retry.auto_recovery_started_at = time.monotonic()
    elapsed = ladder_elapsed_seconds(_retry)
    if used >= total and (budget <= 0.0 or elapsed >= budget):
        agent._emit_diagnostic_status(
            f"⏳ Automatic recovery gave up after {total} cycles"
            + (f" and {elapsed:.0f}s of waiting — the provider is still unavailable."
               if budget > 0.0 else " — the provider is still unavailable.")
        )
        return None
    cycle = used + 1
    _retry.auto_recovery_cycles_used = cycle
    wait_s = ladder_wait_seconds(cycle, api_error)
    notice = ladder_notice(agent, wait_s=wait_s, cycle=cycle, total=total,
                           budget_s=budget, elapsed_s=elapsed)
    # Durable line on every surface (CLI print, TUI status.update, gateway bubble, api_server SSE)
    # plus the live wait line (spinner / thinking.delta / activity heartbeat).
    agent._emit_diagnostic_status(notice)
    agent._emit_diagnostic_wait(notice)
    logger.warning(
        "%sProvider unavailable (%s) — auto-recovery cycle %s, retrying in %.0fs %s",
        agent.log_prefix, classified.reason.value,
        f"{cycle}/{total}" if cycle <= total else f"{cycle} (budget {max(budget - elapsed, 0.0):.0f}s left)",
        wait_s, agent._client_log_context(),
    )
    interrupted = interruptible_backoff_sleep(
        agent, wait_s, _retry, messages=messages, conversation_history=conversation_history,
        api_call_count=api_call_count,
        abort_message="Interrupt detected during automatic recovery wait, aborting.",
        interrupt_text=f"Operation interrupted: waiting for the provider to recover (cycle {cycle}/{total}).",
        activity_label=f"auto-recovery wait ({cycle}/{total})",
    )
    if interrupted is not None:
        return {"action": "return", "result": interrupted}
    if _retry.restart_with_redirected_messages:
        return {"action": "break"}
    return {"action": "continue"}
