"""Return a kanban run from its fallback route to its own route before the turn ends.

``restore_primary_runtime`` runs at turn start, and a kanban run is one long turn: without this a short
primary limit left the run on its fallback until it ended. Two places ask whether the primary is due:

- ``return_before_attempt``: ahead of every provider attempt (``nous_rate_limit_guard``);
- ``abandon_wait_for_primary``: while a fallback request waits with nothing received (the wait can last
  hours in a local queue). The request is dropped as an interrupt drops it, and ``return_after_abandon``
  re-issues the same iteration on the primary. No response existed, so no work is lost or repeated.

When it is due: a limit with a provider-declared reset is due at that reset, with no probe before it. Any
other failure, and any return the primary refused again, waits ``_LADDER_S`` (doubling, capped). A
response from the primary resets the ladder. A refusal of the content itself is never due: waiting does not
change the conversation, so the run stays on its fallback. Every other session keeps the turn-start restore.
"""

from __future__ import annotations

import logging
import math
import os
from collections.abc import Callable
from typing import Any

import hermes_time
from agent import agent_runtime_helpers, fallback_cooldown
from agent.custom_entry_pool import load_runtime_pool, snapshot_pool_matches

logger = logging.getLogger(__name__)

_LADDER_S = (300.0, 600.0, 1200.0, 1800.0)
# A due primary whose credential pool still reports a reset is asked again after this long.
_BLOCKED_RECHECK_S = 60.0


def primary_pool_access(rt: dict[str, Any]) -> tuple[Any, Any]:
    """``(matches, load)`` for the credential pool of the primary snapshot ``rt`` (entry-scoped for a custom
    entry); ``load`` returns None when the pool is absent or provider-mismatched."""
    def matches(candidate) -> bool:
        return snapshot_pool_matches(candidate, rt)

    def load():
        provider = str(rt.get("provider") or "").strip().lower()
        loaded = load_runtime_pool(provider, str(rt.get("base_url") or ""), rt.get("requested_provider"), rt)
        return loaded if loaded is not None and matches(loaded) else None
    return matches, load


def primary_model_rejected(agent: Any, provider: str, model: str) -> bool:
    """Unentitled (#106475) or already known non-chat: restoring would announce a recovery that was
    never verified and re-fail every turn, so the run stays on its fallback."""
    from hermes_cli.chat_catalog import is_known_non_chat_model
    return bool(model) and (
        fallback_cooldown._is_entitlement_rejected(agent, provider, model) or is_known_non_chat_model(model))


def _primary_restorable(agent: Any) -> bool:
    """``restore_primary_runtime``'s gates past the cooldown, asked without switching: a wait is only
    dropped for a restore that will go through."""
    rt = agent._primary_runtime or {}
    provider = str(rt.get("provider") or "").strip().lower()
    if primary_model_rejected(agent, provider, str(rt.get("model") or "").strip()):
        return False
    blocked, _pool, _fetched = agent_runtime_helpers._primary_reset_gate_blocks(
        agent, rt, provider, str(rt.get("base_url") or ""), *primary_pool_access(rt))
    return not blocked


def note_primary_left(agent: Any, *, known_reset: bool, content_refused: bool = False) -> None:
    """The primary just failed over: set the earliest mid-run return. ``known_reset``: the cooldown
    armed beside this one (``_rate_limited_until``) is the provider's own reset time. ``content_refused``:
    it declined this conversation, which no wait cures, so there is no mid-run return."""
    if content_refused:
        agent._primary_return_at = math.inf
        return
    refused = getattr(agent, "_primary_return_attempts", 0)
    refused = refused if isinstance(refused, int) else 0
    wait = 0.0 if known_reset and not refused else _LADDER_S[min(refused, len(_LADDER_S) - 1)]
    agent._primary_return_at = hermes_time.deadline_clock() + wait


def note_response(agent: Any) -> None:
    """A provider answered; on the primary that ends the failure streak."""
    if getattr(agent, "_fallback_activated", False) is not True:
        agent._primary_return_attempts = 0


def primary_return_due(agent: Any) -> bool:
    """True when this kanban run is on a fallback and its own route may be tried now."""
    if getattr(agent, "_fallback_activated", False) is not True or not os.environ.get("HERMES_KANBAN_TASK"):
        return False
    now = hermes_time.deadline_clock()
    due_at = getattr(agent, "_primary_return_at", None)
    if due_at is None:  # a switch that never passed ``try_activate_fallback``: start the ladder here
        note_primary_left(agent, known_reset=False)
        return False
    if now < max(due_at, getattr(agent, "_rate_limited_until", 0) or 0):
        return False
    # An agent built on its fallback records that route as its primary: there is nothing to return to.
    if fallback_cooldown._on_primary_route(agent) or not _primary_restorable(agent):
        agent._primary_return_at = now + _BLOCKED_RECHECK_S
        return False
    return True


def _return_to_primary(agent: Any) -> bool:
    left = (agent.model, agent.provider)
    agent._primary_return_attempts = getattr(agent, "_primary_return_attempts", 0) + 1
    if agent._restore_primary_runtime():
        logger.info("Kanban run returned mid-run to its own route: %s (%s), leaving %s (%s)",
                    agent.model, agent.provider, *left)
        return True
    note_primary_left(agent, known_reset=False)
    if fallback_cooldown._on_primary_route(agent):
        agent._fallback_index = 0  # the restore failed halfway: let the chain rebind the fallback
    return False


def _arm_restart(agent: Any, retry: Any, api_messages: Any, active_system_prompt: Any) -> Any:
    from agent.conversation_loop import _arm_fallback_restart
    return _arm_fallback_restart(agent, api_messages, active_system_prompt, retry)


def return_before_attempt(agent: Any, retry: Any, api_messages: Any, active_system_prompt: Any) -> tuple[bool, Any]:
    """``(returned, system prompt)``: on True the request must be rebuilt for the primary (restart armed)."""
    if not primary_return_due(agent) or not _return_to_primary(agent):
        return False, active_system_prompt
    return True, _arm_restart(agent, retry, api_messages, active_system_prompt)


def abandon_wait_for_primary(agent: Any, *, received: Callable[[], bool]) -> bool:
    """Poll-loop check of an in-flight request: True when the caller must drop it so the run can go back.
    Never once output arrived: that answer is kept, and the next attempt returns instead. Only the turn
    loop's own request (``_model_request_active``): nothing re-issues a dropped iteration-limit summary."""
    if getattr(agent, "_fallback_activated", False) is not True:
        return False
    in_turn_loop = getattr(agent, "_model_request_active", None)
    if in_turn_loop is None or not in_turn_loop.is_set() or agent._interrupt_requested:
        return False
    if not primary_return_due(agent) or received():
        return False
    agent._primary_return_abandoned = True
    logger.info("Own route is due again: dropping the request still waiting on %s (%s)", agent.model, agent.provider)
    return True


def return_after_abandon(agent: Any, retry: Any, api_messages: Any, active_system_prompt: Any) -> tuple[bool, Any]:
    """``(handled, system prompt)`` for an ``InterruptedError``: True when it was our own abandon, not a stop.
    A refused restore re-issues on the fallback, which the ladder keeps from being dropped again soon."""
    abandoned, agent._primary_return_abandoned = getattr(agent, "_primary_return_abandoned", False), False
    if abandoned is not True or agent._interrupt_requested:
        return False, active_system_prompt
    _return_to_primary(agent)
    return True, _arm_restart(agent, retry, api_messages, active_system_prompt)
