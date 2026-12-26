"""Wrapped directsdk 429 walls: classified transient, exit-mapped by card policy, copy honest.

Filed from t_2a8eae26 (13 runs, board oneup-erpnext-beta11-go, 2026-12-24): the directsdk
provider's ``Incomplete upstream response (first upstream attempt: status 429, capture
incomplete, ...)`` wrapper died exit 78 while the profile's fallback chain sat configured.
Proven cause was NOT the classifier (the wrapper classifies ``rate_limit``); the cards were
created ``no_fallback=True`` with a pinned model, and ``gateway.session_kanban._card_exit_code``
remaps a route refusal (billing/rate_limit) to terminal on such a card by design. What was
broken was the dispatcher's copy, which asserted "credential or model — fix the configuration"
for what the provider's own words named as a usage limit. This test pins all three layers:
classifier -> card exit -> dispatch copy, and keeps genuine auth terminal.
"""
import time
from types import SimpleNamespace

import pytest

from agent.error_classifier import classify_api_error
from hermes_cli.kanban_db import KANBAN_RATE_LIMIT_EXIT_CODE, KANBAN_TERMINAL_PROVIDER_EXIT_CODE
from hermes_cli.turn_exit import (
    TERMINAL_PROVIDER_REASONS, TRANSIENT_PROVIDER_REASONS, turn_exit_code,
)

PROVIDER = "claude-subscription-directsdk-experimental"
WALL = ("Incomplete upstream response (first upstream attempt: status 429, capture incomplete, "
        "native retries denied: 0, upstream said: This request would exceed your account's rate limit. "
        "Please try again later.): You've hit your 5-hour limit · resets 11:20am (America/Detroit)")


class ClaudeAPIError(RuntimeError):
    """Name/attribute twin of the directsdk plugin's wrapper, built as its raise site does.

    The plugin's own classifier matches by class name for exactly the reason tests must too:
    the module loads under several import names. ``status_code``/``body``/``response`` mirror
    ``ClaudeAPIError.__init__`` (request 4973's dump: status 429, body resets_at, response
    headers from the rejected plan window)."""

    def __init__(self, message, status_code=None, *, request_id=None, resets_at=None, plan_window=None):
        if request_id:
            message += f" (request_id={request_id})"
        super().__init__(message)
        self.status_code = status_code
        self.request_id = request_id
        self.body = {"resets_at": resets_at} if resets_at else None
        if plan_window:
            self.response = SimpleNamespace(status_code=status_code, headers=dict(plan_window),
                                            text="", json=lambda: {})


def _wall_error():
    resets = time.time() + 3600
    return ClaudeAPIError(
        WALL, 429, request_id="req_011CiLkrG8ohN3wSFbwJiUC8", resets_at=resets,
        plan_window={"anthropic-ratelimit-unified-status": "rejected",
                     "anthropic-ratelimit-unified-representative-claim": "five_hour",
                     "anthropic-ratelimit-unified-reset": str(int(resets))},
    )


def test_wrapped_wall_classifies_transient_never_terminal():
    """The wrapper shape must classify into TRANSIENT_PROVIDER_REASONS — the offline replay
    agentops ran and the runtime verdict may never diverge again on this shape."""
    verdict = classify_api_error(_wall_error(), provider=PROVIDER, model="claude-opus-5-6")
    assert verdict.reason.value == "rate_limit"
    assert verdict.reason.value in TRANSIENT_PROVIDER_REASONS
    assert verdict.reason.value not in TERMINAL_PROVIDER_REASONS
    assert verdict.retryable


def test_wall_turn_exits_rate_limited_on_an_unmarked_card():
    """Same wall on an ordinary card: exit 75 so the dispatcher requeues without spending budget."""
    result = {"failed": True, "failure_reason": "rate_limit"}
    from gateway.session_kanban import _card_exit_code
    assert _card_exit_code({}, result) == KANBAN_RATE_LIMIT_EXIT_CODE
    assert _card_exit_code({"no_fallback": False}, result) == KANBAN_RATE_LIMIT_EXIT_CODE


def test_wall_turn_parks_a_no_fallback_card_by_design():
    """A pinned no-fallback card has nowhere else to go: the refusal is terminal (78) by design;
    the acceptance bar is that the copy says so (test below), not that the exit changes."""
    result = {"failed": True, "failure_reason": "rate_limit"}
    from gateway.session_kanban import _card_exit_code
    assert _card_exit_code({"no_fallback": True}, result) == KANBAN_TERMINAL_PROVIDER_EXIT_CODE
    # A genuine credential break stays terminal on BOTH card kinds (no behavior change).
    auth = {"failed": True, "failure_reason": "auth"}
    assert _card_exit_code({"no_fallback": True}, auth) == KANBAN_TERMINAL_PROVIDER_EXIT_CODE
    assert _card_exit_code({"no_fallback": False}, auth) == KANBAN_TERMINAL_PROVIDER_EXIT_CODE
    assert turn_exit_code(auth, kanban_worker=True) == KANBAN_TERMINAL_PROVIDER_EXIT_CODE


def test_terminal_copy_names_the_remap_on_a_no_fallback_card():
    """The dispatcher must not blame the credential/model configuration for what may be the
    documented quota-refusal remap on a no-fallback card (the 13-run misdiagnosis)."""
    from hermes_cli.kanban_db_dispatch import _classify_dead_worker_exit
    dead = _classify_dead_worker_exit(1770131, "host:1", 78, no_fallback=True)
    assert dead.terminal_provider is True
    assert "no fallback" in dead.error_text
    assert "usage-limit" in dead.error_text
    assert "credential or model — fix the configuration" not in dead.error_text
    assert dead.event_payload["no_fallback"] is True
    assert dead.run_outcome == "crashed"


def test_terminal_copy_unchanged_for_an_unpinned_card():
    from hermes_cli.kanban_db_dispatch import _classify_dead_worker_exit
    dead = _classify_dead_worker_exit(1770131, "host:1", 78)
    assert "the provider rejected this profile's credential or model — fix the configuration" in dead.error_text
    assert "no_fallback" not in dead.event_payload
