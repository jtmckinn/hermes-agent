"""Delegated child on a provider route with no ``reasoning_effort`` gets a level the TARGET accepts.

A cloud parent at ``max``/``xhigh`` that delegates to a route whose wire ladder is shorter — the QFN engine, whose
chat template accepts ``none``/``low``/``medium``/``high`` — handed the child the PARENT's level, and the target
answered the first child call with HTTP 400 (t_a21d137c). ``_profile_route`` already resolves the target's own
level through ``resolve_reasoning_config(cfg, model)``; the provider-route arm returns
``TaskRoute(..., route.get("reasoning_effort"), ...)``, so with the key unset ``_child_reasoning`` fell through to
``getattr(parent_agent, "reasoning_config", None)`` — the parent's live level, whatever the target thinks of it.

The fix keeps the parent's level whenever the target's wire accepts it, and otherwise clamps to the nearest level
the target accepts, using the same primitives as the entry clamp (``route_supported_efforts`` + ``clamp_effort``,
composed exactly as ``gateway/session_local.py`` and ``agent/transom/payloads.py`` do). An explicit route key or
``delegation.reasoning_effort`` still wins outright, so the per-home containment keys keep working.

The real-home I/O guard is neutralised for the whole module: the subagents package reaches
``agent.auxiliary_client``, whose import-time dependency check reads the real home (the sibling suite documents the
same failure at directory level).
"""

from __future__ import annotations

import pytest

import hermes_constants as hc
from hermes_cli import config as cfgmod
from agent.reasoning_effort import (
    clamp_effort,
    codex_supported_efforts,
    delegation_target_efforts,
    route_supported_efforts,
)
from agent.subagents import config as subagent_config
from agent.subagents import routes as subagent_routes

LOCAL_MODEL = "qwen3.6-27b"
LOCAL_URL = "http://127.0.0.1:8081/v1"
# What a Qwen function-calling chat template accepts — narrower than the OpenAI-compat ladder, so ``max``/``xhigh``
# are the levels the endpoint rejects.
LOCAL_TEMPLATE_EFFORTS = ("none", "low", "medium", "high")
CODEX_MODEL = "gpt-5.6-luna"

PARENT_MAX = {"enabled": True, "effort": "max"}
PARENT_XHIGH = {"enabled": True, "effort": "xhigh"}
PARENT_HIGH = {"enabled": True, "effort": "high"}

# The child's route as a ``custom:qfn`` delegation route resolves it.
QFN_ROUTE = {"provider": "qfn", "model": LOCAL_MODEL, "base_url": LOCAL_URL,
             "api_mode": "openai-completions"}


class _Parent:
    """The parent session as ``_resolve_child_runtime`` sees it: live level, model, provider, endpoint."""

    def __init__(self, reasoning=PARENT_MAX, *, model="anthropic/claude-opus-4.8", provider="openrouter"):
        self.reasoning_config = reasoning
        self.model = model
        self.provider = provider
        self.requested_provider = provider
        self.base_url = ""
        self.api_key = "sk-parent"
        self.api_mode = None
        self.max_tokens = None


@pytest.fixture(autouse=True)
def _no_real_home(monkeypatch):
    """The subagents package reads config through the home loader; keep every leg on an empty dict."""
    for mod in (cfgmod, hc, subagent_config):
        for name in ("load_config", "load_config_readonly", "load_config_home", "_load_config_home"):
            if hasattr(mod, name):
                monkeypatch.setattr(mod, name, dict)


def _target_template(monkeypatch, efforts):
    """What the target route knows about itself: the levels its chat template accepts.

    ``None`` means an unmanaged OpenAI-compat route, whose supported set is the OpenAI ladder itself.
    """

    def _efforts(provider, base_url, model_id):
        return efforts if (base_url == LOCAL_URL and model_id == LOCAL_MODEL) else None

    monkeypatch.setattr("hermes_cli.local_runtime.capabilities.managed_reasoning_efforts", _efforts)


def _kwargs(monkeypatch, *, parent, delegation_cfg=None, provider=None, model=None, base_url=None,
            api_mode=None, route_effort=None, route_efforts=None):
    """``_resolve_child_runtime`` for one delegation route.

    ``route_effort`` is ``TaskRoute.reasoning_effort``: the route's own key, or ``None`` when the route sets none
    (which is the defect's trigger). ``route_efforts`` is ``TaskRoute.reasoning_efforts`` — the target's declared
    ladder, the only target knowledge an endpoint that publishes nothing can give.
    """
    delegation_cfg = delegation_cfg or {}
    monkeypatch.setattr(cfgmod, "load_config_readonly", lambda: {"delegation": delegation_cfg})
    call = dict(
        model=model, override_provider=provider, override_base_url=base_url,
        override_api_key=None, override_api_mode=api_mode,
        override_acp_command=None, override_acp_args=None,
        routing_cfg=None, override_reasoning_effort=route_effort,
    )
    if route_efforts is not None:
        # Passed only when a ladder is in play, so a tree without the parameter still runs the plain-route
        # cases and fails them for the behaviour, not for a missing keyword.
        call["override_reasoning_efforts"] = route_efforts
    return subagent_config._resolve_child_runtime(parent, delegation_cfg, "sk-parent", **call)


# --- the defect -------------------------------------------------------------------------------------------


def test_parent_at_max_delegating_to_qfn_without_route_key_is_not_max(monkeypatch):
    _target_template(monkeypatch, LOCAL_TEMPLATE_EFFORTS)
    kwargs = _kwargs(monkeypatch, parent=_Parent(PARENT_MAX), **QFN_ROUTE)
    effort = kwargs["reasoning_config"]["effort"]
    assert effort != "max"
    assert effort in LOCAL_TEMPLATE_EFFORTS


def test_parent_at_xhigh_delegating_to_qfn_without_route_key_is_not_xhigh(monkeypatch):
    _target_template(monkeypatch, LOCAL_TEMPLATE_EFFORTS)
    kwargs = _kwargs(monkeypatch, parent=_Parent(PARENT_XHIGH), **QFN_ROUTE)
    effort = kwargs["reasoning_config"]["effort"]
    assert effort != "xhigh"
    assert effort in LOCAL_TEMPLATE_EFFORTS


def test_clamp_lands_on_the_target_declared_level(monkeypatch):
    """The inherited level is clamped with the canonical helper, not an ad-hoc table."""
    _target_template(monkeypatch, LOCAL_TEMPLATE_EFFORTS)
    kwargs = _kwargs(monkeypatch, parent=_Parent(PARENT_MAX), **QFN_ROUTE)
    assert kwargs["reasoning_config"] == {"enabled": True, "effort": clamp_effort("max", LOCAL_TEMPLATE_EFFORTS)}


def test_clamp_uses_the_target_route_knowledge(monkeypatch):
    """A target that accepts the whole OpenAI-compat ladder keeps ``max`` — the clamp is target-derived."""
    assert "max" in route_supported_efforts("openrouter", "anthropic/claude-opus-4.8", None, "")
    _target_template(monkeypatch, None)
    kwargs = _kwargs(monkeypatch, parent=_Parent(PARENT_MAX), model=LOCAL_MODEL, base_url=LOCAL_URL,
                     provider="openai-completions-target", api_mode="openai-completions")
    assert kwargs["reasoning_config"] == PARENT_MAX


def test_codex_target_is_clamped_to_its_model_generation(monkeypatch):
    """Variant-aware: a Codex target's set depends on the model and the wire (GPT-5.6 ``ultra`` etc.)."""
    _target_template(monkeypatch, None)
    supported = codex_supported_efforts(CODEX_MODEL)
    kwargs = _kwargs(monkeypatch, parent=_Parent(PARENT_MAX), provider="openai-codex", model=CODEX_MODEL,
                     base_url="", api_mode="codex_app_server")
    effort = kwargs["reasoning_config"]["effort"]
    assert effort in supported
    assert effort == clamp_effort("max", supported)


# --- neighbours that must not move ------------------------------------------------------------------------


def test_level_the_target_accepts_is_unchanged(monkeypatch):
    """Cloud-to-cloud at a supported level: the parent's level passes through byte-identical."""
    _target_template(monkeypatch, LOCAL_TEMPLATE_EFFORTS)
    kwargs = _kwargs(monkeypatch, parent=_Parent(PARENT_HIGH), **QFN_ROUTE)
    assert kwargs["reasoning_config"] == PARENT_HIGH


def test_route_with_explicit_reasoning_effort_keeps_it(monkeypatch):
    _target_template(monkeypatch, LOCAL_TEMPLATE_EFFORTS)
    kwargs = _kwargs(monkeypatch, parent=_Parent(PARENT_MAX), route_effort="xhigh", **QFN_ROUTE)
    assert kwargs["reasoning_config"] == {"enabled": True, "effort": "xhigh"}


def test_delegation_reasoning_effort_key_still_wins(monkeypatch):
    """The per-home containment key stays first precedence (retirement is @pve's call, not this patch's)."""
    _target_template(monkeypatch, LOCAL_TEMPLATE_EFFORTS)
    kwargs = _kwargs(monkeypatch, parent=_Parent(PARENT_MAX),
                     delegation_cfg={"reasoning_effort": "low"}, **QFN_ROUTE)
    assert kwargs["reasoning_config"] == {"enabled": True, "effort": "low"}


def test_profile_route_resolved_reasoning_passes_through(monkeypatch):
    """A profile route carries its profile's own resolved config — never touched by the target clamp."""
    _target_template(monkeypatch, LOCAL_TEMPLATE_EFFORTS)
    resolved = subagent_config.ResolvedReasoning({"enabled": True, "effort": "minimal"})
    kwargs = _kwargs(monkeypatch, parent=_Parent(PARENT_MAX), route_effort=resolved, **QFN_ROUTE)
    assert kwargs["reasoning_config"] == {"enabled": True, "effort": "minimal"}


def test_disabled_reasoning_stays_disabled(monkeypatch):
    _target_template(monkeypatch, LOCAL_TEMPLATE_EFFORTS)
    kwargs = _kwargs(monkeypatch, parent=_Parent({"enabled": False}), **QFN_ROUTE)
    assert kwargs["reasoning_config"] == {"enabled": False}


def test_child_on_the_parent_route_keeps_the_parent_level(monkeypatch):
    """No route override at all: the child runs on the parent's own route, so its level is already valid."""
    _target_template(monkeypatch, LOCAL_TEMPLATE_EFFORTS)
    kwargs = _kwargs(monkeypatch, parent=_Parent(PARENT_MAX))
    assert kwargs["reasoning_config"] == PARENT_MAX


def test_unknown_key_warns_and_inherits_a_valid_level(monkeypatch, caplog):
    """A typo still inherits (routes.py keeps its typo rule), and the inherited level is target-valid."""
    _target_template(monkeypatch, LOCAL_TEMPLATE_EFFORTS)
    kwargs = _kwargs(monkeypatch, parent=_Parent(PARENT_MAX), route_effort="bogus", **QFN_ROUTE)
    assert kwargs["reasoning_config"]["effort"] in LOCAL_TEMPLATE_EFFORTS


# --- the fleet's actual target: an endpoint that publishes NOTHING ------------------------------------------
# The managed-llama.cpp probe above is not the fleet's shape. The QFN route is vLLM behind
# ``custom:served-local-orca`` on VM108, read back on 2026-12-13 (this card): ``reasoning_effort=max`` returns
# HTTP 400 ``Supported types are xhigh (default), medium, and low``, the OpenAI error body's ``supported``
# field is empty, and there is no capability endpoint. So Hermes' table says "OpenAI-compat, accepts max",
# the probe says nothing, and the alias has no catalog row — target knowledge has to be declared.

VLLM_DECLARED_LADDER = ["low", "medium", "xhigh"]
SYNTHETIC_ALIAS = "synthetic-qfn-alias-9b"


def test_an_unmanaged_alias_publishes_no_ladder_at_all(monkeypatch):
    """The starting point the fix must survive: with nothing declared, Hermes honestly knows nothing."""
    _target_template(monkeypatch, None)
    assert delegation_target_efforts("custom", SYNTHETIC_ALIAS, "chat_completions", LOCAL_URL) is None


def test_declared_ladder_in_the_delegation_block_fits_the_inherited_level(monkeypatch):
    """The fleet remedy: one ``reasoning_efforts`` on the root home's delegation block, no per-home level."""
    _target_template(monkeypatch, None)
    kwargs = _kwargs(monkeypatch, parent=_Parent(PARENT_MAX),
                     delegation_cfg={"reasoning_efforts": VLLM_DECLARED_LADDER}, **QFN_ROUTE)
    assert kwargs["reasoning_config"] == {"enabled": True, "effort": "xhigh"}


def test_declared_ladder_on_the_route_entry_reaches_the_clamp(monkeypatch):
    """``reasoning_efforts`` on a ``routing.provider_routes`` entry travels with the TaskRoute."""
    _target_template(monkeypatch, None)
    kwargs = _kwargs(monkeypatch, parent=_Parent(PARENT_MAX),
                     route_efforts=VLLM_DECLARED_LADDER, **QFN_ROUTE)
    assert kwargs["reasoning_config"] == {"enabled": True, "effort": "xhigh"}


def test_route_entry_declaration_is_read_off_the_route_entry(monkeypatch):
    """The key is read where the rest of the route entry is read (``_resolve_route``)."""
    route = subagent_routes._resolve_route(
        {"provider": "custom", "model": SYNTHETIC_ALIAS, "base_url": LOCAL_URL,
         "api_key": "k", "reasoning_efforts": VLLM_DECLARED_LADDER},
        _Parent(PARENT_MAX), "default",
    )
    assert route.error is None
    assert tuple(route.reasoning_efforts) == ("low", "medium", "xhigh")


def test_declaration_that_admits_the_parent_level_changes_nothing(monkeypatch):
    """Neighbour (c) for a declared ladder: a target that takes ``max`` keeps the parent's level exactly."""
    _target_template(monkeypatch, None)
    kwargs = _kwargs(monkeypatch, parent=_Parent(PARENT_MAX),
                     route_efforts=["low", "medium", "xhigh", "max"], **QFN_ROUTE)
    assert kwargs["reasoning_config"] == PARENT_MAX


def test_unparseable_declaration_inherits_unchanged(monkeypatch):
    """A junk declaration must not invent a level: unknown names leave the ladder unknown."""
    _target_template(monkeypatch, None)
    kwargs = _kwargs(monkeypatch, parent=_Parent(PARENT_MAX), route_efforts=["bogus"], **QFN_ROUTE)
    assert kwargs["reasoning_config"] == PARENT_MAX


def test_explicit_level_beats_a_declaration_even_when_the_target_might_reject_it(monkeypatch):
    """Neighbour (a) with a ladder present: an explicit statement of intent is never second-guessed."""
    _target_template(monkeypatch, None)
    kwargs = _kwargs(monkeypatch, parent=_Parent(PARENT_MAX), route_effort="max",
                     route_efforts=VLLM_DECLARED_LADDER, **QFN_ROUTE)
    assert kwargs["reasoning_config"] == {"enabled": True, "effort": "max"}


def test_declaration_wins_over_the_built_in_table():
    """A declared ladder is more specific knowledge of that endpoint than any generic table row."""
    ladder = delegation_target_efforts("openrouter", "anthropic/claude-opus-4.8", None, "",
                                       declared=VLLM_DECLARED_LADDER)
    assert set(ladder or ()) == set(VLLM_DECLARED_LADDER)
    assert "max" not in (ladder or ())
