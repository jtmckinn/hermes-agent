"""A card marked ``no_fallback`` runs on its pinned route or fails; it never borrows the profile chain.

Body prose ("no QFN fallback") is not machine readable: a pinned card whose route refused with a
billing error silently finished on the profile's ``fallback_providers``. Unmarked cards keep the chain.
"""
import json
import sqlite3
from contextlib import closing
from types import SimpleNamespace

import pytest

from gateway.session_worker_construct import _fallback_chain
from hermes_cli import kanban_db as kb
from hermes_cli.kanban_db_connect import connect

CHAIN = [{"provider": "custom:local", "model": "local-model"}]


@pytest.fixture
def board(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    monkeypatch.delenv("HERMES_DELEGATED_CHILD_CONTEXT", raising=False)
    monkeypatch.setattr("hermes_cli.profiles.resolve_profile_env", lambda name: str(tmp_path))
    with closing(connect()) as conn:
        yield conn, tmp_path


def _chain_for(conn, home, task_id):
    """The chain the owner hands this card's worker, through the real claim -> policy path."""
    from gateway.session_contract import SessionActor
    from gateway.session_kanban import build_kanban_policy
    kb.recompute_ready(conn)
    task = kb.claim_task(conn, task_id)
    runner = SimpleNamespace(_refresh_fallback_model=lambda: list(CHAIN))
    authority = SimpleNamespace(profile_id=str(home), runner=runner)
    actor = SessionActor("owner", str(home), frozenset({"session:create"}), "transport")
    policy, _ = build_kanban_policy(
        SimpleNamespace(authority=authority, actor=actor, native_owner=True),
        dict(board="default", task_id=task.id, run_id=task.current_run_id, claim_lock=task.claim_lock),
        {"model": {"default": "m", "provider": "anthropic"}, "fallback_providers": CHAIN})
    return policy, _fallback_chain(authority, policy)


def _create(conn, home, **kw):
    return kb.create_task(conn, title="t", assignee="default", workspace_kind="dir", workspace_path=str(home), **kw)


def test_marked_card_gets_no_chain(board):
    conn, home = board
    tid = _create(conn, home, model_override="m", provider_override="anthropic", no_fallback=True)
    assert kb.get_task(conn, tid).no_fallback is True
    assert _chain_for(conn, home, tid)[1] is None


def test_unmarked_pinned_card_keeps_the_profile_chain(board):
    conn, home = board
    tid = _create(conn, home, model_override="m", provider_override="anthropic")
    assert _chain_for(conn, home, tid)[1] == CHAIN


def test_policy_frozen_before_the_field_existed_keeps_the_chain(board):
    conn, home = board
    tid = _create(conn, home, model_override="m", provider_override="anthropic")
    policy, _ = _chain_for(conn, home, tid)
    from dataclasses import replace
    context = json.loads(policy.kanban_json)
    context.pop("no_fallback")
    authority = SimpleNamespace(runner=SimpleNamespace(_refresh_fallback_model=lambda: list(CHAIN)))
    assert _fallback_chain(authority, replace(policy, kanban_json=json.dumps(context))) == CHAIN


def test_mark_needs_a_model_pin(board):
    conn, home = board
    with pytest.raises(ValueError, match="no_fallback requires"):
        _create(conn, home, no_fallback=True)
    tid = _create(conn, home)
    with pytest.raises(ValueError, match="no_fallback requires"):
        kb.set_model_override(conn, tid, None, no_fallback=True)


def test_repin_keeps_the_mark_and_clearing_the_pin_drops_it(board):
    conn, home = board
    tid = _create(conn, home, model_override="m", provider_override="anthropic", no_fallback=True)
    kb.set_model_override(conn, tid, "m2", provider="other")
    assert kb.get_task(conn, tid).no_fallback is True
    kb.set_model_override(conn, tid, "m2", provider="other", no_fallback=False)
    assert kb.get_task(conn, tid).no_fallback is False
    kb.set_model_override(conn, tid, "m2", provider="other", no_fallback=True)
    kb.set_model_override(conn, tid, None)
    assert kb.get_task(conn, tid).no_fallback is False


def test_existing_board_gains_the_column_unmarked(board):
    conn, home = board
    tid = _create(conn, home, model_override="m", provider_override="anthropic")
    path = conn.execute("PRAGMA database_list").fetchone()[2]
    conn.execute("ALTER TABLE tasks DROP COLUMN no_fallback")
    conn.commit()
    from hermes_cli import kanban_db_connect as kbc
    with closing(sqlite3.connect(path)) as raw:
        raw.row_factory = sqlite3.Row
        kbc._migrate_add_optional_columns(raw)
        assert kb.get_task(raw, tid).no_fallback is False


def test_cli_and_tool_surfaces_carry_the_mark(board, capsys):
    import argparse
    from hermes_cli import kanban as cli
    from hermes_cli.kanban_parser import build_parser
    from tools.kanban_tools_schemas import KANBAN_CREATE_SCHEMA
    conn, home = board
    parser = argparse.ArgumentParser()
    build_parser(parser.add_subparsers())
    tid = _create(conn, home)
    args = parser.parse_args(["kanban", "set-model", tid, "m", "--provider", "anthropic", "--no-fallback"])
    assert cli._cmd_set_model(args) == 0
    assert "no fallback" in capsys.readouterr().out
    assert kb.get_task(conn, tid).no_fallback is True
    assert "no_fallback" in KANBAN_CREATE_SCHEMA["parameters"]["properties"]


@pytest.mark.parametrize("reason, strict_code, ordinary_code", [
    ("billing", 78, 75), ("rate_limit", 78, 75), ("upstream_rate_limit", 78, 75),
    ("overloaded", 75, 75), ("timeout", 75, 75), ("server_error", 75, 75),  # an outage is not a refusal
    ("auth", 78, 78), (None, 1, 1),
])
def test_only_a_refusal_parks_a_strict_card(reason, strict_code, ordinary_code):
    from gateway.session_kanban import _card_exit_code
    result = {"failed": True, "failure_reason": reason}
    assert _card_exit_code({"no_fallback": True}, result) == strict_code
    assert _card_exit_code({"no_fallback": False}, result) == ordinary_code
    assert _card_exit_code({}, result) == ordinary_code  # policy frozen before the field existed


def test_quota_refusal_during_credential_resolution_parks_a_strict_card(monkeypatch):
    from gateway.session_kanban import _card_exit_code
    from hermes_cli.auth import AuthError
    monkeypatch.setattr("hermes_cli.auth.is_rate_limited_auth_error", lambda exc: True)
    exc = AuthError("quota exhausted")
    assert _card_exit_code({"no_fallback": True}, exc=exc) == 78
    assert _card_exit_code({}, exc=exc) == 75
    assert _card_exit_code({"no_fallback": True}, exc=ValueError("bug")) == 1
