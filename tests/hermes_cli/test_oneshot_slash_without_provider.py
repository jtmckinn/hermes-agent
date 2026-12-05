"""A one-shot slash command answers when no provider resolves (t_af2e0ab7).

`hermes chat -q '/memory reject <id>'` is the documented headless memory-review route: the command
reads and writes the on-disk pending store and never needs a model turn. It used to abort with
``Unknown provider 'custom:<name>'`` — rc 1, handler never run — whenever the home's own config
pinned a ``custom:<name>`` provider without the matching ``providers:`` definition, because the
pre-turn credential resolution in front of ``chat()`` gates the MODEL turn, not the command.

A query that is not a slash command must keep failing loudly: the fix never turns a real model
turn into a silent local answer.
"""
from types import SimpleNamespace

import pytest

import cli
from hermes_cli import cli_chat_turn_mixin as cli_chat_turn
from hermes_cli.auth import AuthError
from hermes_cli.cli_agent_setup_mixin import CLIAgentSetupMixin
from hermes_cli.cli_chat_turn_mixin import CLIChatTurnMixin

UNRESOLVABLE = AuthError("Unknown provider 'custom:fixture'.", provider="custom:fixture",
                         code="invalid_provider")


def _shell(monkeypatch, *, single_query=True):
    """A CLI shell whose provider resolution always fails, with the command route observed."""

    def resolve(**kwargs):
        raise UNRESOLVABLE

    monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider", resolve)
    shell = CLIAgentSetupMixin.__new__(CLIAgentSetupMixin)
    shell.model = "fixture-model"
    shell.requested_provider = "custom:fixture"
    shell._explicit_api_key = shell._explicit_base_url = None
    shell._fallback_model = []
    shell.tool_progress_mode = "off"
    shell.session_id = "fixture-session"
    shell._last_turn_result = None
    shell._single_query_mode = single_query
    shell._secret_capture_callback = lambda *a, **k: None
    shell._claim_active_session = lambda *a, **k: True
    shell._show_security_advisories = lambda: None
    shell._print_exit_summary = lambda **k: None
    shell.console = SimpleNamespace(print=lambda *a, **k: None)
    shell.chat = CLIChatTurnMixin.chat.__get__(shell)
    answered = []
    shell.process_command = lambda command: answered.append(command) or True
    monkeypatch.setattr(cli, "_should_seed_interactive", lambda *a, **k: False)
    monkeypatch.setattr(cli, "_collect_query_images", lambda q, i: (q, []))
    monkeypatch.setattr(cli, "_collect_kanban_task_images", lambda imgs: [])
    monkeypatch.setattr(cli, "_finalize_single_query", lambda c: None)
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_GOAL_MODE", raising=False)
    return shell, answered


def test_oneshot_slash_command_is_answered_without_a_resolvable_provider(monkeypatch):
    shell, answered = _shell(monkeypatch)

    with pytest.raises(SystemExit) as excinfo:
        cli._run_single_query_mode(shell, "/memory reject deadbeef", None, False, True)

    assert answered == ["/memory reject deadbeef"]
    assert excinfo.value.code == 0
    assert shell._last_turn_result == {"completed": True, "local_command": True}


def test_oneshot_model_query_still_fails_loudly_on_the_same_pin(monkeypatch):
    shell, answered = _shell(monkeypatch)

    with pytest.raises(SystemExit) as excinfo:
        cli._run_single_query_mode(shell, "summarise this repo", None, False, True)

    assert answered == []  # no local answer substituted for the model turn
    assert excinfo.value.code == 1
    assert shell._last_turn_result is None


def test_local_slash_fallback_is_one_shot_only(monkeypatch):
    """Mid-session input is dispatched by the REPL loop, so chat() must keep aborting there."""
    shell, answered = _shell(monkeypatch, single_query=False)

    assert cli_chat_turn._answer_oneshot_slash_locally(shell, "/memory reject deadbeef") is False
    assert answered == []


def test_local_command_result_exits_zero_for_a_kanban_worker(monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_fixture")
    assert cli._single_query_exit_code({"completed": True, "local_command": True}) == 0


def test_quiet_oneshot_slash_command_is_answered_without_a_resolvable_provider(monkeypatch):
    """`-Q -q '/memory ...'` gates credentials one level earlier and must defer the same way."""
    shell, answered = _shell(monkeypatch)

    with pytest.raises(SystemExit) as excinfo:
        cli._run_single_query_mode(shell, "/memory pending", None, True, True)

    assert answered == ["/memory pending"]
    assert excinfo.value.code == 0
    assert shell._last_turn_result == {"completed": True, "local_command": True}


def test_quiet_oneshot_model_query_still_fails_loudly_on_the_same_pin(monkeypatch):
    shell, answered = _shell(monkeypatch)

    with pytest.raises(SystemExit) as excinfo:
        cli._run_single_query_mode(shell, "summarise this repo", None, True, True)

    assert answered == []
    assert excinfo.value.code == 1
