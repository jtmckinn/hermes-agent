"""The HTPC merge must preserve task teardown and upstream bounded owner tracking."""
import ast
import os
from pathlib import Path
import threading
import time


SOURCE = Path(os.environ.get('HTPC_MERGE_SOURCE', Path(__file__).parents[2] / 'tools/browser_use_cli.py'))


def _tree():
    text = SOURCE.read_text(encoding='utf-8-sig')
    assert '<<<<<<< HEAD' not in text, 'HTPC merge is still unresolved'
    return ast.parse(text)


def _register():
    tree = _tree()
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'register_driven_daemon')
    namespace = {
        'Optional': __import__('typing').Optional,
        '_daemon_lock': lambda d: threading.RLock(),
        '_driven_daemons_lock': threading.RLock(),
        '_driven_daemons': {}, '_daemon_owners': {}, '_daemon_tasks': {},
        '_daemon_calls_in_flight': {}, '_daemon_last_use': {},
        'hermes_home_key': lambda: 'fixture-home', 'time': time,
    }
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), 'exec'), namespace)
    return namespace['register_driven_daemon'], namespace


def test_unnamed_call_keeps_task_without_recording_none_owner():
    register, state = _register()
    daemon = ('fixture', 'shared')
    register(daemon, None, 'task-a')
    assert daemon not in state['_daemon_owners']
    assert state['_daemon_tasks'][daemon] == {'task-a'}
    assert state['_daemon_calls_in_flight'][daemon] == 1
    assert state['_driven_daemons'][daemon] == 'fixture-home'


def test_named_tasks_and_owner_sets_are_both_preserved():
    register, state = _register()
    daemon = ('fixture', 'named')
    register(daemon, 'owner-a', 'task-a')
    register(daemon, 'owner-b', 'task-b')
    assert state['_daemon_owners'][daemon] == {'owner-a', 'owner-b'}
    assert state['_daemon_tasks'][daemon] == {'task-a', 'task-b'}
    assert state['_daemon_calls_in_flight'][daemon] == 2
    assert state['_daemon_last_use'][daemon] > 0


def test_legacy_two_argument_registration_retains_default_task():
    register, state = _register()
    daemon = ('fixture', 'legacy')
    register(daemon, 'owner-a')
    assert state['_daemon_tasks'][daemon] == {'default'}


def test_dispatch_preserves_optional_owner_and_task_argument():
    tree = _tree()
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == 'register_driven_daemon']
    assert len(calls) == 1
    call = calls[0]
    assert len(call.args) == 3
    assert isinstance(call.args[1], ast.IfExp)
    assert isinstance(call.args[1].test, ast.Name) and call.args[1].test.id == 'session'
    assert isinstance(call.args[1].orelse, ast.Constant) and call.args[1].orelse.value is None
    assert isinstance(call.args[2], ast.Name) and call.args[2].id == 'task_id'


def test_schema_keeps_upstream_conversation_tab_contract():
    tree = _tree()
    strings = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    assert any('Named isolated browser session' in s and "this conversation's own tab" in s for s in strings)
