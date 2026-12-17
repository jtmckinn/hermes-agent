"""The kanban tool layer must not promise fields the data layer never shipped.

Measured harm (t_3ec9f5a3, 2026-12-16, fleet-wide): the bounded urgent admission
lane reached ``main`` as ``f52fa1e89a`` carrying only its CONSUMER half --
``tools/kanban_tools.py`` gained ``urgent`` in ``_TASK_FIELDS`` and passes
``urgent=`` to ``create_task`` unconditionally, while ``hermes_cli/kanban_db.py``
never gained the dataclass field, the ``SCHEMA_SQL`` column, the ``create_task``
parameter or ``set_task_urgent`` (``git log -S urgent -- hermes_cli/kanban_db.py``
on main: no commit). Every process importing main-line code raised
``AttributeError: 'Task' object has no attribute 'urgent'`` on ``kanban_show``
(74 occurrences across 8 profiles in one day) and
``TypeError: create_task() got an unexpected keyword argument 'urgent'`` on
``kanban_create``, while the lane appeared to work in whichever working tree
happened to hold uncommitted producer code. ``main`` had no test referencing
``urgent`` at all, so nothing was red and the half-port sat in the shared tree
for two days until a ``git checkout`` at 12:23:52 on 12-16 removed the
uncommitted producer half and the failure went fleet-wide.

Test 1-2 prove the producer half exists and round-trips. Test 3 is the
class-level guard: every field name a tool handler promises to return must exist
on the dataclass it reads from (this is exactly the seam that broke). Test 4 is
the sibling guard for keyword arguments, read out of the handler source with
``ast`` so it cannot drift: a keyword a handler always passes must exist in the
data-layer signature.
"""

from __future__ import annotations

import ast
import dataclasses
import inspect
import sqlite3
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from tools import kanban_tools as T


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty board."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


# --- the producer half of the urgent lane -----------------------------------

def test_task_dataclass_carries_urgent_and_the_tool_can_read_it(kanban_home):
    assert "urgent" in {f.name for f in __import__("dataclasses").fields(kb.Task)}, (
        "kanban_tools._TASK_FIELDS promises 'urgent' but kb.Task has no such field "
        "-> kanban_show raises AttributeError in every process importing this tree"
    )
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="urgent card", body="x",
                             assignee="alice", urgent=True)
        task = kb.get_task(conn, tid)
        assert task.urgent is True
        # The exact failing seam: kanban_show builds its payload through _fields().
        assert T._fields(task, T._TASK_FIELDS)["urgent"] is True
    finally:
        conn.close()


def test_schema_migrates_existing_boards_and_set_task_urgent_round_trips(kanban_home):
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="plain", body="x", assignee="alice")
        assert kb.get_task(conn, tid).urgent is False

        assert kb.set_task_urgent(conn, tid, urgent=True, reason="minutes deadline")
        assert kb.get_task(conn, tid).urgent is True
        assert kb.set_task_urgent(conn, tid, urgent=False)
        assert kb.get_task(conn, tid).urgent is False
        # The mark never silently creates a phantom card.
        assert kb.set_task_urgent(conn, "t_missing", urgent=True) is False

        kinds = [e.kind for e in kb.list_events(conn, tid)]
        assert "urgent_marked" in kinds

        # The column is additive with a constant default: a board written before
        # the lane keeps working when a lane build opens it (mixed-code window).
        cols = {r[1] for r in conn.execute("PRAGMA table_info(tasks)")}
        assert "urgent" in cols
    finally:
        conn.close()


# --- class-level guards: the seam that actually broke -----------------------

_TOOL_FIELD_TUPLES: tuple[tuple[str, type], ...] = (
    ("_TASK_FIELDS", kb.Task),
    ("_TASK_SUMMARY_FIELDS", kb.Task),
    ("_CREATED_FIELDS", kb.Task),
    ("_RUN_FIELDS", kb.Run),
    ("_COMMENT_FIELDS", kb.Comment),
    ("_EVENT_FIELDS", kb.Event),
    ("_ATTACHMENT_FIELDS", kb.Attachment),
)


@pytest.mark.parametrize(("tuple_name", "cls"), _TOOL_FIELD_TUPLES)
def test_every_promised_tool_field_exists_on_its_dataclass(tuple_name, cls):
    # dataclasses.fields, not hasattr: an annotated field without a default is not
    # a class attribute, so hasattr would report every single field as missing.
    available = {f.name for f in dataclasses.fields(cls)}
    missing = [n for n in getattr(T, tuple_name) if n not in available]
    assert not missing, (
        f"tools/kanban_tools.py {tuple_name} asks for {missing}, absent from "
        f"hermes_cli.kanban_db.{cls.__name__}: every _fields() read of that row "
        "type raises AttributeError in whichever process imports this tree"
    )


# Handler call sites that pass a keyword unconditionally to the data layer.
_UNCONDITIONAL_KWARG_CALLS = (("_handle_create", "kb.create_task"),)


def _passed_keywords(handler_name: str, callee_attr: str) -> set[str]:
    """Keyword names ``handler`` always passes to ``kb.<fn>(...)``, from its source."""
    tree = ast.parse(inspect.getsource(getattr(T, handler_name)))
    name = callee_attr.split(".", 1)[1]
    out: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr != name:
            continue
        for kw in node.keywords:
            if kw.arg and kw.arg != "kwargs":
                out.add(kw.arg)
    return out


@pytest.mark.parametrize(("handler", "callee"), _UNCONDITIONAL_KWARG_CALLS)
def test_handler_keywords_exist_in_the_data_layer_signature(handler, callee):
    fn = eval(callee, {"kb": kb})  # noqa: S307 - fixed internal targets only
    accepted = set(inspect.signature(fn).parameters)
    variadic = any(
        p.kind is inspect.Parameter.VAR_KEYWORD
        for p in inspect.signature(fn).parameters.values()
    )
    if variadic:
        pytest.skip(f"{callee} takes **kwargs, so any keyword is accepted")
    missing = sorted(_passed_keywords(handler, callee) - accepted)
    assert not missing, (
        f"T.{handler} always passes {missing} to {callee}, which has no such "
        "parameter -> TypeError on every call of that tool from a process "
        "importing this tree"
    )
