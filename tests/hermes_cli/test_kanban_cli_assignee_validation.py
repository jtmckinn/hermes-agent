"""CLI-path regression coverage for the kanban assignee guard (t_9da1b1a7).

Every case runs the real ``python -m hermes_cli.main`` process — the same entry the
``hermes kanban`` binary uses — not the agent tool hook that
``plugins/kanban-assignee-guard`` already guards. The defect class: a CLI-created card
carrying a chat handle or typo as assignee sat undispatched for hours
(``t_acb7258a`` 3 h 25 m, ``t_3dcfda95`` 235 h) with all telemetry green.

Contract proven here (fail-the-command, rc 2): non-profile assignees fail every CLI
write path naming the offending value, the handle case additionally names 'default',
and valid ids / absent values / 'none' behave exactly as before.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]


def _run_hermes(home: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["HERMES_HOME"] = str(home)
    env["HERMES_KANBAN_HOME"] = str(home)
    for name in ("HERMES_KANBAN_BOARD", "HERMES_KANBAN_DB",
                 "HERMES_KANBAN_WORKSPACES_ROOT", "HERMES_KANBAN_TASK",
                 "HERMES_DELEGATED_CHILD_CONTEXT"):
        env.pop(name, None)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [os.sys.executable, "-m", "hermes_cli.main", *args],
        cwd=ROOT, env=env, capture_output=True, text=True, check=False, timeout=60,
    )


@pytest.fixture
def home(tmp_path) -> Path:
    h = tmp_path / "hermes"
    h.mkdir()
    # A live synthetic profile: dir + an identity marker (hermes_constants
    # .named_profile_is_live), so 'alice' is a valid profile id in this home.
    alice = h / "profiles" / "alice"
    alice.mkdir(parents=True)
    (alice / "config.yaml").write_text("display:\n  interface: cli\n", encoding="utf-8")
    return h


def _create(home: Path, title: str, *extra: str) -> subprocess.CompletedProcess[str]:
    return _run_hermes(home, "kanban", "create", title, *extra)


def _task_ids(home: Path) -> list[str]:
    out = _run_hermes(home, "kanban", "list", "--json")
    assert out.returncode == 0, out.stderr
    return [t["id"] for t in json.loads(out.stdout)]


# --- create ---

def test_create_with_chat_handle_fails_and_names_default(home):
    """`--assignee hermes` (the default profile's chat handle) must fail loudly, not file
    an undispatchable card — the exact value that sat dead for 3h25m on 2026-12-24."""
    res = _create(home, "handle card", "--assignee", "hermes")
    assert res.returncode == 2
    assert "'hermes'" in res.stderr
    assert "chat handle" in res.stderr
    assert "default" in res.stderr
    assert _task_ids(home) == []  # and nothing was created


def test_create_with_at_handle_fails(home):
    res = _create(home, "at handle", "--assignee", "@hermes")
    assert res.returncode == 2
    assert "default" in res.stderr
    assert _task_ids(home) == []


def test_create_with_unknown_profile_fails(home):
    res = _create(home, "typo card", "--assignee", "nosuchprofile")
    assert res.returncode == 2
    assert "'nosuchprofile'" in res.stderr
    assert "not a Hermes profile id" in res.stderr
    assert _task_ids(home) == []


def test_create_with_valid_profile_id_behaves_as_today(home):
    for assignee in ("default", "alice"):
        res = _create(home, f"valid {assignee}", "--assignee", assignee)
        assert res.returncode == 0, res.stderr
    out = _run_hermes(home, "kanban", "list", "--json")
    rows = json.loads(out.stdout)
    assert sorted(r["assignee"] for r in rows) == ["alice", "default"]


def test_create_without_assignee_unchanged(home):
    res = _create(home, "unassigned")
    assert res.returncode == 0, res.stderr
    assert len(_task_ids(home)) == 1


# --- assign / reassign ---

def test_assign_to_handle_fails_without_touching_task(home):
    _create(home, "assign target", "--assignee", "alice")
    tid = _task_ids(home)[0]
    res = _run_hermes(home, "kanban", "assign", tid, "hermes")
    assert res.returncode == 2
    assert "'hermes'" in res.stderr and "default" in res.stderr
    show = _run_hermes(home, "kanban", "show", tid, "--json")
    assert json.loads(show.stdout)["task"]["assignee"] == "alice"  # unchanged


def test_assign_valid_none_and_reassign_contract(home):
    _create(home, "assign target", "--assignee", "alice")
    tid = _task_ids(home)[0]
    assert _run_hermes(home, "kanban", "assign", tid, "default").returncode == 0
    assert _run_hermes(home, "kanban", "reassign", tid, "nosuchprofile").returncode == 2
    assert _run_hermes(home, "kanban", "reassign", tid, "none").returncode == 0  # unassign still works
    show = _run_hermes(home, "kanban", "show", tid, "--json")
    assert not json.loads(show.stdout)["task"].get("assignee")


# --- request-review --reviewer ---

def test_request_review_with_handle_reviewer_fails_before_touching_task(home):
    _create(home, "review target", "--assignee", "alice")
    tid = _task_ids(home)[0]
    res = _run_hermes(home, "kanban", "request-review", tid,
                      "--summary", "done", "--reviewer", "hermes")
    assert res.returncode == 2
    assert "--reviewer" in res.stderr and "default" in res.stderr
    show = _run_hermes(home, "kanban", "show", tid, "--json")
    assert show.stdout  # task untouched, still assignee alice, status untouched
    assert json.loads(show.stdout)["task"]["assignee"] == "alice"


# --- swarm ---

def test_swarm_rejects_nonprofile_worker_verifier_synthesizer(home):
    for args, needle in (
        (["--worker", "hermes:task1", "--verifier", "alice", "--synthesizer", "alice"], "--worker"),
        (["--worker", "alice:task1", "--verifier", "nosuchprofile", "--synthesizer", "alice"], "--verifier"),
        (["--worker", "alice:task1", "--verifier", "alice", "--synthesizer", "hermes"], "--synthesizer"),
    ):
        res = _run_hermes(home, "kanban", "swarm", "goal", *args)
        assert res.returncode == 2, (args, res.stderr)
        assert needle in res.stderr
    assert _task_ids(home) == []


def test_swarm_accepts_valid_profiles(home):
    res = _run_hermes(home, "kanban", "swarm", "goal",
                      "--worker", "alice:task1", "--verifier", "alice", "--synthesizer", "default")
    assert res.returncode == 0, res.stderr
    assert len(_task_ids(home)) >= 3


# --- read paths untouched (assignee as a filter must keep accepting dead names) ---

def test_list_assignee_filter_still_accepts_dead_names(home):
    res = _run_hermes(home, "kanban", "list", "--assignee", "nosuchprofile", "--json")
    assert res.returncode == 0
    assert json.loads(res.stdout) == []
