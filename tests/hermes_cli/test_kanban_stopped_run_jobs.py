"""What a stopped Kanban run leaves running (t_07481a1f). A real worker process binds the terminal
fence and starts its jobs through the real process registry; only the model is missing."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli.kanban_db_context import render_worker_context
from tools import worker_terminal_fence as wtf

pytestmark = [pytest.mark.platforms("linux"), pytest.mark.live_system_guard_bypass]

ROOT = Path(__file__).resolve().parents[2]
CAP = 60

WORKER = """
import json, os, sys, time
from agent import runtime_session_store
from tools import worker_terminal_fence as wtf
from terminal_backends.process_registry import process_registry
runtime_session_store._worker_process = True  # as ``worker.adopt`` leaves it: jobs outlive the worker
identity = wtf.bind_worker_fence({"session_id": "s", "execution_id": "e"}, home=os.environ["HERMES_HOME"])
jobs = {}
for name, (command, persist) in json.loads(sys.argv[1]).items():
    jobs[name] = process_registry.spawn_local(command, cwd=os.getcwd(), persist_on_release=persist).pid
print(json.dumps({"identity": identity, "jobs": jobs}), flush=True)
sys.stdin.readline()
if sys.argv[2] == "clean":
    os._exit(0 if wtf.release_worker_fence() else 3)
time.sleep(600)
"""


def _alive(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def _until(what, check, timeout=30):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if value := check():
            return value
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {what}")


@pytest.fixture
def conn(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(kbd, "_profile_exists_fn", lambda: None)
    kb.init_db()
    with kbc.connect_closing() as c:
        yield c


@pytest.fixture
def spawned():
    """Every pid a test started, killed at the end whatever the code under test did."""
    pids: list[int] = []
    yield pids
    for pid in pids:
        if _alive(pid):
            os.kill(pid, signal.SIGKILL)


class Attempt:
    """One claimed run with its live worker and the worker's jobs."""

    def __init__(self, conn, tid, tmp_path, spawned, jobs, *, age=0, end="hang"):
        self.conn, self.tid = conn, tid
        home = tmp_path / ".hermes"
        env = {k: v for k, v in os.environ.items() if not k.startswith("HERMES_")}
        env.update(HERMES_HOME=str(home), HOME=str(tmp_path), PYTHONPATH=str(ROOT),
                   HERMES_RUNTIME_DIR=str(tmp_path / "runtime"))
        self.run_id = kb.claim_task(conn, tid, claimer=kb.pid_claimer_id()).current_run_id
        self.worker = subprocess.Popen(
            [sys.executable, "-c", WORKER, json.dumps(jobs), end], cwd=tmp_path, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        spawned.append(self.worker.pid)
        line = self.worker.stdout.readline()
        assert line, "the worker never started"
        started = json.loads(line)
        self.jobs = started["jobs"]
        spawned.extend(self.jobs.values())
        kbd._set_worker_pid(conn, tid, self.worker.pid)
        with kb.write_txn(conn):
            kb._append_event(conn, tid, "worker_bound", {**started["identity"], "fence_version": 2},
                             run_id=self.run_id)
            conn.execute("UPDATE task_runs SET started_at = started_at - ? WHERE id = ?", (age, self.run_id))

    def finish(self):
        self.worker.stdin.write("\n")
        self.worker.stdin.flush()
        assert self.worker.wait(20) == 0

    def kill(self):
        self.worker.kill()
        self.worker.wait()

    def row(self):
        return self.conn.execute("SELECT * FROM task_runs WHERE id = ?", (self.run_id,)).fetchone()

    def states(self):
        jobs = json.loads(self.row()["metadata"] or "{}").get("background_jobs") or []
        return {job["pid"]: job["state"] for job in jobs}


@pytest.fixture
def attempt(conn, tmp_path, spawned):
    def start(jobs, *, tid=None, **kwargs):
        tid = tid or kb.create_task(conn, title="slow", assignee="w", max_runtime_seconds=CAP)
        return Attempt(conn, tid, tmp_path, spawned, jobs, **kwargs)
    return start


def _tick(conn, *watched):
    """One real dispatcher tick; which of ``watched`` were alive when a worker was spawned."""
    at_spawn = []

    def spawn(task, workspace, board=None):
        at_spawn.append([pid for pid in watched if _alive(pid)])

    kbd.dispatch_once(conn, spawn_fn=spawn)
    return at_spawn


def _pid_file(path):
    return _until(f"{path.name} written", lambda: path.exists() and path.read_text().strip() and int(path.read_text()))


def test_capped_run_leaves_only_the_persisted_job_before_its_retry(conn, attempt, tmp_path, spawned):
    child, grandchild, after = tmp_path / "child", tmp_path / "grandchild", tmp_path / "after"
    build = f"bash -c 'echo $$ > {child}; sleep 300 & echo $! > {grandchild}; wait'; touch {after}"
    run = attempt({"build": [build, False], "server": ["sleep 301", True]}, age=CAP + 40)
    unrelated = subprocess.Popen(["sleep", "300"], start_new_session=True)
    spawned.append(unrelated.pid)
    doomed = [run.jobs["build"], _pid_file(child), _pid_file(grandchild)]
    spawned.extend(doomed)

    assert _tick(conn, *doomed) == [[]], "a retry started beside the stopped run's job"

    assert not any(map(_alive, doomed))
    assert not after.exists(), "the job's shell went on to its next command while it was being stopped"
    assert _alive(run.jobs["server"]) and _alive(unrelated.pid)
    assert run.states() == {run.jobs["build"]: "stopped", run.jobs["server"]: "kept"}
    row = run.row()
    assert row["outcome"] == "timed_out" and row["summary"].startswith("UNFINISHED")
    line = row["summary"].split("\n")[1]
    assert f"pid {run.jobs['server']} (sleep 301)" in line and "persist_on_release" in line
    assert line in render_worker_context(conn, kb.get_task(conn, run.tid)), "the next run must read it"


def test_last_stop_has_no_retry_but_still_stops_the_job(conn, attempt):
    tid = kb.create_task(conn, title="slow", assignee="w", max_runtime_seconds=CAP, max_retries=1)
    run = attempt({"job": ["sleep 300", False]}, tid=tid, age=CAP + 40)
    assert _tick(conn, run.jobs["job"]) == []
    assert kb.get_task(conn, tid).status == "blocked"
    assert not _alive(run.jobs["job"])


@pytest.mark.parametrize("how", ["crash", "reclaim", "archive"])
def test_other_stops_share_the_cleanup(conn, attempt, how):
    run = attempt({"job": ["sleep 300", False], "server": ["sleep 301", True]})
    if how == "crash":
        run.kill()
    elif how == "reclaim":
        assert kb.reclaim_task(conn, run.tid, reason="operator")
    else:
        assert kb.archive_task(conn, run.tid)
    assert all(alive == [] for alive in _tick(conn, run.jobs["job"]))
    assert not _alive(run.jobs["job"]) and _alive(run.jobs["server"])
    assert run.states() == {run.jobs["job"]: "stopped", run.jobs["server"]: "kept"}


def test_a_worker_that_parks_its_card_keeps_its_job_and_the_next_run_is_told(conn, attempt):
    run = attempt({"job": ["sleep 300", False]}, end="clean")
    assert kb.block_task(conn, run.tid, reason="waiting for the build", expected_run_id=run.run_id)
    run.finish()
    assert _tick(conn) == [] and _alive(run.jobs["job"])
    assert kb.unblock_task(conn, run.tid)
    assert _tick(conn, run.jobs["job"]) == [[run.jobs["job"]]]
    assert run.states() == {run.jobs["job"]: "left_running"}
    assert f"left running by this run: pid {run.jobs['job']} (sleep 300)" in run.row()["summary"]


def test_a_job_that_cannot_be_stopped_is_named_and_holds_the_retry(conn, attempt, monkeypatch):
    run = attempt({"job": ["sleep 300", False]}, age=CAP + 40)
    real = wtf._signal_exact
    monkeypatch.setattr(wtf, "_signal_exact", lambda identity, sig: False)
    assert _tick(conn, run.jobs["job"]) == []
    assert run.states() == {run.jobs["job"]: "not_stopped"}
    summary = run.row()["summary"]
    assert "COULD NOT BE STOPPED" in summary and str(run.jobs["job"]) in summary and "sleep 300" in summary
    events = len(kb.list_events(conn, run.tid))
    assert _tick(conn) == [] and len(kb.list_events(conn, run.tid)) == events, "one record, not one per tick"

    monkeypatch.setattr(wtf, "_signal_exact", real)
    assert _tick(conn, run.jobs["job"]) == [[]]
    assert run.states() == {run.jobs["job"]: "stopped"}
    assert "COULD NOT" not in run.row()["summary"]


def test_a_recycled_pid_is_neither_signalled_nor_named(spawned):
    from hermes_cli.kanban_db_jobs import _settle_job
    other = subprocess.Popen(["sleep", "300"], start_new_session=True)
    spawned.append(other.pid)
    identity = wtf._identity(other.pid)
    stale = {**identity, "start_ticks": identity["start_ticks"] - 1}
    job = {**stale, "pgid": other.pid, "members": [stale]}
    assert _settle_job(job, stop=True) is None
    assert wtf.stop_preserved_job(job) == []
    assert _settle_job({"pid": other.pid, "kind": "background"}, stop=True) is None  # pre-upgrade receipt
    assert _alive(other.pid)


def test_a_child_is_stopped_after_its_job_has_exited(spawned):
    leader = subprocess.Popen(["bash", "-c", "sleep 300 & echo $!; read _"], start_new_session=True,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    child = int(leader.stdout.readline())
    spawned += [leader.pid, child]
    job = wtf._preserved_record({**wtf._identity(leader.pid), "pgid": leader.pid, "kind": "background"})
    leader.stdin.close()
    leader.wait()
    assert _alive(child) and wtf.job_alive(job)
    assert wtf.stop_preserved_job(job) == []
    assert not _alive(child)
