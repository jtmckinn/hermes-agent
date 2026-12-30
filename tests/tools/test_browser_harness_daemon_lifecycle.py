"""Browser-harness daemon lifecycle on every platform: owner death, task end, orphan reap.

The harness starts its daemon detached so a named session persists across ``browser_exec`` calls. That
made it outlive the Hermes that drove it: on Windows nothing owned it at all (the POSIX owner-death
supervisor has no Windows half), nothing ever stopped a daemon whose driving task had ended while the
Hermes process lived on (a long-lived gateway kept one per subagent session), and no reaper knew the
daemon class. A field leak on a Windows gateway reached 20 daemons and ~100 Chrome processes.

The stand-in daemon below speaks the harness's own IPC (``browser_harness._ipc``: an AF_UNIX socket
on POSIX, loopback TCP plus a port-file token on Windows) and publishes its pid as the harness does,
so the reaper's graceful shutdown path runs for real.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from hermes_cli import process_identity
from hermes_constants import hermes_home_key
from tests.waiting import wait_until
from tools import browser_use_cli
from tools.browser_harness_dirs import harness_profile_dir_names

_REPO_ROOT = Path(__file__).resolve().parents[2]

# A stand-in harness daemon: ``python -m browser_harness.daemon`` on argv (the identity check reads it),
# its pid and endpoint published under BH_RUNTIME_DIR, and the harness's ``meta: shutdown`` honoured.
# STANDIN_IGNORE_SHUTDOWN makes it a wedged daemon; STANDIN_CHILD_AFTER makes it start a child (a
# browser stand-in) that many seconds after start, publishing the child's pid in child.pid.
_STANDIN_DAEMON = textwrap.dedent("""\
    import json, os, secrets, socket, subprocess, sys, threading, time
    runtime = os.environ["BH_RUNTIME_DIR"]
    name = os.environ.get("BU_NAME", "default")
    stem = os.path.join(runtime, "bu-" + name)
    def publish(path, body):
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(body)
        os.replace(tmp, path)
    token = secrets.token_hex(8)
    if os.name == "nt":
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.bind(("127.0.0.1", 0))
        publish(stem + ".port", json.dumps({"port": server.getsockname()[1], "token": token}))
    else:
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(stem + ".sock")
        token = None
    server.listen(4)
    publish(stem + ".pid", json.dumps({"pid": os.getpid(), "started": time.time()}))
    child_after = os.environ.get("STANDIN_CHILD_AFTER")
    if child_after:
        def start_child():
            time.sleep(float(child_after))
            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"],
                                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
            publish(os.path.join(runtime, "child.pid"), str(child.pid))
        threading.Thread(target=start_child, daemon=True).start()
    while True:
        conn, _ = server.accept()
        with conn:
            req = json.loads(conn.makefile().readline() or "{}")
            if token is not None and req.get("token") != token:
                conn.sendall(b'{"error": "bad token"}\\n')
                continue
            if req.get("meta") == "shutdown" and not os.environ.get("STANDIN_IGNORE_SHUTDOWN"):
                conn.sendall(b'{"ok": true}\\n')
                for suffix in (".pid", ".port", ".sock"):
                    try:
                        os.unlink(stem + suffix)
                    except OSError:
                        pass
                os._exit(0)
            conn.sendall(b'{"pong": true}\\n')
""")


@pytest.fixture
def standin(tmp_path, monkeypatch):
    """Start stand-in daemons in a runtime dir in this profile's reaper scope; every one is killed after."""
    pkg = tmp_path / "pkgroot" / "browser_harness"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "daemon.py").write_text(_STANDIN_DAEMON, encoding="utf-8")
    leaf = next(n for n in harness_profile_dir_names(dict(os.environ), hermes_home_key()) if n.startswith("p-"))
    # AF_UNIX paths are short: keep the runtime dir near the filesystem root of the test's temp space.
    import tempfile
    runtime = Path(tempfile.mkdtemp(prefix="bh")) / leaf
    runtime.mkdir()
    started: list[subprocess.Popen] = []

    def start(tag: dict | None, *, name: str = "work", runtime_dir: Path = runtime, **extra_env) -> subprocess.Popen:
        import psutil
        env = {k: v for k, v in os.environ.items() if k != process_identity.SPAWN_ENV_VAR}
        env.update(tag or {})
        env.update(BH_RUNTIME_DIR=str(runtime_dir), BH_RUNTIME_DIR_SHARED="1", BU_NAME=name, **extra_env)
        kwargs = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
                  else {"start_new_session": True})
        proc = subprocess.Popen([sys.executable, "-m", "browser_harness.daemon"], cwd=str(tmp_path / "pkgroot"),
                                stdin=subprocess.DEVNULL, env=env, **kwargs)
        started.append(proc)
        wait_until(lambda: (runtime_dir / f"bu-{name}.pid").exists()
                   and "browser_harness.daemon" in psutil.Process(proc.pid).cmdline(),
                   timeout=30, what="the stand-in daemon to publish its pid")
        return proc

    yield start, runtime
    for proc in started:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)
    import shutil
    shutil.rmtree(runtime.parent, ignore_errors=True)


@pytest.fixture
def dead_spawner_tag():
    """A spawn tag naming a Hermes that has since exited (pid and birth recorded while it lived)."""
    gone = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE)
    tag = process_identity.spawn_env("browser-harness-daemon", spawner_pid=gone.pid)
    gone.stdin.close()
    gone.wait(timeout=10)
    return tag


def _alive(proc: subprocess.Popen) -> bool:
    return proc.poll() is None


# ── Orphan reaper ─────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.live_system_guard_bypass
def test_a_daemon_whose_hermes_is_gone_is_shut_down_through_its_own_ipc(standin, dead_spawner_tag):
    start, runtime = standin
    orphan = start(dead_spawner_tag)

    assert browser_use_cli.reap_orphaned_harness_daemons() == 1

    assert orphan.wait(timeout=15) == 0, "the orphan was killed instead of shutting itself down"
    assert not (runtime / "bu-work.pid").exists()


@pytest.mark.live_system_guard_bypass
def test_a_wedged_orphan_is_killed_and_its_records_removed(standin, dead_spawner_tag, monkeypatch):
    monkeypatch.setattr(browser_use_cli, "_ORPHAN_SHUTDOWN_GRACE_S", 0.5)
    start, runtime = standin
    orphan = start(dead_spawner_tag, STANDIN_IGNORE_SHUTDOWN="1")

    assert browser_use_cli.reap_orphaned_harness_daemons() == 1

    orphan.wait(timeout=15)
    assert not (runtime / "bu-work.pid").exists(), "a hard-killed daemon's pid file was left behind"


@pytest.mark.live_system_guard_bypass
def test_daemons_without_proof_of_a_dead_hermes_are_never_touched(standin, dead_spawner_tag):
    start, runtime = standin
    ours = start(process_identity.spawn_env("browser-harness-daemon"), name="ours")  # this Hermes: alive
    untagged = start(None, name="untagged")  # no spawn tag: whose it is cannot be proven
    dead_tag = dead_spawner_tag[process_identity.SPAWN_ENV_VAR]
    wrong_purpose = start({process_identity.SPAWN_ENV_VAR: dead_tag.replace(":browser-harness-daemon:", ":mcp-helper:")},
                          name="purpose")
    elsewhere = runtime.parent / "p-000000000000"  # a profile this install does not serve
    elsewhere.mkdir()
    out_of_scope = start(dead_spawner_tag, name="foreign", runtime_dir=elsewhere)

    assert browser_use_cli.reap_orphaned_harness_daemons() == 0

    assert all(_alive(p) for p in (ours, untagged, out_of_scope, wrong_purpose))


@pytest.mark.live_system_guard_bypass
def test_an_orphan_this_process_is_driving_right_now_is_left_to_its_call(standin, dead_spawner_tag):
    start, runtime = standin
    orphan = start(dead_spawner_tag)
    env = {"BH_RUNTIME_DIR": str(runtime), "BH_RUNTIME_DIR_SHARED": "1", "BU_NAME": "work"}

    daemon = browser_use_cli.daemon_identity(env)

    browser_use_cli.register_driven_daemon(daemon, "default", "task-1")
    try:
        assert browser_use_cli.reap_orphaned_harness_daemons() == 0
        assert _alive(orphan)
    finally:
        browser_use_cli.release_driven_daemon(daemon)
        browser_use_cli.forget_driven_daemons([daemon])


@pytest.mark.live_system_guard_bypass
def test_a_second_clean_exiting_hermes_sweeps_earlier_orphans(standin, dead_spawner_tag):
    """The acceptance path end to end: any Hermes that exits cleanly reaps what crashed ones left
    (``emergency_cleanup_all_sessions`` at exit) and reports the count."""
    start, _runtime = standin
    orphans = [start(dead_spawner_tag, name=f"left{i}") for i in range(2)]
    # Importing the browser session registers its atexit cleanup; the shim only reports the reap's count.
    exiting = subprocess.run(
        [sys.executable, "-c", textwrap.dedent("""\
            import browser.session, browser.session_lifecycle as lifecycle
            reap = lifecycle.reap_orphaned_browser_sessions
            def reporting():
                count = reap()
                print("reaped", count, flush=True)
                return count
            lifecycle.reap_orphaned_browser_sessions = reporting
        """)],
        cwd=str(_REPO_ROOT), env=dict(os.environ, PYTHONPATH=str(_REPO_ROOT)), capture_output=True, text=True,
        timeout=120, check=False)
    assert exiting.returncode == 0, exiting.stderr
    assert exiting.stdout.split() == ["reaped", "2"], (exiting.stdout, exiting.stderr)
    for orphan in orphans:
        assert orphan.wait(timeout=15) == 0, "an orphan was killed instead of shutting itself down"


# ── In-life reap routes ───────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def janitor(monkeypatch):
    """This process's browser janitor, not yet started; stopped after the test."""
    from browser import session, session_lifecycle
    session_lifecycle.stop_cleanup_thread()
    monkeypatch.setattr(session, "_cleanup_thread", None)
    monkeypatch.setattr(session, "_cleanup_running", False)
    yield session
    session_lifecycle.stop_cleanup_thread()


def _gateway_boot(monkeypatch):
    """The gateway's housekeeping thread body, for its first tick only; no browser call is made."""
    import threading
    from gateway import run
    stop = threading.Event()
    monkeypatch.setattr("gateway.run_delivery_queue_watch.wait_for_next_tick", lambda *_a: stop.set())
    run._start_gateway_housekeeping(stop)


def _operator_endpoint(monkeypatch):
    """BU_CDP_* already in the call's env: how an operator-override (and once, real-profile) call arrives."""
    env = {"BU_CDP_WS": "ws://127.0.0.1:9/devtools/browser/x"}
    assert browser_use_cli._resolve_backend_cdp(env, "task-1") is None


def _configured_cdp_url(monkeypatch):
    monkeypatch.setattr("browser.session_cdp.get_cdp_override", lambda: "ws://127.0.0.1:9/devtools/browser/x")
    env: dict = {}
    assert browser_use_cli._resolve_backend_cdp(env, "task-1") is None
    assert env["BU_CDP_WS"].endswith("/x")


@pytest.mark.live_system_guard_bypass
@pytest.mark.parametrize("trigger", [_gateway_boot, _operator_endpoint, _configured_cdp_url])
def test_a_living_hermes_reaps_orphans_whatever_its_browser_route(standin, dead_spawner_tag, janitor,
                                                                   monkeypatch, trigger):
    """An orphan must not wait for some Hermes to exit cleanly: a gateway sweeps at boot, and the routes
    that skip the session layer start the same janitor. A daemon whose Hermes is alive stays."""
    start, _runtime = standin
    orphan = start(dead_spawner_tag, name="orphan")
    live = start(process_identity.spawn_env("browser-harness-daemon"), name="live")

    trigger(monkeypatch)

    assert orphan.wait(timeout=30) == 0, "the orphan was killed instead of shutting itself down"
    assert _alive(live)
    first = janitor._cleanup_thread
    trigger(monkeypatch)
    assert janitor._cleanup_thread is first, "a second trigger started a second janitor"


def test_a_janitor_that_cannot_start_never_fails_the_browser_call(monkeypatch):
    def refuse():
        raise RuntimeError("can't start new thread")
    monkeypatch.setattr("browser.session_lifecycle.start_cleanup_thread", refuse)
    _operator_endpoint(monkeypatch)


# ── Task-scoped lifetime ───────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def reloads(monkeypatch):
    stopped: list = []
    monkeypatch.setattr(browser_use_cli, "_reload_daemons", lambda daemons: stopped.extend(daemons))
    for registry in ("_daemon_tasks", "_daemon_calls_in_flight", "_daemon_last_use", "_daemon_owners",
                     "_driven_daemons"):
        monkeypatch.setattr(browser_use_cli, registry, {})
    return stopped


def _drive(daemon, task):
    browser_use_cli.register_driven_daemon(daemon, "default", task)
    browser_use_cli.release_driven_daemon(daemon)


def test_closing_a_task_stops_the_daemons_only_it_drove(reloads):
    mine, shared = ("", "", "", "", "mine"), ("", "", "", "", "default")
    _drive(mine, "subagent-1")
    _drive(shared, "subagent-1")
    _drive(shared, "parent")

    assert browser_use_cli.stop_task_harness_daemons({"subagent-1"}) == 1

    assert reloads == [mine]
    assert mine not in browser_use_cli._driven_daemons  # stopped here: clean exit has nothing left of it
    assert browser_use_cli.stop_task_harness_daemons({"parent"}) == 1 and reloads == [mine, shared]


def test_a_daemon_with_a_call_running_survives_its_tasks_close(reloads):
    daemon = ("", "", "", "", "work")
    browser_use_cli.register_driven_daemon(daemon, "default", "subagent-1")
    assert browser_use_cli.stop_task_harness_daemons({"subagent-1"}) == 0
    browser_use_cli.release_driven_daemon(daemon)
    assert daemon in browser_use_cli._driven_daemons  # still tracked: idle expiry or exit stops it
    assert reloads == []


def test_a_call_on_a_daemon_being_stopped_waits_for_the_stop(monkeypatch, reloads):
    import threading
    daemon = ("", "", "", "", "work")
    _drive(daemon, "subagent-1")
    stopping, release = threading.Event(), threading.Event()

    def slow_reload(daemons):
        stopping.set()
        release.wait(10)
        reloads.extend(daemons)
    monkeypatch.setattr(browser_use_cli, "_reload_daemons", slow_reload)
    stopper = threading.Thread(target=browser_use_cli.stop_task_harness_daemons, args=({"subagent-1"},))
    stopper.start()
    assert stopping.wait(10)
    entered = threading.Event()
    caller = threading.Thread(target=lambda: (_drive(daemon, "subagent-2"), entered.set()))
    caller.start()
    assert not entered.wait(0.3), "a call entered a daemon a task-end stop was tearing down"
    release.set()
    stopper.join(10)
    caller.join(10)
    assert entered.is_set() and reloads == [daemon]


def test_an_agent_close_stops_its_tasks_daemons(monkeypatch):
    import types
    from agent.client_lifecycle import ClientLifecycleMixin
    closed: list = []
    monkeypatch.setattr(browser_use_cli, "stop_task_harness_daemons", lambda tasks: closed.append(set(tasks)))
    quietly = lambda fn, *a, **kw: fn(*a, **kw) if fn.__name__ == "stop_harness_daemons" else None
    monkeypatch.setitem(sys.modules, "run_agent", types.SimpleNamespace(
        _quietly=quietly, cleanup_browser=lambda *_a: None, cleanup_vm=lambda *_a: None))
    agent = type("Agent", (), {"_process_owner_task_ids": {"turn-1", "turn-2"}})()

    ClientLifecycleMixin._close_task_resources(agent, "session-1")

    assert closed == [{"session-1", "turn-1", "turn-2"}]


# ── Spawn tags ────────────────────────────────────────────────────────────────────────────────────────

def test_a_managed_workers_daemon_is_tagged_with_the_owner_that_outlives_its_turns(monkeypatch):
    from agent import runtime_session_store
    monkeypatch.setattr(runtime_session_store, "_worker_process", True)
    tag = process_identity.parse_spawn_tag(browser_use_cli._daemon_spawn_env()[process_identity.SPAWN_ENV_VAR])
    assert tag.spawner_pid == os.getppid() and tag.purpose == "browser-harness-daemon"
    monkeypatch.setattr(runtime_session_store, "_worker_process", False)
    tag = process_identity.parse_spawn_tag(browser_use_cli._daemon_spawn_env()[process_identity.SPAWN_ENV_VAR])
    assert tag.spawner_pid == os.getpid()


def test_spawner_death_is_proven_or_left_unknown(dead_spawner_tag):
    assert process_identity.spawn_tag_spawner_dead(dead_spawner_tag[process_identity.SPAWN_ENV_VAR]) is True
    assert process_identity.spawn_tag_spawner_dead(process_identity.build_spawn_tag("x")) is False
    assert process_identity.spawn_tag_spawner_dead("garbage") is None


# ── Windows owner death ───────────────────────────────────────────────────────────────────────────────

_OWNER = textwrap.dedent("""\
    import os, subprocess, sys, time
    sys.path.insert(0, {repo!r})
    from tools import browser_use_cli
    env = browser_use_cli._base_subprocess_env()
    env.update(BH_RUNTIME_DIR={runtime!r}, BH_RUNTIME_DIR_SHARED="1", BU_NAME="work", STANDIN_CHILD_AFTER="3")
    # The harness CLI starts the daemon detached (CREATE_NEW_PROCESS_GROUP) and exits: a launcher stands in.
    launcher = ("import subprocess, sys; subprocess.Popen([sys.executable, '-m', 'browser_harness.daemon'], "
                "cwd=sys.argv[1], stdin=subprocess.DEVNULL, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)")
    subprocess.run([sys.executable, "-c", launcher, {pkgroot!r}], env=env, check=True)
    deadline = time.monotonic() + 60
    while browser_use_cli._own_harness_daemon({{"BH_RUNTIME_DIR": {runtime!r}, "BH_RUNTIME_DIR_SHARED": "1",
                                               "BU_NAME": "work"}}) is not True:
        if time.monotonic() > deadline:
            raise SystemExit("the harness daemon never became ownable")
        time.sleep(0.05)
    print("owned", flush=True)
    time.sleep(300)
""")


@pytest.mark.platforms("windows")
@pytest.mark.live_system_guard_bypass
def test_a_force_killed_owner_takes_its_harness_daemon_and_its_tree_with_it(standin, tmp_path):
    """The Windows half of owner death: the driver owns its detached daemon through its kill-on-close
    job, then dies by TerminateProcess (taskkill /F: no Python cleanup runs). The daemon and the
    child it started after being owned (its browser) must die with it."""
    import psutil
    _start, runtime = standin
    owner = subprocess.Popen(
        [sys.executable, "-c", _OWNER.format(repo=str(_REPO_ROOT), runtime=str(runtime),
                                             pkgroot=str(tmp_path / "pkgroot"))],
        cwd=str(_REPO_ROOT), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True)
    daemon_pid = child_pid = None
    try:
        assert owner.stdout.readline().strip() == "owned"
        daemon_pid = json.loads((runtime / "bu-work.pid").read_text(encoding="utf-8"))["pid"]
        child_pid = int(wait_until(lambda: (runtime / "child.pid").exists()
                                   and (runtime / "child.pid").read_text(encoding="utf-8"), timeout=30,
                                   what="the daemon's child"))
        subprocess.run(["taskkill", "/F", "/PID", str(owner.pid)], check=True, capture_output=True)
        owner.wait(timeout=10)
        wait_until(lambda: not psutil.pid_exists(daemon_pid) and not psutil.pid_exists(child_pid), timeout=15,
                   what="the daemon and its child to die with the force-killed Hermes that owned them")
    finally:
        for pid in (daemon_pid, child_pid):
            if pid:
                try:
                    psutil.Process(pid).kill()
                except psutil.Error:
                    pass
        if owner.poll() is None:
            owner.kill()
        owner.wait(timeout=10)
