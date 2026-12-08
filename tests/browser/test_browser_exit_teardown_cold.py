"""A cold process's clean exit reaps orphaned browsers, and imports nothing while it does (t_70220aa4).

"Cold": the process imported ``browser.session`` (which registers the atexit teardown) and nothing that
loads the process registry. By the time atexit hooks run, the interpreter refuses a module whose import
registers a threading atexit callback ("can't register atexit after shutdown": ``concurrent.futures.thread``,
loaded by ``terminal_backends.process_registry``'s singleton). Stopping an orphan used to import exactly that,
so the sweep failed and left the orphan up. ``browser.session`` now loads the whole teardown when it registers
the hook (``browser.session_lifecycle.EXIT_TEARDOWN_MODULES``), and the stop primitive needs no registry.

Each test starts a stand-in orphan (a dead owner's launch record names a live process this test owns), then a
child that imports only ``browser.session`` and exits. The child must reap it, and a recorder fails on any
module imported for the first time once the interpreter is shutting down. CPython's codec search
(``encodings.*``, loaded on a first ``decode``) is the one exemption: codec modules register nothing.
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from browser import launcher
from browser.launcher_holders import ns_identity
from tests.waiting import wait_until

REPO = Path(__file__).resolve().parents[2]

_CHILD = r'''
import atexit, json, logging, sys
repo, report_path = sys.argv[1], sys.argv[2]
sys.path.insert(0, repo)
logging.basicConfig(level=logging.DEBUG, stream=sys.stderr, format="%(levelname)s:%(name)s:%(message)s")
late = []


class FirstImportAtExit:
    """Records every module imported for the first time once armed; never loads anything itself."""
    armed = False

    def find_spec(self, name, path=None, target=None):
        if self.armed and name not in sys.modules and not name.startswith("encodings."):
            late.append(name)
        return None


recorder = FirstImportAtExit()
sys.meta_path.insert(0, recorder)


def report():  # registered before browser.session's hook, so atexit runs it after that hook
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump({"late_imports": late, "registry_loaded": "terminal_backends.process_registry" in sys.modules}, f)


atexit.register(report)
import browser.session  # noqa: E402  -- the only Hermes import: everything else must come from it
cold = "terminal_backends.process_registry" not in sys.modules
atexit.register(lambda: setattr(recorder, "armed", True))  # registered last, so it runs first at exit
sys.exit(0 if cold else 3)
'''


# What the exit teardown logs (DEBUG) when a step, a reaper class or one orphan's stop fails.
_TEARDOWN_FAILURE = re.compile(r"orphan reap \([^)]*\) failed|(Orphan reap|Browser cleanup) on exit failed|"
                               r"orphan lightpanda kill failed|harness daemon orphan scan failed|"
                               r"orphan reap of harness daemon \S+ failed|terminating Chromium pid \S+ failed")


def _start_time(pid: int) -> int:
    start = wait_until(lambda: launcher._start_time(pid), what=f"pid {pid}'s start time")
    assert start is not None
    return start


def _dead_owner() -> tuple[int, int]:
    """A pid and start time of a process that existed and is gone (a crashed Hermes owner)."""
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        start = _start_time(proc.pid)
    finally:
        proc.kill()
        proc.wait()
    return proc.pid, start


def _orphaned_chromium(home: Path, owner: tuple[int, int], procs: list) -> dict:
    """A stand-in for a throwaway-profile Chromium whose owner died: its argv names the recorded
    ``--user-data-dir`` and its start time matches the launch record, the proof the reaper requires."""
    udd = home / "cache" / "browser" / "chromium" / f"{'0' * 16}-{owner[0]}-{owner[1]}"
    udd.mkdir(parents=True)
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)", f"--user-data-dir={udd}"])
    procs.append(proc)
    records = home / "cache" / "browser" / "chromium-records"
    records.mkdir(mode=0o700, parents=True)
    os.chmod(records, 0o700)
    record = records / f"orphan-{proc.pid}.json"
    record.write_text(json.dumps({
        "owner_pid": owner[0], "owner_start_time": owner[1], "pid": proc.pid, "start_time": _start_time(proc.pid),
        "user_data_dir": str(udd), "home_key": str(home), "ephemeral": True, "ns": ns_identity(), "devtools": None,
    }), encoding="utf-8")
    return {"proc": proc, "record": record, "log": f"browser: reaped orphaned Chromium pid {proc.pid} "}


def _orphaned_lightpanda(home: Path, tmp_path: Path, owner: tuple[int, int], procs: list) -> dict:
    """A stand-in ``lightpanda serve`` (an interpreter run through a ``lightpanda`` symlink, so its process
    name and argv carry the identity ``_is_lightpanda_process`` checks) whose owner died."""
    exe = tmp_path / "bin" / "lightpanda"
    exe.parent.mkdir()
    exe.symlink_to(sys.executable)
    port = 47123
    proc = subprocess.Popen([str(exe), "-c", "import time; time.sleep(120)", "serve", str(port)])
    procs.append(proc)
    state = home / "cache" / "browser-use" / "lightpanda"
    state.mkdir(parents=True)
    record = state / "orphan-session.json"
    record.write_text(json.dumps({"pid": proc.pid, "port": port, "owner_pid": owner[0],
                                  "start_time": _start_time(proc.pid), "started_at": 0}), encoding="utf-8")
    return {"proc": proc, "record": record, "log": f"Reaped orphaned lightpanda serve pid {proc.pid} "}


def _exit_cold(home: Path, tmp_path: Path) -> tuple[subprocess.CompletedProcess, dict]:
    report = tmp_path / "exit-report.json"
    env: dict[str, str] = {**os.environ, "HERMES_HOME": str(home)}
    env.pop("PYTHONPATH", None)
    result = subprocess.run([sys.executable, "-c", _CHILD, str(REPO), str(report)], env=env, cwd=str(home), check=False,
                            capture_output=True, encoding="utf-8", errors="replace", timeout=180)
    assert result.returncode == 0, (
        f"exit {result.returncode} (3: browser.session loaded the process registry, so this process is not "
        f"cold)\n{result.stderr[-4000:]}")
    assert report.exists(), f"the child never reached its last atexit hook\n{result.stderr[-4000:]}"
    return result, json.loads(report.read_text(encoding="utf-8"))


def _cold_exit_reaps(tmp_path: Path, make_orphans) -> None:
    home = tmp_path / "home"
    home.mkdir()
    procs: list = []
    try:
        orphans = make_orphans(home, _dead_owner(), procs)
        result, report = _exit_cold(home, tmp_path)

        assert not _TEARDOWN_FAILURE.search(result.stderr), result.stderr[-4000:]
        reaped = [int(n) for n in re.findall(r"Reaped (\d+) orphaned browser process\(es\)", result.stderr)]
        assert reaped == [len(orphans)], result.stderr[-4000:]
        for orphan in orphans:
            assert orphan["log"] in result.stderr, result.stderr[-4000:]
            wait_until(lambda o=orphan: o["proc"].poll() is not None, timeout=15, what="the orphan to be gone")
            assert not orphan["record"].exists()
        assert report == {"late_imports": [], "registry_loaded": False}
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
            proc.wait()


def test_cold_clean_exit_reaps_an_orphaned_launcher_chromium(tmp_path):
    """The card's acceptance: count > 0 for a launcher Chromium, Windows and POSIX alike."""
    _cold_exit_reaps(tmp_path, lambda home, owner, procs: [_orphaned_chromium(home, owner, procs)])


@pytest.mark.platforms("posix")
def test_cold_clean_exit_reaps_orphaned_chromium_and_lightpanda_together(tmp_path):
    """Every reaper class that stops a process at exit goes through the same primitive (POSIX: the
    ``lightpanda`` stand-in is a symlinked interpreter)."""
    _cold_exit_reaps(tmp_path, lambda home, owner, procs: [
        _orphaned_lightpanda(home, tmp_path, owner, procs), _orphaned_chromium(home, owner, procs)])
