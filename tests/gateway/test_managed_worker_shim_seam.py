"""The managed-worker spawn entry must serve the shim (keep) module on EVERY
interpreter class the gateway runs on, not only on those whose site-packages
happen to carry ``fleet_core_shims.pth``.

Regression (t_705d0c4b, 2026-12-26): the launcher rotated the bundled toolchain
(python-3.14.7 -> 3.14.9) after the last ``fleet/shim/install.py`` run, so the
gateway interpreter had no ``.pth``; the bare ``sys.executable -m agent.managed_worker``
spawn then ran the STOCK ``validate_bootstrap`` against the keep owner's bootstrap
frame (scope carries the worker-terminal-fence identity), every worker died before
its first receipted verb, and owner kanban executions terminalized with zero
``worker_receipts`` rows.

The live-seam fixture is the host's own bundle + pinned checkout; every fact about
them is read by the PROBE subprocess (the home I/O guard only instruments this
process), so the parent never stats the real home.
"""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

CHECKOUT = os.environ.get("HERMES_CHECKOUT", os.path.join(os.path.expanduser("~"), ".hermes", "hermes-agent"))
BUNDLE = os.environ.get("HERMES_FLEET_SHIM_BUNDLE",
                        os.path.join(os.path.expanduser("~"), ".hermes", "plugins", "fleet-core-shims"))


def _entry():
    spec = importlib.util.spec_from_file_location(
        "worker_spawn_entry", str(Path(__file__).resolve().parents[2] / "gateway" / "worker_spawn_entry.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Runs in the probe subprocess: the preceding code (the prefix under test) must make
# the shim serve the keep module BEFORE ``agent.managed_worker`` is first imported.
# The probe then reports which module the entry serves and whether it validates a
# keep-shaped owner bootstrap frame (the exact frame the shim-served owner sends).
_PROBE = """
import sys, json, os
import agent.managed_worker as m, inspect
src = inspect.getsource(m.validate_bootstrap)
home = os.environ['FLEET_PROBE_HOME']
def _real_identity(pid):  # same facts the owner stamps: /proc field 22, boot id, clock ticks
    try:
        stat = open('/proc/%d/stat' % pid, 'rb').read().rsplit(b')', 1)[1].split()
        return {'start_ticks': int(stat[19]),
                'boot_id': open('/proc/sys/kernel/random/boot_id').read().strip(),
                'clock_ticks_per_second': os.sysconf('SC_CLK_TCK')}
    except (OSError, ValueError, IndexError):
        return {}
scope = {'profile_id': home, 'session_id': 's', 'execution_id': 'e',
         'generation': 1, 'pid': os.getpid(), 'birth': 0, 'secret': 'x' * 20, 'epoch': 1}
scope.update(_real_identity(os.getpid()))
frame = {'version': 1, 'home': home, 'policy': {}, 'api_key': None,
         'text': 'x', 'route': 'r', 'user_id': 'u', 'chat_id': 'c', 'turn_author': None,
         'safe_mode': False, 'ignore_user_config': True, 'scope': scope}
out = {'serves_keep_validate': 'invalid_managed_worker_bootstrap_identity' in src,
       'bundle': os.path.isdir(os.environ.get('FLEET_SHIM_BUNDLE', ''))}
try:
    m.validate_bootstrap(frame); out['accepts_keep_frame'] = True
except ValueError as exc:
    out['accepts_keep_frame'] = False; out['refusal'] = str(exc)
print(json.dumps(out))
"""


def _run_probe(prefix, no_site=False):
    # ``no_site`` (-S) hides site-packages from the probe — the interpreter state a
    # re-provisioned toolchain leaves mid-boot (``fleet_core_shims.pth`` wiped, t_7c908f1b).
    try:
        done = subprocess.run([sys.executable, *(["-S"] if no_site else []), "-c", prefix + _PROBE], cwd=CHECKOUT,
                              capture_output=True, text=True, timeout=60,
                              env={**os.environ, "FLEET_PROBE_HOME": CHECKOUT, "FLEET_SHIM_BUNDLE": BUNDLE})
    except (FileNotFoundError, NotADirectoryError):
        pytest.skip("no pinned checkout to resolve the worker entry against")
    assert done.returncode == 0, done.stderr[-800:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def _live_seam_or_skip(entry):
    """Fixture mode: without the installed bundle the entry is by design a plain
    stock-machine spawn, so the seam assertion has nothing to prove — skip on the
    child's own report (read in the child, never stat'd by the guarded parent)."""
    out = _run_probe("")
    if not out.get("bundle"):
        pytest.skip("fleet shim bundle not installed on this machine")


@pytest.mark.parametrize("production", [False, True], ids=["builder", "production-argv"])
@pytest.mark.allow_real_home_io  # the fixture IS the live seam (bundle + pinned checkout)
def test_worker_entry_serves_the_keep_module(production):
    """Both the builder prefix and the exact production spawn argv (minus its runpy
    tail) must resolve the KEEP worker module on this interpreter — whether or not
    its site-packages carry the .pth — and accept the keep owner's bootstrap frame."""
    entry = _entry()
    _live_seam_or_skip(entry)
    if production:
        argv = entry.managed_worker_spawn_argv()
        assert argv[:2] == [sys.executable, "-c"]
        assert "fleet_shims_bootstrap" in argv[2] and "runpy" in argv[2]
        prefix = argv[2].split("import runpy")[0]
    else:
        prefix = entry.shim_import_snippet()
    out = _run_probe(prefix)
    assert out["serves_keep_validate"] is True, "worker entry ran the stock module: " + json.dumps(out)
    assert out["accepts_keep_frame"] is True, json.dumps(out)


@pytest.mark.allow_real_home_io  # the fixture IS the live seam (bundle + pinned checkout)
def test_worker_entry_runs_main_module_semantics_like_dash_m():
    """runpy tail parity: the entry executes ``agent.managed_worker`` as ``__main__``;
    with a closed stdin it dies reading the bootstrap frame, exactly like a bare
    ``-m agent.managed_worker`` (exit 1, ``managed_worker_pipe_closed``)."""
    try:
        done = subprocess.run(_entry().managed_worker_spawn_argv(), cwd=CHECKOUT,
                              input=b"", capture_output=True, timeout=60)
    except (FileNotFoundError, NotADirectoryError):
        pytest.skip("no pinned checkout to resolve the worker entry against")
    err = done.stderr.decode() if isinstance(done.stderr, bytes) else done.stderr
    assert done.returncode == 1 and "managed_worker_pipe_closed" in err


@pytest.mark.allow_real_home_io  # the fixture IS the live seam (bundle + pinned checkout)
def test_spawn_line_skips_a_missing_bundle_and_still_runs_the_worker(tmp_path):
    """A pure stock machine (no bundle dir): the spawn line must not ImportError on the
    absent bootstrap — it degrades to exactly ``python -m agent.managed_worker``."""
    entry = _entry()
    argv = entry.managed_worker_spawn_argv(bundle=str(tmp_path / "no-such-bundle"))
    try:
        done = subprocess.run(argv, cwd=CHECKOUT, input=b"", capture_output=True, timeout=60)
    except (FileNotFoundError, NotADirectoryError):
        pytest.skip("no pinned checkout to resolve the worker entry against")
    err = done.stderr.decode() if isinstance(done.stderr, bytes) else done.stderr
    assert "fleet_shims_bootstrap" not in err
    assert done.returncode == 1 and "managed_worker_pipe_closed" in err


@pytest.mark.allow_real_home_io  # the fixture IS the live seam (bundle + pinned checkout)
def test_no_anchor_spawn_runs_stock_and_the_seam_spawn_runs_keep():
    """Death-parity pin for t_7c908f1b (2026-12-26 09:30, @webpresence): a toolchain
    re-provision re-created the managed interpreter's site-packages at 09:25:02, wiping the
    ``fleet_core_shims.pth`` the 08:43 apply had written, and the still-running gateway
    (booted 06:55, pre-seam spawn code) kept launching the bare ``-m agent.managed_worker``.
    Two workers died on ``invalid_managed_worker_bootstrap`` (checkout managed_worker.py:145)
    before their first receipted verb and the owner terminalized their kanban executions with
    zero ``worker_receipts`` rows; the anchor was re-written at 09:42:16. The red half probes
    a site-less interpreter (``-S``): no ``.pth`` processing, no fleet finder, ``agent``
    resolved from the checkout cwd — the exact 09:25-09:42 worker interpreter. There the bare
    spawn MUST refuse the keep frame with the recorded death string. The green half then runs
    both seam prefixes (builder snippet, production spawn-argv import prefix) on the full
    interpreter — the keeper frame's identity check legitimately imports third-party modules
    (gateway.status → utils → ruamel) that a fleet-serving production interpreter always
    carries, so acceptance is pinned there, not under ``-S``.
    """
    entry = _entry()
    _live_seam_or_skip(entry)
    red = _run_probe("", no_site=True)
    if red["serves_keep_validate"]:
        pytest.skip("fleet finder visible even with site disabled (PYTHONPATH leak)")
    assert red.get("refusal") == "invalid_managed_worker_bootstrap", \
        "bare spawn on a site-less interpreter must die with the recorded 09:30/09:31 string: " + json.dumps(red)
    for name, prefix in (("builder", entry.shim_import_snippet()),
                         ("production", entry.managed_worker_spawn_argv()[2].split("import runpy")[0])):
        green = _run_probe(prefix)
        assert green["serves_keep_validate"] is True, name + ": " + json.dumps(green)
        assert green["accepts_keep_frame"] is True, name + ": " + json.dumps(green)
