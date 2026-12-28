#!/usr/bin/env python3
"""Red/green test for the fleet-core-shims installer's interpreter discovery (t_87db23e5).

Run it either way:

    python3 fleet/shim/test_install.py              # standalone: prints the stage table
    python3 -m pytest -q fleet/shim/test_install.py

WHAT IT PROVES. The defect was never the .pth format — it was an installer that
chose interpreters by globbing SHAPES and reported success when the live one was
not among them. So the test builds a throwaway fleet home whose ONLY production
interpreter appears AFTER the install (tool provisioning upgrading
tools/python-3.14.7 -> python-3.14.9 under a regenerated launcher, exactly what
happened at 03:23 on 2026-12-26) and asserts:

  RED    the shipped installer (pinned pre-fix commit, see RED_REF) writes a .pth,
         exits 0, and its --status reports a healthy seam while the interpreter the
         launcher execs — the gateway, and every
         ``sys.executable -m agent.managed_worker`` kanban worker — has none. A
         keep-shaped bootstrap frame dies in the stock bytes with
         invalid_widget_bootstrap: the production symptom, reproduced.
  GREEN  the fixed installer refuses that same state (--check exit 3, naming the
         interpreter), then anchors and VERIFIES it by running that interpreter;
         the identical probe then serves KEEP bytes under the STOCK filename and
         the keep frame validates. --undo returns it to red.

Nothing here touches ~/.hermes: every child runs with HOME pointed at the fixture
(both installers derive the fleet home from it) and the live-box checks are
read-only discovery probes.
"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
KIT = HERE.parent.parent
INSTALL = HERE / "install.py"
BOOTSTRAP = HERE / "bootstrap.py"
PLUGIN_ID = "fleet-core-shims"
# The installer as shipped when the fleet stalled (t_87db23e5): the shape-globbing
# version. Override with FLEET_SHIM_RED_REF=<ref> to re-run the red stage elsewhere.
RED_REF = os.environ.get("FLEET_SHIM_RED_REF", "a304ac97b11")

STOCK_WIDGET = '''"""stock agent.widget: rejects the fleet bootstrap frame (the production symptom)."""
MARKER = "stock"
BOOTSTRAP_FIELDS = {"version", "home"}


def validate(frame):
    if set(frame) != BOOTSTRAP_FIELDS:
        raise ValueError("invalid_widget_bootstrap")
    return frame
'''

KEEP_WIDGET = '''"""keep agent.widget: the fleet frame carries process identity (ledger rows)."""
MARKER = "keep"
BOOTSTRAP_FIELDS = {"version", "home", "identity"}


def validate(frame):
    if set(frame) != BOOTSTRAP_FIELDS:
        raise ValueError("invalid_widget_bootstrap")
    return frame
'''

KEEP_FRAME = {"version": 1, "home": "/fixture", "identity": "boot-id"}

# A generated boot launcher: one `exec` line whose -c payload is a multi-line
# quoted blob, plus a trailing decoy exec that discovery must never follow.
LAUNCHER = """#!/bin/sh
exec {exe} -I -c 'import os, sys
sys.path.insert(0, {checkout!r})
from hermes_cli.main import main
sys.exit(main())
' "$@"
exec /decoy/python3 --never-reached
"""

# Launcher-equivalent probe: the same interpreter with the same -I and the same
# checkout sys.path insert. Exit 0 = keep behavior in force; the ValueError = the
# stock bytes answered (the production symptom).
PROBE = r'''
import json, os, sys
sys.path.insert(0, os.environ["FLEET_TEST_CHECKOUT"])
import agent.widget as w
out = {"marker": w.MARKER, "file": w.__file__}
w.validate(json.loads(os.environ["FLEET_TEST_FRAME"]))
print(json.dumps(out))
'''

# Same import with NO sys.path help: only works because the seam appends the
# checkout root itself when it loads (which is how the bridges import hermes_cli).
PROBE_NO_PATH = r'''
import json, os, sys
import agent.widget as w
w.validate(json.loads(os.environ["FLEET_TEST_FRAME"]))
print(json.dumps({"marker": w.MARKER, "file": w.__file__,
                  "checkout_from_seam": str(w.__file__ == os.environ["FLEET_TEST_CHECKOUT"] + "/agent/widget.py")}))
'''


def run(cmd, env=None, timeout=180):
    return subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)


def child_env(root, extra_path=()):
    """A hermetic env: fleet home derived from the fixture HOME, a PATH that cannot
    reach the real ~/.local/bin/hermes (which would resolve the REAL launcher and
    drag the real gateway interpreter into a fixture run), and no inherited
    PYTHONPATH (the parent may itself be running with the real seam installed)."""
    env = dict(os.environ)
    for var in ("PYTHONPATH", "PYTHONHOME", "HERMES_HOME", "FLEET_SHIMS_HERMES_HOME", "FLEET_SHIMS_CHECKOUT"):
        env.pop(var, None)
    env["HOME"] = str(root)
    env["PATH"] = os.pathsep.join([str(p) for p in extra_path] + ["/usr/bin", "/bin"])
    return env


def make_venv(dest, base_python=None):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    r = run([str(base_python or sys.executable), "-m", "venv", "--without-pip", str(dest)])
    assert r.returncode == 0, "venv creation failed: %s" % (r.stderr or r.stdout)
    return dest / "bin" / "python3"


def build_fixture(root):
    """Throwaway fleet home (root/.hermes) + boot checkout + the pre-upgrade
    managed interpreter + the two redirect entry points."""
    home = root / ".hermes"
    ck = home / "hermes-agent"
    (ck / "agent").mkdir(parents=True)
    (ck / "agent" / "__init__.py").write_text("")
    (ck / "agent" / "widget.py").write_text(STOCK_WIDGET)
    (ck / "hermes_cli").mkdir()
    (ck / "hermes_cli" / "__init__.py").write_text("")
    (ck / "hermes_cli" / "main.py").write_text("def main():\n    return 0\n")

    bundle = home / "plugins" / PLUGIN_ID
    # a fleet-critical shared config with a comment and a pre-existing plugin: the
    # installer must add its entry by TEXT surgery, not by a YAML roundtrip.
    (home / "config.yaml").write_text(
        "# fleet-critical comment: profiles, providers, and the keys below\n"
        "plugins:\n"
        "  enabled:\n"
        "    - existing-plugin\n"
        "profiles:\n"
        "  default: pve\n")
    (bundle / "bundle" / "shimroot" / "agent").mkdir(parents=True)
    (bundle / "bundle" / "shimroot" / "agent" / "widget.py").write_text(KEEP_WIDGET)
    shutil.copyfile(BOOTSTRAP, bundle / "fleet_shims_bootstrap.py")
    mods = {"agent.widget": {"shim": "agent/widget.py", "package": False, "fork_only": False}}
    (bundle / "bundle" / "manifest.json").write_text(json.dumps(
        {"base_commit": "0" * 40, "keep_commit": "0" * 40, "checkout_root": str(ck), "modules": mods}, indent=1))

    for launcher_dir in (ck / ".hermes" / "bin", root / "bin", home / ".local" / "bin"):
        launcher_dir.mkdir(parents=True, exist_ok=True)
    for d, name in ((root / "bin", "hermes"), (home / ".local" / "bin", "hermes")):
        p = d / name
        p.write_text('#!/bin/sh\nexec "%s" "$@"\n' % (ck / ".hermes" / "bin" / "hermes"))
        p.chmod(0o755)

    old = make_venv(home / "tools" / "python-3.14.7+20260901-linux-x64")
    launcher = ck / ".hermes" / "bin" / "hermes"
    launcher.write_text(LAUNCHER.format(exe=old, checkout=str(ck)))
    launcher.chmod(0o755)
    return home, ck, bundle, old


def upgrade_interpreter(root, home, ck):
    """What tool provisioning did at 03:23: a new managed interpreter dir appears
    and the launcher is regenerated to exec it. Nothing re-anchors the .pth."""
    new = make_venv(home / "tools" / "python-3.14.9+20261021-linux-x64")
    (ck / ".hermes" / "bin" / "hermes").write_text(LAUNCHER.format(exe=new, checkout=str(ck)))
    return new


def probe(interpreter, ck, env, script=PROBE):
    """Run the launcher's own interpreter the way the launcher does (``-I``)."""
    e = dict(env)
    e["FLEET_TEST_CHECKOUT"] = str(ck)
    e["FLEET_TEST_FRAME"] = json.dumps(KEEP_FRAME)
    return run([str(interpreter), "-I", "-c", script], env=e, timeout=90)


def pths_under(root):
    return sorted(str(p) for p in Path(root).rglob("fleet_core_shims.pth"))


def pre_fix_installer():
    """The installer as shipped when the fleet stalled, straight from git."""
    out = Path(tempfile.mkdtemp(prefix="fleet-shim-red-")) / "install.py"
    r = run(["git", "-C", str(KIT), "show", "%s:fleet/shim/install.py" % RED_REF])
    if r.returncode != 0 or not r.stdout.startswith("#!"):
        raise AssertionError("cannot extract pre-fix installer from %s: %s" % (RED_REF, r.stderr[-200:]))
    out.write_text(r.stdout)
    return out


def site_dir_of(py):
    """The site-packages dir of a fixture venv (no probing: venv layout is fixed)."""
    return Path(py).parent.parent / ("lib/python%d.%d/site-packages" % sys.version_info[:2])


def scenario():
    """The red/green state machine -> [(stage, ok, detail)]."""
    checks = []
    root = Path(tempfile.mkdtemp(prefix="fleet-shims-t87db23e5-")).resolve()
    try:
        home, ck, bundle, old_py = build_fixture(root)
        env = child_env(root, extra_path=[root / "bin", home / ".local" / "bin"])
        old_site, cfg = site_dir_of(old_py), home / "config.yaml"

        def check(stage, cond, detail=""):
            checks.append((stage, bool(cond), detail))

        # ---- stage 1: the fleet home as it stood before the interpreter swap ---
        head = pre_fix_installer()
        r = run([sys.executable, str(head)], env=env)
        check("red/pre-fix installer exits 0", r.returncode == 0, (r.stdout + r.stderr)[-250:])
        check("red/pre-fix installer anchored the managed interpreter of the day",
              (old_site / "fleet_core_shims.pth").is_file(), json.dumps(pths_under(root)))
        check("red/keep frame validates in that interpreter (seam live)",
              probe(old_py, ck, env).returncode == 0, (probe(old_py, ck, env).stderr or "")[-160:])

        # ---- stage 2: 03:23 — tool provisioning replaces the interpreter -------
        new_py = upgrade_interpreter(root, home, ck)
        new_site = site_dir_of(new_py)
        check("red/the LIVE interpreter has no seam after the upgrade",
              not (new_site / "fleet_core_shims.pth").is_file(), str(new_site))
        r = probe(new_py, ck, env)
        check("red/production frame rejected by STOCK bytes in the live interpreter",
              r.returncode != 0 and "invalid_widget_bootstrap" in (r.stderr or ""),
              (r.stderr or r.stdout).strip().replace("\n", " ")[-170:])
        st = run([sys.executable, str(head), "--status"], env=env)
        reported = json.loads(st.stdout) if st.stdout.lstrip().startswith("{") else {}
        check("red/pre-fix --status still calls it healthy",
              st.returncode == 0 and reported.get("pths"), json.dumps(reported)[:200])
        check("red/pre-fix --status says nothing about the live interpreter",
              not any(str(new_site) in p for p in reported.get("pths", [])), json.dumps(reported.get("pths")))

        # ---- GREEN 1: the fixed installer refuses that state, loudly ------------
        chk = run([sys.executable, str(INSTALL), "--check", "--skip-live", "--json"], env=env)
        rep = json.loads(chk.stdout) if chk.stdout.lstrip().startswith("{") else {}
        named = [i for i in rep.get("interpreters", []) if i["interpreter"] == str(new_py)]
        check("green/--check exits 3 on the same state", chk.returncode == 3,
              "exit=%d %s" % (chk.returncode, (chk.stderr or chk.stdout)[-160:]))
        check("green/--check names the live interpreter", bool(named), json.dumps(rep.get("problems", []))[:220])
        check("green/--check classes it gateway (resolved from launchers, not globs)",
              bool(named) and "gateway" in named[0]["classes"],
              json.dumps({"classes": named[0].get("classes"), "sources": named[0].get("sources")} if named else {}))
        check("green/--check followed every redirect entry point",
              bool(named) and sum(1 for s in named[0]["sources"] if "launcher" in s) >= 3,
              json.dumps(named[0]["sources"] if named else []))
        check("green/--check wrote nothing", not (new_site / "fleet_core_shims.pth").is_file(), str(new_site))

        # ---- GREEN 2: anchor, verify, prove keep bytes serve -------------------
        r = run([sys.executable, str(INSTALL), "--skip-live"], env=env)
        check("green/install exits 0", r.returncode == 0, (r.stdout + r.stderr)[-300:])
        check("green/.pth landed in the live interpreter", (new_site / "fleet_core_shims.pth").is_file(),
              str(new_site))
        check("green/shared config text-surgery kept comments and existing entries",
              all(s in cfg.read_text() for s in ("# fleet-critical comment", "- existing-plugin", PLUGIN_ID)),
              cfg.read_text()[:300])
        chk2 = run([sys.executable, str(INSTALL), "--check", "--skip-live", "--json"], env=env)
        check("green/--check is clean afterwards", chk2.returncode == 0, (chk2.stdout + chk2.stderr)[-300:])
        rows = {i["interpreter"]: i for i in json.loads(chk2.stdout).get("interpreters", [])}
        live_row = rows.get(str(new_py))
        check("green/live interpreter verifies (finder + shim bytes + stock filename)",
              live_row is not None and live_row["verdict"] == "ok", json.dumps(live_row)[:1400])
        check("green/verification ran the interpreter both ways the fleet runs it (-I and -m)",
              live_row is not None and set((live_row.get("verify") or {})) == {"-I", "plain"},
              json.dumps(live_row.get("verify") if live_row else None)[:400])
        status = json.loads(run([sys.executable, str(INSTALL), "--status", "--skip-live"], env=env).stdout)
        inventory = {i["interpreter"] for i in status["interpreters"]}
        check("green/both managed interpreters are known to the installer",
              live_row is not None and str(old_py) in inventory and str(new_py) in inventory,
              json.dumps(sorted(inventory)))
        check("green/launcher decoy exec line was not followed",
              not any("decoy" in json.dumps(v) for v in rows.values()), json.dumps(list(rows))[:200])
        r = probe(new_py, ck, env)
        served = json.loads(r.stdout) if r.returncode == 0 and r.stdout.strip() else {}
        check("green/production frame now validated by KEEP bytes",
              r.returncode == 0 and served.get("marker") == "keep", (r.stderr or r.stdout)[-220:])
        check("green/keep bytes keep the STOCK filename (Path(__file__) fidelity)",
              served.get("file") == str(ck / "agent" / "widget.py"), json.dumps(served))
        r2 = probe(new_py, ck, env, script=PROBE_NO_PATH)
        noseam = json.loads(r2.stdout) if r2.returncode == 0 and r2.stdout.strip() else {}
        check("green/the seam makes the checkout importable on its own (bridges)",
              r2.returncode == 0 and noseam.get("marker") == "keep", (r2.stderr or r2.stdout)[-200:])
        check("green/anchor snapshot written into the fleet home",
              (home / "fleet-shims" / "install.py").is_file(), str(home / "fleet-shims"))
        chk4 = run([sys.executable, str(home / "fleet-shims" / "install.py"), "--check", "--skip-live",
                    "--production-only", "--quiet"], env=env)
        check("green/the ExecStartPre anchor copy re-audits clean (fail-closed hook)",
              chk4.returncode == 0, (chk4.stdout + chk4.stderr)[-250:])

        # ---- and the undo is one command -------------------------------------
        u = run([sys.executable, str(INSTALL), "--undo"], env=env)
        check("undo/removes every .pth in the fixture", u.returncode == 0 and not pths_under(root),
              json.dumps(pths_under(root)))
        chk3 = run([sys.executable, str(INSTALL), "--check", "--skip-live"], env=env)
        check("undo/the state is red again (--check exit 3)", chk3.returncode == 3, "exit=%d" % chk3.returncode)

        # ---- and the ExecStartPre shape heals it without a human --------------
        fx = run([sys.executable, str(home / "fleet-shims" / "install.py"), "--check", "--fix",
                  "--production-only", "--quiet", "--skip-live"], env=env)
        check("selfheal/ExecStartPre shape (--check --fix --production-only) re-anchors the live interpreter",
              fx.returncode == 0 and (new_site / "fleet_core_shims.pth").is_file(),
              "exit=%d %s" % (fx.returncode, (fx.stdout + fx.stderr)[-250:]))
        check("selfheal/the keep frame validates again after the hook ran",
              probe(new_py, ck, env).returncode == 0, (probe(new_py, ck, env).stderr or "")[-200:])
        fx2 = run([sys.executable, str(home / "fleet-shims" / "install.py"), "--check", "--fix",
                   "--production-only", "--quiet", "--skip-live"], env=env)
        check("selfheal/the hook is quiet and exit-0 when nothing is missing (no per-start churn)",
              fx2.returncode == 0 and not fx2.stdout.strip(), repr(fx2.stdout) + repr(fx2.stderr)[:200:])
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return checks


def live_discovery():
    """Read-only checks against the REAL box: discovery must name the interpreter
    the running gateway executes, resolved from the boot launcher, not from a glob."""
    checks = []
    home = Path.home() / ".hermes"
    launcher = home / "hermes-agent" / ".hermes" / "bin" / "hermes"
    if not launcher.is_file():
        return checks, "no boot launcher at %s — skipped" % launcher

    spec = importlib.util.spec_from_file_location("fleet_shim_install", INSTALL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    resolved = mod.resolve_launcher(launcher)
    checks.append(("live/boot launcher resolves to exactly one existing python",
                   len(resolved) == 1 and Path(resolved[0]).is_file() and mod._is_python(resolved[0]),
                   json.dumps(resolved)))
    pms = sorted((home / "installs").glob("*/environments/*/venv/bin/hermes"))
    if pms:
        got = mod.resolve_launcher(pms[0])
        checks.append(("live/PM console script resolves to its own venv python",
                       len(got) == 1 and "/venv/bin/" in got[0], json.dumps(got)))
    live = mod.live_gateway_interpreters()
    if not live or not resolved:
        return checks, "no running gateway — live cross-check skipped"
    pid, gateway_exe = live[0]
    checks.append(("live/discovery agrees with /proc/<gateway pid>/exe",
                   Path(gateway_exe).parent == Path(resolved[0]).parent,
                   "launcher=%s proc=%s (pid %d)" % (resolved, gateway_exe, pid)))
    found = mod.discover_interpreters(home, home / "hermes-agent", live=True)
    rows = [v for v in found.values() if str(Path(v["exe"]).parent) == str(Path(gateway_exe).parent)]
    checks.append(("live/the gateway interpreter is discovered and REQUIRED",
                   bool(rows) and rows[0]["required"] and "gateway" in rows[0]["classes"],
                   "%d interpreters discovered; row=%s" % (len(found), json.dumps(rows[:1])[:300])))
    return checks, "gateway pid %d exe %s; %d interpreters discovered" % (pid, gateway_exe, len(found))


def store_digest_scenario():
    """t_4645e54d: our .pth inside pm's managed Python must not read as damage (which makes any sync
    re-extract the shared tree), and real damage must still read as damage. Drives the checkout's real
    pm against a synthetic store (HERMES_RUNTIME_DIR); the live store is never opened."""
    checks, home = [], Path.home() / ".hermes"
    ck = home / "hermes-agent"
    if not (ck / "pm" / "store.py").is_file():
        return checks
    root = Path(tempfile.mkdtemp(prefix="fleet-shims-digest-")).resolve()
    try:
        lib = root / "tools" / "python-9.9-test" / "lib" / "python3.14"
        (lib / "site-packages").mkdir(parents=True)
        (lib / "os.py").write_text("stock\n")
        spec = importlib.util.spec_from_file_location("fleet_shim_install", INSTALL)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        exe = mod.resolve_launcher(ck / ".hermes" / "bin" / "hermes")[0]
        env = dict(os.environ, HERMES_RUNTIME_DIR=str(root / "tools"))
        digest = ("import sys; sys.path.insert(0, sys.argv[1]); from pathlib import Path; "
                  "from pm.store import tree_digest; print(tree_digest(Path(sys.argv[2])))")

        def tree():
            return run([exe, "-I", "-B", "-c", digest, str(ck), str(lib.parent.parent)]).stdout.strip()

        facts = root / "tools" / "facts.json"
        row = {"entry": "python-9.9-test", "version": "9.9", "env": {"PATH": ["{{store}}/python-9.9-test/bin"]},
               "target": "linux-x64", "artifacts": ["a" * 64], "digest": tree(), "owners": ["other-install"]}
        facts.write_text(json.dumps({"schema": 1, "packages": {"python": row}}))

        def settle():
            r = run([sys.executable, str(INSTALL), "--settle-store"], env=env)
            return r.returncode, r.stdout + r.stderr, json.loads(facts.read_text())["packages"]["python"]

        rc, out, got = settle()
        checks.append(("digest/untouched tree is left alone", rc == 0 and got == row, out[-200:]))
        pth = lib / "site-packages" / "fleet_core_shims.pth"
        pth.write_text(mod.pth_text(mod.home()))
        checks.append(("digest/red: our .pth reads as damage to pm", tree() != row["digest"], ""))
        rc, out, got = settle()
        same = {k: v for k, v in got.items() if k not in ("digest", "owners")} == \
            {k: v for k, v in row.items() if k not in ("digest", "owners")}
        checks.append(("digest/green: settled, rest of the row and its owners kept",
                       rc == 0 and got["digest"] == tree() and same and "other-install" in got["owners"], out[-200:]))
        settled = got
        (lib / "os.py").write_text("damaged\n")
        rc, out, got = settle()
        checks.append(("digest/damaged stdlib is never blessed", rc == 3 and got == settled, out[-200:]))
        (lib / "os.py").write_text("stock\n")
        facts.write_text(json.dumps({"schema": 1, "packages": {"python": row}}))
        pth.write_text(mod.pth_text(mod.home()) + "import evil\n")
        rc, out, got = settle()
        checks.append(("digest/an edited .pth is never blessed", rc == 3 and got == row, out[-200:]))
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return checks


def test_store_digest_covers_only_our_pth():
    failed = [c for c in store_digest_scenario() if not c[1]]
    assert not failed, "\n".join("  %s: %s" % (s, d) for s, _, d in failed)


def test_red_green_anchor_scenario():
    failed = [c for c in scenario() if not c[1]]
    assert not failed, "failing stages:\n" + "\n".join("  %s: %s" % (s, d) for s, _, d in failed)


def test_live_discovery_names_the_production_interpreter():
    checks, note = live_discovery()
    assert checks, note
    failed = [c for c in checks if not c[1]]
    assert not failed, "%s\nfailing checks:\n%s" % (note, "\n".join("  %s: %s" % (s, d) for s, _, d in failed))


def main():
    ok = True
    stages = scenario() + store_digest_scenario() + live_discovery()[0]
    for stage, passed, detail in stages:
        ok &= passed
        print("%-5s %-62s %s" % ("PASS" if passed else "FAIL", stage, "" if passed else "-> " + str(detail)[:240]))
    print("\n%d stage(s), %d failure(s)" % (len(stages), sum(1 for _, p, _ in stages if not p)))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
