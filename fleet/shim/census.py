#!/usr/bin/env python3
"""Fleet-behavior census over the PLUGIN-dispositioned ledger rows.

    census.py --status                # finder/drift audit via the plugin status file
    census.py --audit                 # run the audit live in THIS interpreter (needs -pth seam)
    census.py --map                   # PLUGIN row -> mapped modules/tests table
    census.py --run [--rows plugin|keep] [--python <interpreter>]  # execute mapped tests

Tests run inside the fleet-shims kit (worktree of fleet/keep-mainline) with a
.pth-seamed interpreter: KEEP modules resolve to shimroot (meta_path beats any
sys.path), unmodified modules are byte-identical to the stock checkout, so the
result is the behavior of `stock checkout + bundle`. Rows without an automated
probe are reported MANUAL (never silently PASS).
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

PLUGIN_ID = "fleet-core-shims"


def home():
    # Staging may pin a bundle home via FLEET_SHIMS_HERMES_HOME; the default is
    # the SHARED fleet home, never the profile home of the invoking session.
    return Path(os.environ.get("FLEET_SHIMS_HERMES_HOME") or Path.home() / ".hermes")


def manifest():
    p = home() / "plugins" / PLUGIN_ID / "bundle" / "manifest.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def kit_dir():
    return Path(os.environ.get("FLEET_SHIMS_KIT") or home() / "fleet-shims-kit")


def cmd_status():
    st = home() / "fleet-shims-status.json"
    print(st.read_text(encoding="utf-8") if st.is_file() else "no status file yet")
    return 0


def cmd_audit(python):
    code = ("import json,fleet_shims_bootstrap as b;"
            "print(json.dumps(b.fleet_shims_audit(check_drift=True)))")
    r = subprocess.run([python or sys.executable, "-c", code], capture_output=True, text=True,
                       env={**os.environ, "HERMES_HOME": str(home())})
    print(r.stdout or r.stderr)
    return r.returncode


def cmd_map():
    m = manifest()
    rows = m.get("census_map", {})
    width = max((len(h) for h in rows), default=12)
    out = []
    for h, info in sorted(rows.items()):
        tests = info.get("tests") or []
        out.append({"row": h, "subject": info["subject"][:70],
                    "seam": (info.get("seam") or "")[:40],
                    "tests": [t.replace("tests/", "") for t in tests] or ["MANUAL"]})
    print(json.dumps(out, indent=1))
    print(f"\n{len(rows)} PLUGIN rows; "
          f"{sum(1 for v in rows.values() if v.get('tests'))} with automated tests, "
          f"{sum(1 for v in rows.values() if not v.get('tests'))} MANUAL")
    return 0


def cmd_run(rows_mode, python, extra):
    m = manifest()
    kit = kit_dir()
    if not (kit / "fleet" / "shim").is_dir():
        print(f"kit missing at {kit} (expected worktree of fleet/keep-mainline)")
        return 2
    pytest = python or str(Path.home() / ".hermes/hermes-agent/.venv/bin/python")
    if rows_mode == "plugin":
        tests = sorted({t for info in m.get("census_map", {}).values() for t in info.get("tests", [])})
    else:
        r = subprocess.run(["git", "diff", "--name-only", "origin/main", "HEAD", "--", "tests/"],
                           capture_output=True, text=True, cwd=kit)
        tests = sorted(f for f in r.stdout.split() if f.endswith(".py"))
    manual = [h for h, info in m.get("census_map", {}).items() if not info.get("tests")] \
        if rows_mode == "plugin" else []
    if not tests:
        print("no tests mapped")
        return 1
    env = {**os.environ, "HERMES_HOME": os.environ.get("FLEET_SHIMS_HERMES_HOME", str(home()))}
    bundle = Path(os.environ.get("FLEET_SHIMS_BUNDLE") or home() / "plugins" / PLUGIN_ID)
    prev_pp = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(bundle) + (os.pathsep + prev_pp if prev_pp else "")
    proc = subprocess.run([pytest, "-x" if os.environ.get("CENSUS_FAILFAST") else "-q",
                           "-p", "no:cacheprovider", "-p", "fleet_shims_pytest_plugin", *tests],
                          cwd=kit, env=env)
    print(f"\ncensus[{rows_mode}]: {len(tests)} test file(s), exit={proc.returncode}; "
          f"MANUAL rows (no automated probe): {manual}")
    return proc.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--map", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--rows", default="plugin", choices=["plugin", "keep"])
    ap.add_argument("--python", default=None)
    a = ap.parse_args()
    if a.status:
        return cmd_status()
    if a.audit:
        return cmd_audit(a.python)
    if a.map:
        return cmd_map()
    if a.run:
        return cmd_run(a.rows, a.python, None)
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
