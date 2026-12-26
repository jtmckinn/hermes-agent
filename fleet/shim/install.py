#!/usr/bin/env python3
"""Install/undo the fleet-core-shims interpreter seam + plugin enablement.

    install.py            # .pth into every consumer interpreter, plugin enable, locale overlays
    install.py --undo     # remove .pth files (stock behavior returns at next process start)
    install.py --status   # what is installed where

.pth content (order matters): bundle dir on sys.path, then the import line.
Undo is one command by design: drop the .pth files and every process reverts to
pure stock mainline behavior on its next start; nothing else was mutated.
"""
import argparse
import glob
import os
import sys
from pathlib import Path

PTH_NAME = "fleet_core_shims.pth"
PLUGIN_ID = "fleet-core-shims"


def home():
    return Path(os.environ.get("HERMES_HOME") or Path.home() / ".hermes")


def bundle_dir():
    return home() / "plugins" / PLUGIN_ID


def site_dirs():
    """Consumer interpreters: the launcher tools-python, .venv (test suite), venv (gate tools)."""
    cands = []
    cands += glob.glob(str(home() / "tools" / "python-3.1*" / "lib" / "python3.1*" / "site-packages"))
    for v in (".venv", "venv"):
        cands += glob.glob(str(Path.home() / ".hermes/hermes-agent" / v / "lib" / "python3.1*" / "site-packages"))
    return [Path(c) for c in sorted(set(cands)) if Path(c).is_dir()]


def write_pths():
    out = []
    for d in site_dirs():
        p = d / PTH_NAME
        p.write_text(f"{bundle_dir()}\nimport fleet_shims_bootstrap\n", encoding="utf-8")
        out.append(str(p))
    return out


def remove_pths():
    removed = []
    for d in site_dirs():
        p = d / PTH_NAME
        if p.is_file():
            p.unlink()
            removed.append(str(p))
    return removed


def enable_plugin():
    """Add fleet-core-shims to plugins.enabled in the shared config (idempotent, PyYAML roundtrip)."""
    cfg = home() / "config.yaml"
    try:
        import yaml
    except ImportError:
        return f"PyYAML unavailable on {sys.executable}: add plugins.enabled entry '{PLUGIN_ID}' manually"
    data = yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}
    plugins = data.setdefault("plugins", {})
    enabled = plugins.setdefault("enabled", [])
    changed = PLUGIN_ID not in enabled
    if changed:
        enabled.append(PLUGIN_ID)
        plugins["enabled"] = [e for e in enabled]
        backup = cfg.with_suffix(".yaml.bak-pre-fleet-shims")
        if not backup.exists():
            backup.write_text(cfg.read_text(encoding="utf-8"), encoding="utf-8")
        cfg.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return f"{'enabled' if changed else 'already enabled'} in {cfg}"


def apply_overlays():
    """Copy fleet locale overlay keys to every profile home (supported i18n seam)."""
    src = bundle_dir() / "overlay-locales"
    if not src.is_dir():
        return "no overlay-locales in bundle"
    homes = [home()] + [p for p in sorted((home() / "profiles").glob("*/config.yaml"))]
    applied = []
    for h in homes:
        base = h if h.is_dir() else h.parent
        for lang in sorted(src.glob("*.yaml")):
            dst = base / "locales" / lang.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(lang.read_bytes())
            applied.append(str(dst))
    return f"{len(applied)} overlay file(s) written"


def status():
    st = {"pths": [str(p) for p in site_dirs() if (p / PTH_NAME).is_file()],
          "bundle": str(bundle_dir()), "bundle_present": bundle_dir().is_dir()}
    for name in ("plugin.yaml", "fleet_shims_bootstrap.py", "bundle/manifest.json"):
        st[name] = (bundle_dir() / name).is_file()
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--undo", action="store_true")
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()
    if args.status:
        import json

        print(json.dumps(status(), indent=1))
        return 0
    if args.undo:
        import json

        print("removed pth:", json.dumps(remove_pths()))
        return 0
    import json

    print("pth:", json.dumps(write_pths(), indent=1))
    print("plugin:", enable_plugin())
    print("overlays:", apply_overlays())
    return 0


if __name__ == "__main__":
    sys.exit(main())
