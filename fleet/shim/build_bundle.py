#!/usr/bin/env python3
"""Build the fleet-core-shims plugin bundle from the fleet/keep-mainline tree.

Run INSIDE the keep worktree (default: the tree containing this script):

    python3 fleet/shim/build_bundle.py [--dest ~/.hermes/plugins/fleet-core-shims]
                                       [--ledger <LEDGER.jsonl>] [--checkout ~/.hermes/hermes-agent]

Bundle = every runtime file that differs from the merge base's upstream leg
(= KEEP behavior, DROP already subtracted by ledger construction) + modified
data files, plus manifest with per-module stock hashes (drift pin), the ledger
census map (row -> module(s) -> candidate tests), and the locales overlay.
Idempotent; --undo consumers' job is install.py.
"""
import argparse
import collections
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

NON_RUNTIME_PREFIXES = ("tests/", "docs/", "apps/", "website/", "locales/", "scripts/",
                        ".github/", "fleet/")


def sh(*args, cwd=None):
    return subprocess.run(args, capture_output=True, text=True, cwd=cwd, check=True).stdout


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def module_name(rel):
    parts = rel[: -len(".py")].split("/")
    if parts[-1] == "__init__":
        return ".".join(parts[:-1]), True
    return ".".join(parts), False


def deep_diff(base, overlay):
    """Keys/values in `overlay` not equal to `base` — the fleet locale additions."""
    out = {}
    if not isinstance(base, dict) or not isinstance(overlay, dict):
        return out if overlay == base else None  # scalar handled by caller
    for k, v in overlay.items():
        b = base.get(k, "__MISSING__")
        if b == "__MISSING__":
            out[k] = v
        elif isinstance(v, dict) and isinstance(b, dict):
            sub = deep_diff(b, v)
            if sub:
                out[k] = sub
        elif b != v:
            out[k] = v
        else:
            continue
    return out


def main():
    ap = argparse.ArgumentParser()
    here = Path(__file__).resolve()
    ap.add_argument("--tree", default=str(here.parents[2]))
    ap.add_argument("--dest", default=str(Path.home() / ".hermes/plugins/fleet-core-shims"))
    ap.add_argument("--ledger", default=str(Path.home() / "atlasclaw/artifacts/stock-mainline-migration-ledger-20261226/LEDGER.jsonl"))
    ap.add_argument("--checkout", default=str(Path.home() / ".hermes/hermes-agent"))
    args = ap.parse_args()
    tree = Path(args.tree)
    dest = Path(args.dest)

    base_upstream = sh("git", "rev-parse", "origin/main", cwd=tree).strip()
    keep_commit = sh("git", "rev-parse", "HEAD", cwd=tree).strip()
    changed = sh("git", "diff", "--name-only", "origin/main", "HEAD", cwd=tree).split()

    runtime = []
    for f in changed:
        if f == ".dirty-allow" or f.endswith(".md") or f == "pyproject.toml":
            continue
        if f.startswith(NON_RUNTIME_PREFIXES):
            continue
        if "/test_" in f or Path(f).name.startswith("test_"):
            continue
        runtime.append(f)

    # ledger rows per module path
    rows_by_file = collections.defaultdict(list)
    plugin_rows = {}
    for line in Path(args.ledger).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("disposition") == "PLUGIN":
            plugin_rows[r["hash12"]] = r
        for f in r.get("files") or []:
            rows_by_file[f].append(r["hash12"])

    # candidate tests per changed runtime file: fork-modified test files mentioning the leaf name
    test_files = [f for f in changed if (f.startswith("tests/") or "/test_" in f or Path(f).name.startswith("test_"))
                  and not f.startswith("tests/scripts/") or f.startswith("tests/")]
    test_texts = {}
    for f in test_files:
        p = tree / f
        if p.is_file():
            test_texts[f] = p.read_text(encoding="utf-8", errors="replace")

    modules = {}
    shimroot = dest / "bundle" / "shimroot"
    if shimroot.exists():
        shutil.rmtree(shimroot)
    for rel in sorted(runtime):
        src = tree / rel
        if not src.is_file():
            continue  # deleted relative to base
        dst = shimroot / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        if rel.endswith(".py"):
            name, is_pkg = module_name(rel)
            entry = {
                "shim": rel,
                "package": is_pkg,
                "shim_sha256": sha256(dst),
                "rows": sorted(set(rows_by_file.get(rel, []))),
                "fork_only": not _in_origin_main(tree, rel),
            }
            base_sha = origin_main_sha(tree, rel)
            if base_sha:
                entry["stock_sha256"] = base_sha
            modules[name] = entry

    # census map: PLUGIN row -> candidate test files
    census_map = {}
    for h, r in plugin_rows.items():
        own_tests = [f for f in (r.get("files") or [])
                     if (f.startswith("tests/") or "/test_" in f or Path(f).name.startswith("test_"))
                     and (tree / f).is_file()]
        leaves = []
        for f in r.get("files") or []:
            leaf = Path(f).stem
            if leaf not in ("__init__",) and not leaf.startswith("test_"):
                leaves.append(leaf)
        hits = sorted(t for t, text in test_texts.items()
                      if h in text or any(l in text for l in leaves))
        hits = sorted(set(own_tests) | set(hits))
        census_map[h] = {
            "subject": r.get("subject", ""),
            "seam": r.get("seam", ""),
            "tests": hits[:8],
        }

    # locales overlay (fleet keys vs origin/main)
    overlay_dir = dest / "overlay-locales"
    if overlay_dir.exists():
        shutil.rmtree(overlay_dir)
    overlay_dir.mkdir(parents=True, exist_ok=True)
    import yaml  # requires an interpreter with PyYAML (venv)

    for lang_file in sh("git", "diff", "--name-only", "origin/main", "HEAD", "--", "locales/", cwd=tree).split():
        rel_path = Path(lang_file).relative_to("locales")
        want = yaml.safe_load((tree / lang_file).read_text(encoding="utf-8")) or {}
        try:
            have = yaml.safe_load(sh("git", "show", f"origin/main:{lang_file}", cwd=tree)) or {}
        except subprocess.CalledProcessError:
            have = {}
        diff = deep_diff(have, want)
        if diff:
            out = overlay_dir / rel_path
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(yaml.safe_dump(diff, allow_unicode=True, sort_keys=False), encoding="utf-8")

    shutil.copy2(here.parent / "bootstrap.py", dest / "fleet_shims_bootstrap.py")
    shutil.copy2(here.parent / "pytest_plugin.py", dest / "fleet_shims_pytest_plugin.py")
    shutil.copy2(here.parent / "plugin.yaml", dest / "plugin.yaml")
    shutil.copy2(here.parent / "plugin__init__.py", dest / "__init__.py")

    manifest = {
        "base_commit": base_upstream,
        "keep_commit": keep_commit,
        "generated_by": "fleet/shim/build_bundle.py",
        "checkout_root": str(Path(args.checkout).resolve()),
        "modules": modules,
        "census_map": census_map,
        "plugin_rows": {h: {"subject": r.get("subject", ""), "seam": r.get("seam", "")}
                        for h, r in plugin_rows.items()},
    }
    (dest / "bundle" / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(json.dumps({"dest": str(dest), "modules": len(modules),
                      "runtime_files": len(runtime),
                      "plugin_rows": len(plugin_rows),
                      "rows_with_tests": sum(1 for v in census_map.values() if v["tests"]),
                      "overlay_langs": sorted(p.name for p in overlay_dir.glob('*.yaml'))}, indent=1))


def _in_origin_main(tree, rel):
    try:
        sh("git", "cat-file", "-e", f"origin/main:{rel}", cwd=tree)
        return True
    except subprocess.CalledProcessError:
        return False


def origin_main_sha(tree, rel):
    """sha256 of the file AS OF origin/main (the pinned base), independent of any
    checkout state — the live checkout may still be the old fork while building."""
    try:
        out = subprocess.run(["git", "show", f"origin/main:{rel}"], capture_output=True,
                             cwd=tree, check=True).stdout
        return hashlib.sha256(out).hexdigest()
    except subprocess.CalledProcessError:
        return None


if __name__ == "__main__":
    sys.exit(main())
