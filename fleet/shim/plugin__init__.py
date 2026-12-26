"""fleet-core-shims plugin: audit + status seam for the interpreter-level finder.

The shadowing itself happens in bootstrap.py (installed via .pth, before any
core import — plugin registration is far too late for gateway/run.py's eager
closure). This register() verifies the finder is live, checks per-module stock
drift against the pinned base, and publishes ~/.hermes/fleet-shims-status.json
for census/monitoring. Drift is LOUD (ERROR log + status file): stock changed
under a shim means the bundle needs re-anchor (fleet/shim/reanchor.sh).
"""
import json
import logging
import sys
from pathlib import Path

LOG = logging.getLogger("fleet_core_shims")


def _status_path():
    import os

    base = os.environ.get("HERMES_HOME") or str(Path.home() / ".hermes")
    return Path(base) / "fleet-shims-status.json"


def register(ctx):
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    try:
        import fleet_shims_bootstrap
    except Exception as exc:  # bundle absent or interpreter seam missing
        LOG.warning("fleet-core-shims: bootstrap not importable (%s) — stock behavior in force", exc)
        return

    audit = fleet_shims_bootstrap.fleet_shims_audit(check_drift=True)
    manifest = {}
    try:
        manifest = json.loads((Path(here) / "bundle" / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    status = {
        "finder_installed": any(type(f).__name__ == "_ShimFinder" for f in sys.meta_path),
        "pinned_base": audit.get("pinned_base"),
        "built_from": manifest.get("keep_commit"),
        "served_here": audit.get("served", []),
        "drifted": audit.get("drifted", []),
        "missing_stock": audit.get("missing_stock", []),
        "modules": len(manifest.get("modules", {})),
    }
    if status["drifted"] or status["missing_stock"]:
        LOG.error("fleet-core-shims DRIFT: stock changed under %d module(s) since pin %s — "
                  "run fleet/shim/reanchor.sh (drifted=%s missing=%s)",
                  len(status["drifted"]) + len(status["missing_stock"]), status["pinned_base"],
                  status["drifted"][:10], status["missing_stock"][:10])
    elif not status["finder_installed"]:
        LOG.error("fleet-core-shims: finder not on sys.meta_path — run install.py (stock behavior in force)")
    else:
        LOG.info("fleet-core-shims OK: base %s, %d module(s) mapped, %d served in this process",
                 status["pinned_base"], status["modules"], len(status["served_here"]))
    try:
        target = _status_path()
        target.write_text(json.dumps(status, indent=2), encoding="utf-8")
    except OSError as exc:
        LOG.warning("fleet-core-shims: cannot write status file: %s", exc)
