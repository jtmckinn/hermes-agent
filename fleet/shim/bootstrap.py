"""fleet_shims_bootstrap — interpreter seam for the fleet-core-shims bundle.

Installed ONLY via a ``fleet_core_shims.pth`` line in a consumer interpreter's
site-packages (see install.py). Runs before any Hermes module import, which is the
only point early enough to cover ``gateway/run.py``'s eager import closure
(agent.conversation_loop, agent.turn_context, ...) — plugin registration runs
later than that (discover_plugins() is lazy).

Self-contained contract: stdlib only, py3.11+ syntax, never raises into site
(any failure leaves the interpreter exactly as if the bundle were absent), and
zero cost for processes that never import a mapped module.

Mechanism: a sys.meta_path finder that serves KEEP-modified (and fork-only)
modules from ``bundle/shimroot/`` under their STOCK module names, compiling the
shim bytes with the STOCK file path as ``co_filename``. Filename injection keeps
every ``Path(__file__)``-relative resolution (checkout root, sibling data,
supervisor scripts) pointing at the real checkout, so the process behaves like
the migration merge tree while the checkout itself stays exactly stock.

Bytecode is cached in ``bundle/cache/<abi>/`` keyed by the sha256 of the shim
bytes — stock-file mtime never gates cache validity (stock content changing is
the drift-guard's job, not the cache's).
"""

import os
import sys


def _init():
    import hashlib
    import importlib.machinery
    import importlib.util
    import json
    from pathlib import Path

    bundle = Path(__file__).resolve().parent
    manifest_path = bundle / "bundle" / "manifest.json"
    if not manifest_path.is_file():
        return
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    modules = manifest.get("modules") or {}
    checkout = manifest.get("checkout_root") or ""
    if not modules or not checkout or not Path(checkout).is_dir():
        return

    shimroot = bundle / "bundle" / "shimroot"
    cache_dir = bundle / "bundle" / "cache" / ("py%d.%d" % sys.version_info[:2])
    loaded = []

    class _ShimLoader(importlib.machinery.SourceFileLoader):
        """Serves shim bytes under the stock identity.

        self.path is the STOCK path (so __file__, linecache, sibling-resource
        resolution all behave stock); get_code reads the SHIM bytes and compiles
        with the stock filename. Cache keyed by shim-content hash, never by the
        stock mtime (which intentionally does not move when a shim is rebuilt).
        exec_module additionally publishes the SHIM source into linecache under
        the stock name, so inspect.getsource / traceback line numbers match the
        code actually executing (source-introspecting consumers must see the
        shim, not the stock bytes the filename names).
        """

        def __init__(self, fullname, path, *, shim_path, key):  # pragma: no cover - trivial
            super().__init__(fullname, str(path))
            self._shim_path = str(shim_path)
            self._key = key

        def exec_module(self, module):
            code = self.get_code(module.__name__)
            try:
                import linecache

                with open(self._shim_path, "r", encoding="utf-8") as f:
                    lines = f.readlines()
                linecache.cache[self.path] = (len("".join(lines)), None, lines, self.path)
            except OSError:
                pass
            return super(importlib.machinery.SourceFileLoader, self).exec_module(module)

        def get_code(self, fullname):
            cache_file = cache_dir / (self._key + ".pyc")
            data = Path(self._shim_path).read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            if cache_file.is_file():
                try:
                    blob = cache_file.read_bytes()
                    if blob[:64] == digest.encode("ascii"):
                        import marshal

                        return marshal.loads(blob[64:])
                except OSError:
                    pass
            code = compile(data, self.path, "exec", dont_inherit=True)
            try:
                import marshal

                cache_dir.mkdir(parents=True, exist_ok=True)
                tmp = cache_file.with_suffix(".tmp%d" % os.getpid())
                tmp.write_bytes(digest.encode("ascii") + marshal.dumps(code))
                tmp.replace(cache_file)
            except OSError:
                pass
            return code

    class _ShimFinder:
        """MetaPathFinder: mapped module names resolve to shimroot copies."""

        def find_spec(self, fullname, path=None, target=None):
            entry = modules.get(fullname)
            if entry is None:
                return None
            rel = entry["shim"]
            shim_abs = shimroot / rel
            if not shim_abs.is_file():
                return None
            stock = str(Path(checkout) / rel)
            search = None
            if entry.get("package"):
                search = [str(Path(checkout) / rel).rsplit("/", 1)[0]]
            loader = _ShimLoader(fullname, stock, shim_path=shim_abs,
                                 key=hashlib.sha256(rel.encode("utf-8")).hexdigest()[:32])
            spec = importlib.util.spec_from_loader(fullname, loader)
            if spec is not None and search is not None:
                spec.submodule_search_locations = search
            if spec is not None:
                loaded.append(fullname)
            return spec

    finder = _ShimFinder()
    # Respect a module already imported before site finished (e.g. a pth-ordered
    # earlier bootstrap pulled it in): never re-serve what sys.modules holds.
    for name in modules:
        if name in sys.modules and getattr(sys.modules[name], "__fleet_shim__", None) is None:
            if str(getattr(sys.modules[name], "__file__", "")).startswith(str(shimroot)):
                continue
    sys.meta_path.insert(0, finder)

    # Convenience for non-launcher interpreters (test suite, gate tools): make the
    # checkout importable at lowest precedence. Never shadows site-packages.
    if checkout not in sys.path:
        sys.path.append(checkout)

    def fleet_shims_audit(check_drift=True):
        """Status for the plugin / census: what was served, and whether stock has
        drifted from the pinned base the bundle was rebuilt against."""
        # built_from is the manifest THIS process loaded; the file may have moved since.
        out = {"pinned_base": manifest.get("base_commit"), "checkout_root": checkout,
               "built_from": manifest.get("keep_commit"),
               "served": sorted(set(loaded)), "drifted": [], "missing_stock": []}
        if not check_drift:
            return out
        for name, entry in sorted(modules.items()):
            if entry.get("fork_only"):
                continue  # no stock base exists to compare or be missing by design
            stock = Path(checkout) / entry["shim"]
            if not stock.is_file():
                out["missing_stock"].append(name)
                continue
            want = entry.get("stock_sha256")
            if not want:
                continue
            try:
                got = hashlib.sha256(stock.read_bytes()).hexdigest()
            except OSError:
                out["missing_stock"].append(name)
                continue
            if got != want:
                out["drifted"].append(name)
        return out

    import atexit  # keep a reference reachable without polluting builtins
    fleet_shims_bootstrap_audit = fleet_shims_audit  # noqa: F841
    _AUDIT.append(fleet_shims_audit)


_AUDIT = []


def fleet_shims_audit(check_drift=True):
    """Module-level entry: delegate to the live bootstrap's audit (no-op dict if
    the bundle was never installed into this interpreter)."""
    if not _AUDIT:
        return {"pinned_base": None, "checkout_root": None, "served": [],
                "drifted": [], "missing_stock": [], "installed": False}
    out = _AUDIT[-1](check_drift)
    out["installed"] = True
    return out


try:
    _init()
except BaseException:  # a broken bundle must never kill an interpreter
    import traceback

    try:
        sys.stderr.write("fleet_shims_bootstrap: FAILED to install (stock behavior in force)\n")
        traceback.print_exc(file=sys.stderr)
    except Exception:
        pass
