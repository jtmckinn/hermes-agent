#!/usr/bin/env python3
"""Install/undo the fleet-core-shims interpreter seam + plugin enablement.

    install.py                # .pth into every consumer interpreter, plugin enable, locale overlays
    install.py --check        # audit only, never writes: exit 3 when a REQUIRED interpreter lacks the seam
    install.py --check --fix  # anchor what is missing, then re-audit (the gateway ExecStartPre hook)
    install.py --status       # per-interpreter verdict (JSON)
    install.py --undo         # remove .pth files (stock behavior returns at next process start)

WHICH INTERPRETERS (t_87db23e5). The first installer globbed for interpreter
SHAPES (``tools/python-3.1*/lib/python3.1*/site-packages`` and friends) and
reported success when the glob matched nothing. A glob answers "what looked like
a Hermes consumer at the moment this ran", not "what interpreter runs Hermes".
The managed interpreter is upgraded in place by tool provisioning
(``tools/python-3.14.7+20260901`` -> ``python-3.14.9+20261021`` at 03:23 on
2026-12-26); the boot launcher was regenerated to exec the new dir; nothing
re-anchored the ``.pth``. The gateway unit's ExecStart is that launcher and
kanban workers spawn ``[sys.executable, '-m', 'agent.managed_worker']``, so the
gateway AND every worker ran 142 modules as STOCK bytes: stock
``agent/managed_worker.py`` line 145 raised ``invalid_managed_worker_bootstrap``
for every worker (88 in one profile's log, 250+ fleet-wide) before the witness
card caught it. The old ``--status`` said "pths: 3 installed" the whole time.

So the interpreter set is RESOLVED from what actually executes Hermes code, and
the result is VERIFIED by running each interpreter, not by listing files:

  gateway   the interpreter the boot-checkout launcher execs (systemd ExecStart),
            plus the interpreter of the LIVE gateway process (``/proc/<pid>/exe``)
  cli       every ``hermes`` entry point: PATH, ``~/.local/bin``, PM install venvs
  bridge    uv-managed PM environments (the MCP/board bridges import hermes_cli/agent)
  tooling   ``.venv`` (test suite) and ``venv`` (gate tools, unit drop-ins)
  managed   every ``tools/python-*`` (superset: catches a launcher pinned to an
            older managed dir)

``gateway`` and ``cli`` are REQUIRED: ``--check`` exits 3 when one of them has no
verified seam instead of reporting a green install. A process that boots stock
silently loses fleet behavior (this incident), which is worse than a start that
refuses loudly — so the gateway unit's ExecStartPre runs
``install.py --check --fix --production-only`` from a local snapshot copy
(``~/.hermes/fleet-shims/install.py``, refreshed by every full install) and the
seam re-anchors itself on the next start after any interpreter upgrade.

.pth content (order matters): bundle dir on sys.path, then the import line.
Undo is one command by design: drop the .pth files and every process reverts to
pure stock mainline behavior on its next start; nothing else was mutated.
"""
import argparse
import glob
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

PTH_NAME = "fleet_core_shims.pth"
PLUGIN_ID = "fleet-core-shims"
ANCHOR_NAME = "fleet-shims"          # ~/.hermes/fleet-shims/install.py (local ExecStartPre copy)
REQUIRED_CLASSES = ("gateway", "cli")
CLASS_PRIORITY = ("gateway", "cli", "bridge", "tooling", "managed")
GATEWAY_UNITS = ("hermes-gateway", "hermes-gateway@")
PY_BASENAME = re.compile(r"^python(3(\.\d+)?)?$")

PROBE = (
    "import json, site, sys, sysconfig\n"
    "p = sysconfig.get_paths()\n"
    "print(json.dumps({'exe': sys.executable, 'prefix': sys.prefix, 'base_prefix': sys.base_prefix,\n"
    "  'version': '%d.%d' % sys.version_info[:2], 'site': site.getsitepackages(),\n"
    "  'purelib': p['purelib'], 'platlib': p['platlib']}))\n"
)

# Runs IN THE TARGET INTERPRETER. Proves the seam actually loaded there: the
# bootstrap imports, the finder is on sys.meta_path, and the finder serves KEEP
# bytes under the STOCK filename. find_spec() is a direct call on the finder, so
# nothing fleet-side is imported (no side effects from probing a live box).
VERIFY = (
    "import json, os, sys\n"
    "out = {'exe': sys.executable, 'finder': False, 'audit': None, 'served_spec': None, 'error': None}\n"
    "try:\n"
    "    import fleet_shims_bootstrap as b\n"
    "    out['audit'] = b.fleet_shims_audit(check_drift=False)\n"
    "    out['bootstrap'] = str(b.__file__)\n"
    "    f = [x for x in sys.meta_path if type(x).__name__ == '_ShimFinder']\n"
    "    out['finder'] = bool(f)\n"
    "    if f:\n"
    "        import json as _j, pathlib as _p\n"
    "        mods = _j.loads((_p.Path(b.__file__).resolve().parent / 'bundle' / 'manifest.json')"
    ".read_text(encoding='utf-8'))['modules']\n"
    "        name = sorted(mods)[0]\n"
    "        spec = f[0].find_spec(name, None, None)\n"
    "        out['served_spec'] = {'module': name,\n"
    "                              'stock_filename': getattr(spec.loader, 'path', None),\n"
    "                              'shim_source': getattr(spec.loader, '_shim_path', None),\n"
    "                              'loader': type(spec.loader).__name__}\n"
    "except BaseException as exc:\n"
    "    out['error'] = '%s: %s' % (type(exc).__name__, exc)\n"
    "print(json.dumps(out))\n"
)


def home():
    """SHARED fleet home (~/.hermes), never a profile home: the seam is
    interpreter-global (one bundle, one .pth, shared plugin config, profile
    overlays under <home>/profiles/*/). A profile-session HERMES_HOME must not
    relocate it (t_c6822b1d swap caught exactly this)."""
    return Path(os.environ.get("FLEET_SHIMS_HERMES_HOME") or Path.home() / ".hermes").expanduser()


def checkout_root(h):
    return Path(os.environ.get("FLEET_SHIMS_CHECKOUT") or h / "hermes-agent").expanduser()


def bundle_dir(h):
    return h / "plugins" / PLUGIN_ID


# ---------------------------------------------------------------- discovery --
def _read(p):
    try:
        return p.read_text(encoding="utf-8", errors="replace")
    except (OSError, ValueError):
        return ""


def manifest_checkout(bundle):
    """The checkout root the bundle's manifest pins — the path the finder serves
    stock filenames from. Authoritative over the default ``<home>/hermes-agent``."""
    try:
        data = json.loads((bundle / "bundle" / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    val = data.get("checkout_root")
    return Path(val) if val else None


def _expand(tok, script_text):
    """Resolve a shell token from an exec line: ~, $HOME/VAR, and VAR=/path
    assignments declared earlier in the same script."""
    for m in re.finditer(r"^\s*([A-Za-z_][A-Za-z0-9_]*)=(['\"]?)(\S+?)\2\s*(?:#.*)?$", script_text, re.M):
        tok = tok.replace("$" + m.group(1), m.group(3)).replace("${" + m.group(1) + "}", m.group(3))
    return os.path.expandvars(os.path.expanduser(tok.strip("\"'")))


def _is_python(exe):
    return bool(PY_BASENAME.match(Path(exe).name))


def _looks_like_script(p):
    try:
        if not p.is_file() or p.stat().st_size > 4_000_000:
            return False
        with open(p, "rb") as f:
            head = f.read(4)
    except OSError:
        return False
    return not head.startswith(b"\x7fELF")


def resolve_launcher(launcher, depth=0, _seen=None):
    """Interpreter path(s) a launcher script ultimately execs (chain-followed).

    Handles the three shapes found in the field: the generated boot launcher
    (``#!/bin/sh`` + ``exec <abs>/bin/python3 -I -c '<multi-line payload>' "$@"``),
    a one-line redirect (``~/.local/bin/hermes`` -> the boot launcher), and a
    venv console script whose interpreter is the sibling ``bin/python``.
    """
    seen = _seen or set()
    try:
        rp = launcher.resolve()
    except OSError:
        return []
    if depth > 6 or str(rp) in seen or not _looks_like_script(rp):
        return []
    seen.add(str(rp))
    text = _read(rp)
    if not text:
        return []
    first = text.split("\n", 1)[0]
    if first.startswith("#!"):  # pip console scripts pin their own interpreter
        sheb = first[2:].split()
        cand = _expand(sheb[0], text) if sheb else ""
        if cand and _is_python(cand) and Path(cand).is_file():
            return [str(Path(cand))]
    for line in text.splitlines():
        m = re.match(r"^\s*exec\s+(.*\S)\s*$", line)
        if not m:
            continue
        rest = m.group(1)
        try:
            toks = shlex.split(rest)
        except ValueError:  # the generated launcher's -c payload is a multi-line quote
            toks = rest.split()
        i = 0
        while i < len(toks) and (toks[i].startswith("-") or toks[i] in ("-a", "-c")):
            i += 2 if toks[i] == "-a" else 1  # exec -a <name> <cmd>
        if i >= len(toks):
            break
        cand = _expand(toks[i], text)
        if cand and Path(cand).is_file():
            if _is_python(cand):
                return [str(Path(cand))]
            if depth < 6:
                return resolve_launcher(Path(cand), depth + 1, seen)
        break  # only the first exec line steers the process
    # venv console script: the interpreter is this bin dir's own python
    sib = rp.parent / "python"
    if (rp.parent.parent / "pyvenv.cfg").is_file() and sib.is_file():
        return [str(sib)]
    return []


def launcher_candidates(h, ck):
    """Every entry point that can start Hermes production code (ordered)."""
    raw = []
    raw += sorted((ck / ".hermes" / "bin").glob("*"))               # boot launchers (hermes, hermes-acp)
    raw += sorted((h / "bin").glob("hermes*"))
    raw += sorted((h / "installs").glob("*/environments/*/venv/bin/hermes*"))
    for name in ("hermes", "hermes-acp", "hermes-agent"):
        raw += [Path(d) / name for d in os.environ.get("PATH", "").split(os.pathsep) if d]
        raw += [Path.home() / ".local" / "bin" / name]
    out, seen = [], set()
    for p in raw:
        try:
            if not p.is_file() or not os.access(p, os.X_OK):
                continue
            key = str(p.resolve())
        except OSError:
            continue
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def live_gateway_interpreters():
    """(pid, exe) of running gateway processes: systemd's MainPID first, then a
    /proc scan (unit names vary; the scan is the ground truth when systemd says 0)."""
    found, pids = [], []
    for unit in GATEWAY_UNITS:
        for args in (["systemctl", "--user", "show", "-p", "MainPID", "--value", unit],
                     ["systemctl", "show", "-p", "MainPID", "--value", unit]):
            try:
                r = subprocess.run(args, capture_output=True, text=True, timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                continue
            pid = (r.stdout or "").strip()
            if r.returncode == 0 and pid.isdigit() and int(pid) > 0:
                pids.append(int(pid))
            break
    proc = Path("/proc")
    if proc.is_dir():
        for d in sorted(proc.iterdir()):
            if not d.name.isdigit():
                continue
            try:
                argv = Path(d / "cmdline").read_bytes().split(b"\0")
            except OSError:
                continue
            words = [a.decode("utf-8", "replace") for a in argv if a]
            if "gateway" in words and any(w.endswith("run") for w in words) \
                    and any("hermes" in w for w in words):
                pids.append(int(d.name))
    for pid in dict.fromkeys(pids):
        try:
            exe = os.readlink(str(proc / str(pid) / "exe"))
        except OSError:
            continue
        exe = exe.replace(" (deleted)", "")
        if _is_python(exe):
            found.append((pid, str(Path(exe))))
    return found


def discover_interpreters(h, ck, live=True):
    """{realpath: {"exe", "classes": set, "sources": [...]}} for every interpreter
    that can run Hermes production code. Resolved from entry points, not shapes."""
    found = {}

    def add(exe, cls, source):
        """Key on the interpreter's BIN DIR, not the file: a venv's bin/python is a
        symlink to its base interpreter, and resolving symlinks would collapse every
        PM-install venv onto the managed interpreter it was built from — writing one
        .pth to the base and none to the venv that actually runs the bridge."""
        try:
            p = Path(exe)
            if not p.is_file() or not os.access(p, os.X_OK):
                return
            key = str(p.parent)
        except OSError:
            return
        e = found.setdefault(key, {"exe": key, "exes": set(), "classes": set(), "sources": []})
        e["exes"].add(p.name)
        e["classes"].add(cls)
        if source not in e["sources"]:
            e["sources"].append(source)

    for lp in launcher_candidates(h, ck):
        s = str(lp)
        cls = ("gateway" if str(lp) == str(ck / ".hermes" / "bin" / "hermes") or "/.hermes/bin/" in s else
               "bridge" if "/installs/" in s and "/venv/bin/" in s else
               "tooling" if "/.venv/bin/" in s or "/venv/bin/" in s else "cli")
        for exe in resolve_launcher(lp):
            add(exe, cls, "launcher %s" % lp)
    if live:
        for pid, exe in live_gateway_interpreters():
            add(exe, "gateway", "live gateway pid %d" % pid)
    for py in sorted((h / "tools").glob("python-*/bin/python*")):
        if PY_BASENAME.match(py.name):
            add(py, "managed", "managed interpreter sweep")
    for v in (".venv", "venv"):
        for py in sorted((ck / v / "bin").glob("python*")):
            if PY_BASENAME.match(py.name):
                add(py, "tooling", "%s tooling venv" % v)
    for py in sorted((h / "installs").glob("*/environments/*/venv/bin/python*")):
        if PY_BASENAME.match(py.name):
            add(py, "bridge", "PM install environment venv")
    for e in found.values():
        # one representative per bin dir: python3 > python > python3.x > shortest name
        pref = {"python3": 0, "python": 1}
        name = sorted(e.pop("exes"), key=lambda n: (pref.get(n, 2), len(n), n))[0]
        e["exe"] = str(Path(e["exe"]) / name)
        e["classes"] = sorted(e["classes"])
        e["class"] = next(c for c in CLASS_PRIORITY if c in e["classes"])
        e["required"] = bool(set(e["classes"]) & set(REQUIRED_CLASSES))
    return found


def probe_interpreter(exe, timeout):
    """site dirs of an interpreter, asked of the interpreter itself (``-I`` first:
    that is how the boot launcher runs it, and it hides the caller's PYTHONPATH)."""
    err = ""
    for flags in (["-I"], []):
        try:
            r = subprocess.run([exe, *flags, "-c", PROBE], capture_output=True, text=True, timeout=timeout)
        except (OSError, subprocess.TimeoutExpired) as exc:
            err = "%s: %s" % (type(exc).__name__, exc)
            continue
        if r.returncode == 0 and (r.stdout or "").strip():
            try:
                return json.loads(r.stdout.strip().splitlines()[-1]), None
            except ValueError as exc:
                err = "probe unparseable: %s" % exc
                continue
        err = (r.stderr or "").strip()[-400:] or "exit %d" % r.returncode
    return None, err


def verify_interpreter(exe, timeout):
    """Load the seam in the target interpreter and report what it would serve."""
    out = {}
    for label, flags in (("-I", ["-I"]), ("plain", [])):
        try:
            r = subprocess.run([exe, *flags, "-c", VERIFY], capture_output=True, text=True, timeout=timeout)
        except (OSError, subprocess.TimeoutExpired) as exc:
            out[label] = {"error": "%s: %s" % (type(exc).__name__, exc)}
            continue
        try:
            out[label] = json.loads((r.stdout or "").strip().splitlines()[-1])
        except (ValueError, IndexError):
            out[label] = {"error": ((r.stderr or "").strip()[-300:] or "no probe output (exit %d)" % r.returncode)}
    return out


def site_dirs(info):
    out = []
    for d in [info.get("purelib"), info.get("platlib")] + list(info.get("site") or []):
        if not d:
            continue
        p = Path(d)
        if str(p) in out:
            continue
        try:
            p.mkdir(parents=True, exist_ok=True)
        except OSError:
            continue
        if p.is_dir():
            out.append(str(p))
    return out


def inspect_all(h, timeout, live=True, production_only=False, do_verify=True):
    """Per-interpreter verdict. Never writes anything except mkdir of site dirs."""
    bundle = bundle_dir(h)
    rows = []
    for key, e in sorted(discover_interpreters(h, ck=checkout_root(h), live=live).items()):
        if production_only and not e["required"]:
            continue
        exe = e["exe"]
        row = {"interpreter": exe, "class": e["class"], "classes": sorted(e["classes"]),
               "required": e["required"], "sources": e["sources"], "pth": [], "site_dirs": [],
               "verdict": "unprobeable", "probe_error": None, "verify": None}
        info, err = probe_interpreter(exe, timeout)
        if info is None:
            row["verdict"] = "missing" if e["required"] else "gone"
            row["probe_error"] = err
            rows.append(row)
            continue
        row["version"] = info.get("version")
        row["site_dirs"] = site_dirs(info)
        row["pth"] = [str(Path(d) / PTH_NAME) for d in row["site_dirs"]
                      if (Path(d) / PTH_NAME).is_file()]
        if not row["pth"]:
            row["verdict"] = "missing"
            rows.append(row)
            continue
        if not bundle.is_dir():
            row["verdict"] = "bundle-absent"
            rows.append(row)
            continue
        if not do_verify:
            row["verdict"] = "pth-present"
            rows.append(row)
            continue
        v = verify_interpreter(exe, timeout)
        row["verify"] = v
        root = str(bundle / "bundle" / "shimroot") + os.sep
        ck_root = str(manifest_checkout(bundle) or checkout_root(h)) + os.sep
        ok = []
        for label, res in v.items():
            spec = res.get("served_spec") or {}
            ok.append(bool(res.get("finder")) and res.get("error") is None
                      and spec.get("loader") == "_ShimLoader"
                      and str(spec.get("shim_source") or "").startswith(root)
                      and str(spec.get("stock_filename") or "").startswith(ck_root))
        row["verdict"] = "ok" if all(ok) else "broken"
        if not row["pth"] and row["verdict"] == "ok":
            row["verdict"] = "pth-mystery"  # served with no .pth: some other seam is in play
        rows.append(row)
    return rows


def problems(rows):
    """What a REQUIRED interpreter must never be, plus anything broken anywhere."""
    out = []
    for r in rows:
        if r["verdict"] in ("ok", "gone"):
            continue
        where = ("no %s in %s" % (PTH_NAME, ", ".join(r["site_dirs"]) or "no site dir found")
                 if r["verdict"] == "missing" else (r["probe_error"] or json.dumps(r.get("verify") or {})[:300]))
        if r["required"] and r["verdict"] in ("missing", "broken", "unprobeable", "bundle-absent",
                                              "pth-present", "pth-mystery", "unwritable"):
            out.append("%s interpreter %s: seam %s (%s)" % (r["class"], r["interpreter"], r["verdict"], where))
        elif r["verdict"] in ("broken", "pth-mystery", "unwritable"):
            out.append("%s interpreter %s: seam %s — optional class (%s)"
                       % (r["class"], r["interpreter"], r["verdict"], where))
    return out


# ------------------------------------------------------------------ writing --
def pth_text(h):
    return "%s\nimport fleet_shims_bootstrap\n" % bundle_dir(h)


def write_pths(h, rows):
    """Place/refresh the .pth in every discovered interpreter's site-packages."""
    out = []
    for r in rows:
        want = pth_text(h)
        for d in r["site_dirs"]:
            p = Path(d) / PTH_NAME
            had = p.is_file()
            if had and p.read_text(encoding="utf-8", errors="replace") == want:
                continue
            try:
                p.write_text(want, encoding="utf-8")
            except OSError as exc:
                r["verdict"] = "unwritable"
                r["probe_error"] = str(exc)
                continue
            out.append("%s (%s)" % (p, "rewritten" if had else "written"))
    return out


# Runs IN THE MANAGED INTERPRETER, against the checkout's own package manager (pm).
SETTLE = r"""
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
want = sys.argv[2]
from pm import paths, store as S
from pm.lock import Facts
store = S.Store(paths.store_root())
with store.install_lock():
    facts = Facts(store.root / "facts.json")
    fact = facts.get("python") or {}
    entry = store.entry(fact["entry"]) if fact.get("entry") else None
    if entry is None or not entry.is_dir() or not fact.get("digest"):
        out = "no-recorded-python"
    elif S.digest_matches(entry, fact["digest"]):
        out = "current"
    else:
        # Is our own file the ONLY difference? Hash the tree as if it were not there.
        ours = {p for p in entry.glob("lib/python*/site-packages/fleet_core_shims.pth")
                if not p.is_symlink() and p.read_text(encoding="utf-8", errors="replace") == want}
        stock = S._is_os_metadata
        S._is_os_metadata = lambda p: p in ours or stock(p)
        try:
            only_ours = S.tree_digest(entry) == fact["digest"]
        finally:
            S._is_os_metadata = stock
        if ours and only_ours:
            # record() writes the row it is given, so carry the row's own env and identity over unchanged.
            facts.record("python", fact["version"], fact["entry"], facts.env_for("python", store.root), store.root,
                         target=fact.get("target"), artifacts=fact.get("artifacts"), digest=S.tree_digest(entry))
            row = Facts(facts.path).get("python") or {}
            out = "settled" if S.digest_matches(entry, row.get("digest")) else "record did not take"
        else:
            out = "foreign-drift"
print(json.dumps({"entry": str(entry), "result": out}))
"""


def settle_store_digest(h, timeout):
    """Make pm's recorded digest of the managed Python cover our .pth (t_4645e54d).

    pm hashes that tree on every explicit sync (``hermes update``, ``hermes pm install``, and the first
    launch of any OTHER Hermes home that borrows this checkout). Our .pth made the hash differ, so each
    of those re-extracted the SHARED interpreter under the running gateway and dropped the seam until
    the heal cron put it back (2026-12-28 15:25:41 -> 15:32:21). Any other difference is left alone:
    that is real damage, and pm's own repair is the right answer to it.

    Returns (result, detail). Never affects an exit code: a gateway start must not depend on it."""
    ck = checkout_root(h)
    if not (ck / "pm" / "store.py").is_file():
        return "no-pm", ""
    exe = next(iter(resolve_launcher(ck / ".hermes" / "bin" / "hermes")), None)
    if exe is None:
        return "error", "boot launcher names no interpreter"
    env = dict(os.environ, HERMES_HOME=str(h))
    for var in ("PYTHONPATH", "PYTHONHOME"):
        env.pop(var, None)
    try:
        r = subprocess.run([exe, "-I", "-B", "-c", SETTLE, str(ck), pth_text(h)],
                           capture_output=True, text=True, timeout=timeout, env=env)
        got = json.loads((r.stdout or "").strip().splitlines()[-1])
        return got["result"], got["entry"]
    except (OSError, subprocess.TimeoutExpired) as exc:
        return "error", "%s: %s" % (type(exc).__name__, exc)
    except (ValueError, IndexError, KeyError):
        return "error", (r.stderr or "").strip()[-300:] or "exit %d, no output" % r.returncode


def report_settle(h, timeout, quiet=False):
    result, detail = settle_store_digest(h, timeout)
    if result == "settled":
        print("store digest: settled for our .pth in %s" % detail)
    elif result not in ("current", "no-pm", "no-recorded-python"):
        print("WARNING: managed Python store digest %s (%s): the next hermes update or pm sync re-extracts it"
              % (result, detail))
    elif not quiet:
        print("store digest:", result)
    return result


def legacy_site_dirs(h):
    """Every interpreter shape any past installer version ever wrote to, so --undo
    and the stale-copy check cover leftovers (a .pth in a retired interpreter is
    harmless, but a stale bundle path in one is a live bug)."""
    ck = checkout_root(h)
    cands = []
    cands += glob.glob(str(h / "tools" / "python-*" / "lib" / "python*" / "site-packages"))
    for v in (".venv", "venv"):
        cands += glob.glob(str(ck / v / "lib" / "python*" / "site-packages"))
    cands += glob.glob(str(h / "installs" / "*" / "environments" / "*" / "venv" / "lib" / "python*" / "site-packages"))
    return [Path(c) for c in sorted(set(cands)) if Path(c).is_dir()]


def remove_pths(h, rows):
    removed = []
    dirs = {d for r in rows for d in r["site_dirs"]} | {str(d) for d in legacy_site_dirs(h)}
    for d in sorted(dirs):
        p = Path(d) / PTH_NAME
        if p.is_file():
            try:
                p.unlink()
                removed.append(str(p))
            except OSError:
                continue
    return removed


def install_anchor(h):
    """Snapshot this installer to local disk (~/.hermes/fleet-shims/install.py) for
    the gateway ExecStartPre hook: the kit may live on a network mount and a stalled
    mount must never hold a gateway start hostage. Refreshed by every full install."""
    src = Path(__file__).resolve()
    dst_dir = h / ANCHOR_NAME
    dst = dst_dir / "install.py"
    try:
        dst_dir.mkdir(parents=True, exist_ok=True)
        data = src.read_bytes()
        tmp = dst.with_suffix(".tmp%d" % os.getpid())
        tmp.write_bytes(data)
        tmp.replace(dst)
        os.chmod(dst, 0o755)
    except OSError as exc:
        return "anchor copy FAILED (%s)" % exc
    return "anchor snapshot %s (ExecStartPre: /usr/bin/python3 %s --check --fix --production-only)" % (dst, dst)


# -------------------------------------------------------------- config bits --
def enable_plugin(h):
    """Add fleet-core-shims to plugins.enabled in the shared config.

    TEXT surgery, not a YAML roundtrip: the shared config is fleet-critical and
    carries comments a safe_dump would silently destroy. Idempotent.
    """
    cfg = h / "config.yaml"
    if not cfg.is_file():
        return "no config at %s (skipped)" % cfg
    text = cfg.read_text(encoding="utf-8")
    if PLUGIN_ID in text:
        return f"already present in {cfg}"
    lines = text.splitlines(keepends=True)
    insert_at = None
    i = 0
    while i < len(lines):
        if lines[i].rstrip("\n") == "plugins:":
            j = i + 1
            while j < len(lines) and (lines[j].startswith("  ") or lines[j].strip() == ""):
                if lines[j].rstrip("\n") == "  enabled:":
                    k = j + 1
                    while k < len(lines) and lines[k].startswith("    - "):
                        k += 1
                    insert_at = k
                    break
                j += 1
            if insert_at is not None:
                break
        i += 1
    entry = "    - " + PLUGIN_ID + "\n"
    if insert_at is not None:
        lines.insert(insert_at, entry)
    elif lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    if insert_at is None:
        lines.extend(["plugins:\n", "  enabled:\n", entry])
    backup = cfg.with_suffix(".yaml.bak-pre-fleet-shims")
    if not backup.exists():
        backup.write_text(text, encoding="utf-8")
    cfg.write_text("".join(lines), encoding="utf-8")
    return f"enabled in {cfg} (backup: {backup.name})"


def apply_overlays(h):
    """Copy fleet locale overlay keys to every profile home (supported i18n seam)."""
    src = bundle_dir(h) / "overlay-locales"
    if not src.is_dir():
        return "no overlay-locales in bundle"
    homes = [h] + [p for p in sorted((h / "profiles").glob("*/config.yaml"))]
    applied = []
    for hh in homes:
        base = hh if hh.is_dir() else hh.parent
        for lang in sorted(src.glob("*.yaml")):
            dst = base / "locales" / lang.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(lang.read_bytes())
            applied.append(str(dst))
    return f"{len(applied)} overlay file(s) written"


# ----------------------------------------------------------------- reporting --
def render(rows, h):
    lines = ["home=%s bundle=%s (%s)" % (h, bundle_dir(h), "present" if bundle_dir(h).is_dir() else "ABSENT")]
    for r in rows:
        mark = {"ok": "OK      ", "missing": "MISSING ", "broken": "BROKEN  ", "gone": "gone    ",
                "unprobeable": "?"}.get(r["verdict"], r["verdict"].ljust(8))
        lines.append("  %s %-8s %s  [%s]" % (mark, r["class"], r["interpreter"], ", ".join(r["sources"][:2])))
        if r["verdict"] not in ("ok", "gone") and r.get("probe_error"):
            lines.append("           %s" % r["probe_error"])
        if r["verdict"] == "broken":
            for label, res in (r.get("verify") or {}).items():
                lines.append("           %s: %s" % (label, json.dumps(res)[:300]))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="install the fleet-core-shims interpreter seam")
    ap.add_argument("--undo", action="store_true", help="remove .pth files (from discovered + all legacy shapes)")
    ap.add_argument("--status", action="store_true", help="per-interpreter verdict, no verification runs")
    ap.add_argument("--check", action="store_true", help="audit only: exit 3 when a REQUIRED interpreter lacks a verified seam")
    ap.add_argument("--fix", action="store_true", help="with --check: write missing .pth files first (pth placement only)")
    ap.add_argument("--production-only", action="store_true", help="restrict to launcher/live-gateway interpreters")
    ap.add_argument("--settle-store", action="store_true",
                    help="only make pm's recorded digest of the managed Python cover our .pth; exit 3 if it cannot")
    ap.add_argument("--no-verify", action="store_true", help="do not run the target interpreters")
    ap.add_argument("--no-kill-switch", dest="kill_switch", action="store_false",
                    help="do NOT report the live gateway's own interpreter (/proc scan)")
    ap.add_argument("--skip-live", action="store_true", help="no /proc or systemctl probe (tests, offline)")
    ap.add_argument("--home", default=None, help="fleet home (default ~/.hermes; env FLEET_SHIMS_HERMES_HOME)")
    ap.add_argument("--timeout", type=float, default=25.0)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--quiet", action="store_true", help="print only changes and problems (ExecStartPre)")
    a = ap.parse_args()

    h = Path(a.home).expanduser() if a.home else home()
    os.environ.pop("FLEET_SHIMS_HERMES_HOME", None)  # the resolved home is now authoritative for children
    live = not a.skip_live
    verify = not a.no_verify

    if a.status:
        rows = inspect_all(h, a.timeout, live=live, do_verify=False)
        print(json.dumps({"home": str(h), "bundle": str(bundle_dir(h)),
                          "bundle_present": bundle_dir(h).is_dir(),
                          "pths": sorted(p for r in rows for p in r["pth"]),
                          "interpreters": rows}, indent=1))
        return 0

    if a.settle_store:
        return 0 if report_settle(h, max(a.timeout, 60), a.quiet) in (
            "current", "settled", "no-pm", "no-recorded-python") else 3

    if a.undo:
        rows = inspect_all(h, a.timeout, live=live, production_only=a.production_only, do_verify=False)
        print("removed pth:", json.dumps(remove_pths(h, rows), indent=1))
        return 0

    if a.check:
        rows = inspect_all(h, a.timeout, live=live, production_only=a.production_only, do_verify=verify)
        changed = write_pths(h, rows) if a.fix else []
        if a.fix and changed:
            rows = inspect_all(h, a.timeout, live=live, production_only=a.production_only, do_verify=verify)
        if a.fix and not a.json:
            report_settle(h, a.timeout, quiet=a.quiet)
        probs = problems(rows)
        if a.json:
            print(json.dumps({"home": str(h), "changed": changed, "problems": probs,
                              "interpreters": rows}, indent=1))
        elif not a.quiet or changed or probs:
            print(render(rows, h))
            if changed:
                print("anchored:", "; ".join(changed))
            for p in probs:
                print("PROBLEM:", p)
            if not probs:
                print("seam verified in every required interpreter (exit 0)")
        if not bundle_dir(h).is_dir():
            print("PROBLEM: bundle absent at %s (run fleet/shim/build_bundle.py)" % bundle_dir(h))
            return 2
        return 3 if probs else 0

    rows = inspect_all(h, a.timeout, live=live, do_verify=verify)
    print(render(rows, h))
    changed = write_pths(h, rows)
    if changed:
        print("pth:", json.dumps(changed, indent=1))
    report_settle(h, a.timeout)
    print("plugin:", enable_plugin(h))
    print("overlays:", apply_overlays(h))
    print("anchor:", install_anchor(h))
    rows = inspect_all(h, a.timeout, live=live, do_verify=verify)
    print(render(rows, h))
    probs = problems(rows)
    for p in probs:
        print("PROBLEM:", p)
    return 3 if probs else 0


if __name__ == "__main__":
    sys.exit(main())
