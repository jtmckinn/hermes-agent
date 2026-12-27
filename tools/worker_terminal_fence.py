"""Durable terminal-child loss fence for managed-worker incarnations.

A managed worker binds one machine-root record before it can run tools. Terminal
spawns publish exact kernel identity into that record. Owner and dispatcher loss
paths atomically move the record from ``active`` to ``fencing`` before taking a
snapshot, so a late registration is rejected and must be reaped by its caller.
The record disappears only after a durable clean-release or completed-fence
receipt exists.

Linux identities are exact ``(pid, /proc start ticks, boot id, SC_CLK_TCK)``
values. Missing identity never grants signal authority. Background/adopted and
handed-off jobs survive only after their process checkpoint/ownership update has
committed and the fence entry has been marked durable.
"""

from __future__ import annotations

import json
import logging
import os
import re
import signal
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

logger = logging.getLogger(__name__)

FENCE_DIRNAME = "worker-terminal-fence"
FENCE_LOG_FILENAME = "fence-log.jsonl"
FENCE_VERSION = 2
_TERM_GRACE_SECONDS = 2.0
_KILL_GRACE_SECONDS = 1.0
_FENCE_LOG_MAX_BYTES = 2_000_000
_FENCE_LOG_KEEP_LINES = 200
_OWNED_SCOPE_RE = re.compile(r"^hermes-(?:fg|worker)-[A-Za-z0-9_.:@-]+\.scope$")

# One incarnation is bound per managed-worker process. The thread lock protects
# this interpreter's pointer; every file mutation also takes the incarnation's
# inter-process lock.
_state: Optional[dict[str, Any]] = None
_lock = threading.Lock()


def is_supported_platform() -> bool:
    """Whether this build can enforce the complete terminal-child fence.

    The v2 identity and process-group implementation is Linux-specific. Other
    platforms keep their pre-existing owner-death containment and must not opt
    into a protocol whose loss settlement they cannot enforce.
    """
    return sys.platform.startswith("linux")


def exec_barrier_required() -> bool:
    """True only inside a bound managed worker on a supported platform."""
    with _lock:
        return is_supported_platform() and _state is not None


def prepare_exec_barrier() -> Optional[tuple[int, int]]:
    """Return a private ``(read_fd, write_fd)`` child-exec barrier when fenced.

    The child inherits only ``read_fd`` and blocks before executing the command.
    If the worker dies before durable registration, the non-inherited write end
    closes and the child exits on EOF instead of running untracked.
    """
    if not exec_barrier_required():
        return None
    read_fd, write_fd = os.pipe()
    os.set_inheritable(read_fd, True)
    os.set_inheritable(write_fd, False)
    return read_fd, write_fd


def barrier_argv(argv: list[str], barrier: Optional[tuple[int, int]]) -> list[str]:
    """Wrap *argv* so it executes only after :func:`release_exec_barrier`."""
    if barrier is None:
        return list(argv)
    read_fd, _write_fd = barrier
    if not argv or read_fd < 0:
        raise ValueError("invalid worker terminal exec barrier")
    gate = f'if IFS= read -r -N 1 <&{read_fd}; then exec "$@"; else exit 125; fi'
    return ["/bin/bash", "-c", gate, "hermes-terminal-fence", *argv]


def release_exec_barrier(barrier: Optional[tuple[int, int]]) -> bool:
    """Publish the one-byte execution commit and close both parent descriptors."""
    if barrier is None:
        return True
    read_fd, write_fd = barrier
    ok = True
    try:
        os.close(read_fd)
    except OSError:
        pass
    try:
        ok = os.write(write_fd, b"1") == 1
    except OSError:
        ok = False
    finally:
        try:
            os.close(write_fd)
        except OSError:
            pass
    return ok


def abort_exec_barrier(barrier: Optional[tuple[int, int]]) -> None:
    """Close a barrier without a commit; the blocked child observes EOF and exits."""
    if barrier is None:
        return
    for fd in barrier:
        try:
            os.close(fd)
        except OSError:
            pass


def _fence_dir() -> Path:
    from hermes_constants import get_default_hermes_root  # health: allow PLC0415 -- lazy import: fence loads from minimal spawn-path contexts; keeps the hermes_constants graph off module import

    return Path(get_default_hermes_root()) / FENCE_DIRNAME


def _ensure_root() -> Path:
    root = _fence_dir()
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    if os.name == "posix":
        os.chmod(root, 0o700)
    return root


def _live_boot_id() -> Optional[str]:
    try:
        from hermes_cli.process_identity import _live_boot_id as boot  # health: allow PLC0415 -- lazy import: hermes_cli pulls the gateway graph at import time; top-level import would cycle into terminal_backends

        return boot()
    except Exception:  # health: allow BLE001 -- fail-closed identity probe: an unreadable boot_id must not crash callers; the fence refuses to signal on missing identity
        return None


def _clock_ticks_per_second() -> Optional[int]:
    try:
        value = int(os.sysconf("SC_CLK_TCK"))
    except (AttributeError, OSError, TypeError, ValueError):
        return None
    return value if value > 0 else None


def _start_ticks(pid: int) -> Optional[int]:
    try:
        from gateway.status import get_process_start_time  # health: allow PLC0415 -- lazy import: gateway.status pulls heavy deps; kept off the fence module import

        value = get_process_start_time(pid)
        return int(value) if value is not None else None
    except Exception:  # health: allow BLE001 -- fail-closed identity probe: unreadable start time means unknown identity, which the fence treats as un-fenceable
        return None


def _ticks_match(live: Optional[int], recorded: Optional[int]) -> bool:
    """Kernel start ticks are incarnation identifiers, not approximate times."""
    return live is not None and recorded is not None and int(live) == int(recorded)


def _pid_alive(pid: int) -> bool:
    """Liveness that treats a zombie as gone: it can no longer mutate anything."""
    if not pid or pid <= 0:
        return False
    try:
        import psutil  # health: allow PLC0415 -- optional dependency, lazy to avoid startup cost

        proc = psutil.Process(pid)
        return proc.status() != psutil.STATUS_ZOMBIE
    except ImportError:
        pass
    except Exception:  # health: allow BLE001 -- liveness probe: any psutil error means the pid is not verifiably alive; absence is the safe answer
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _identity(pid: int) -> Optional[dict[str, Any]]:
    ticks = _start_ticks(pid)
    boot_id = _live_boot_id()
    clock_ticks = _clock_ticks_per_second()
    if ticks is None:
        return None
    if sys.platform.startswith("linux") and (not boot_id or clock_ticks is None):
        return None
    return {
        "pid": int(pid),
        "start_ticks": int(ticks),
        "boot_id": boot_id or "",
        "clock_ticks_per_second": clock_ticks,
    }


def _identity_matches(identity: dict[str, Any], *, require_alive: bool = True) -> bool:
    try:
        pid = int(identity["pid"])
        ticks = int(identity["start_ticks"])
    except (KeyError, TypeError, ValueError):
        return False
    if require_alive and not _pid_alive(pid):
        return False
    if not _ticks_match(_start_ticks(pid), ticks):
        return False
    if sys.platform.startswith("linux"):
        live_boot = _live_boot_id()
        live_clock = _clock_ticks_per_second()
        return bool(
            live_boot
            and identity.get("boot_id") == live_boot
            and live_clock is not None
            and identity.get("clock_ticks_per_second") == live_clock
        )
    return True


def _active_path(pid: int, start_ticks: int) -> Path:
    return _fence_dir() / f"{int(pid)}-{int(start_ticks)}.json"


def _receipt_path(pid: int, start_ticks: int) -> Path:
    return _fence_dir() / "receipts" / f"{int(pid)}-{int(start_ticks)}.json"


def _lock_path(pid: int, start_ticks: int) -> Path:
    return _fence_dir() / ".locks" / f"{int(pid)}-{int(start_ticks)}.lock"


def _atomic_write(path: Path, data: dict[str, Any]) -> None:
    from utils import atomic_json_write  # health: allow PLC0415 -- lazy import: keeps the fence module importable without the full utils graph on the spawn path

    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if os.name == "posix":
        os.chmod(path.parent, 0o700)
    atomic_json_write(path, data, mode=0o600, fsync_dir=True)


@contextmanager
def _file_lock(path: Path) -> Iterator[None]:
    """Cross-process lock with a private lock inode."""
    from hermes_cli.active_sessions import _FileLock  # health: allow PLC0415 -- lazy import: hermes_cli.active_sessions imports gateway state helpers; top-level import cycles back into this module

    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if os.name == "posix":
        os.chmod(path.parent, 0o700)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT, 0o600)
    os.close(fd)
    if os.name == "posix":
        os.chmod(path, 0o600)
    with _FileLock(path):
        yield


def _load_object(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("record is not an object")
    return data


def _state_paths() -> Optional[tuple[Path, Path, Path]]:
    if _state is None:
        return None
    identity = _state["identity"]
    return (
        Path(_state["path"]),
        _receipt_path(identity["pid"], identity["start_ticks"]),
        _lock_path(identity["pid"], identity["start_ticks"]),
    )


# ---------------------------------------------------------------------------
# Worker side
# ---------------------------------------------------------------------------


def bind_worker_fence(
    scope: dict[str, Any], *, home: str = "", task_id: str = "", run_id: Any = "",
) -> Optional[dict[str, Any]]:
    """Durably bind this worker before it can run a terminal tool.

    Returns the exact identity persisted in the record, or ``None``. The managed
    worker treats ``None`` as a bootstrap failure; continuing unfenced is unsafe.
    """
    global _state
    if not is_supported_platform():
        return None
    identity = _identity(os.getpid())
    if identity is None:
        return None
    try:
        _ensure_root()
        path = _active_path(identity["pid"], identity["start_ticks"])
        receipt = _receipt_path(identity["pid"], identity["start_ticks"])
        lock_path = _lock_path(identity["pid"], identity["start_ticks"])
        data: dict[str, Any] = {
            "version": FENCE_VERSION,
            "state": "active",
            "worker_pid": identity["pid"],
            "worker_start_ticks": identity["start_ticks"],
            "boot_id": identity["boot_id"],
            "clock_ticks_per_second": identity["clock_ticks_per_second"],
            "profile_home": home or os.environ.get("HERMES_HOME", ""),
            "session_id": scope.get("session_id", ""),
            "execution_id": scope.get("execution_id", ""),
            "task_id": task_id or os.environ.get("HERMES_KANBAN_TASK", ""),
            "run_id": str(run_id or os.environ.get("HERMES_KANBAN_RUN_ID", "")),
            "bound_at": time.time(),
            "entries": {},
        }
        with _lock, _file_lock(lock_path):
            receipt.unlink(missing_ok=True)
            _atomic_write(path, data)
            _state = {"path": path, "identity": identity}
        return dict(identity)
    except Exception:
        logger.warning("worker terminal fence: bind failed", exc_info=True)
        return None


def bound_worker_identity() -> Optional[dict[str, Any]]:
    with _lock:
        return dict(_state["identity"]) if _state is not None else None


def _mutate_active(mutator) -> bool:
    """Apply one worker mutation only while the durable state is ``active``."""
    with _lock:
        paths = _state_paths()
        if paths is None:
            return True  # ordinary non-managed terminal consumer: no fence applies
        active, _receipt, lock_path = paths
        try:
            with _file_lock(lock_path):
                data = _load_object(active)
                if data.get("state") != "active":
                    return False
                changed = mutator(data)
                if changed is False:
                    return False
                _atomic_write(active, data)
                return True
        except (OSError, ValueError, json.JSONDecodeError):
            logger.warning("worker terminal fence: active-state mutation failed", exc_info=True)
            return False


def register_terminal(
    pid: Optional[int], *, kind: str = "foreground", pgid: Optional[int] = None,
    start_ticks: Optional[int] = None, systemd_unit: str = "",
    persist_on_release: bool = False, durable: bool = False,
    command: str = "", proc_id: str = "",
) -> bool:
    """Publish a just-spawned child as pending.

    ``kind`` is recorded for the later commit, but never grants survival by
    itself. ``durable`` is retained only for source compatibility and ignored:
    :func:`mark_background` is the commit barrier after ``processes.json``.
    The command is intentionally not persisted.
    """
    del durable, command
    if not pid:
        return False if _state is not None else True
    child_identity = _identity(int(pid))
    if child_identity is None:
        return False if _state is not None else True
    if start_ticks is not None and not _ticks_match(child_identity["start_ticks"], start_ticks):
        return False
    group = int(pgid if pgid is not None else pid)
    # The managed local paths create a new session whose leader is the child.
    # A different PGID has no separately captured leader witness, so it cannot
    # be granted group-signal authority.
    if _state is not None and group != int(pid):
        return False
    unit = str(systemd_unit or "")

    def add(data: dict[str, Any]) -> bool:
        data.setdefault("entries", {})[str(int(pid))] = {
            **child_identity,
            "pgid": group,
            "kind": str(kind or "foreground"),
            "systemd_unit": unit,
            "scope_owned": bool(unit and _OWNED_SCOPE_RE.fullmatch(unit)),
            "persist_on_release": bool(persist_on_release),
            "handed_off": False,
            "durable": False,
            "proc_id": str(proc_id or ""),
            "registered_at": time.time(),
        }
        return True

    return _mutate_active(add)


def unregister_terminal(pid: Optional[int]) -> bool:
    if not pid:
        return False if _state is not None else True

    def remove(data: dict[str, Any]) -> bool:
        data.setdefault("entries", {}).pop(str(int(pid)), None)
        return True

    return _mutate_active(remove)


def mark_background(
    pid: Optional[int], *, persist_on_release: bool = False, proc_id: str = "",
) -> bool:
    """Commit checkpointed ownership and make an entry preservable."""
    if not pid:
        return False if _state is not None else True

    def commit(data: dict[str, Any]) -> bool:
        entry = data.setdefault("entries", {}).get(str(int(pid)))
        if not isinstance(entry, dict):
            return False
        entry["kind"] = "background"
        entry["durable"] = True
        if persist_on_release:
            entry["persist_on_release"] = True
        if proc_id:
            entry["proc_id"] = str(proc_id)
        entry["checkpoint_committed_at"] = time.time()
        return True

    return _mutate_active(commit)


def mark_foreground(pid: Optional[int]) -> bool:
    if not pid:
        return False if _state is not None else True

    def rollback(data: dict[str, Any]) -> bool:
        entry = data.setdefault("entries", {}).get(str(int(pid)))
        if not isinstance(entry, dict):
            return False
        entry["kind"] = "foreground"
        entry["durable"] = False
        entry.pop("checkpoint_committed_at", None)
        return True

    return _mutate_active(rollback)


def mark_handed_off(pid: Optional[int]) -> bool:
    """Mark a handoff only after its new ownership was durably checkpointed."""
    if not pid:
        return False if _state is not None else True

    def commit(data: dict[str, Any]) -> bool:
        entry = data.setdefault("entries", {}).get(str(int(pid)))
        if not isinstance(entry, dict) or not entry.get("durable"):
            return False
        entry["handed_off"] = True
        entry["handoff_committed_at"] = time.time()
        return True

    return _mutate_active(commit)


def _preservable(entry: dict[str, Any]) -> bool:
    return bool(
        entry.get("durable")
        and (
            entry.get("kind") == "background"
            or entry.get("persist_on_release")
            or entry.get("handed_off")
        )
    )


def _preserved_record(entry: dict[str, Any], profile_home: str = "") -> dict[str, Any]:
    """What a receipt keeps about a surviving job: enough to prove later that a live process is
    still that job, and which jobs were asked to outlive the session. ``members`` is its process
    tree now, so a child stays provable after the job's own process has exited."""
    return {
        **{key: entry.get(key) for key in (
            "pid", "start_ticks", "boot_id", "clock_ticks_per_second", "pgid", "kind")},
        "proc_id": entry.get("proc_id", ""),
        "profile_home": str(profile_home or ""),  # whose process checkpoint names the command
        "systemd_unit": entry.get("systemd_unit", ""),
        "scope_owned": bool(entry.get("scope_owned")),
        "persist_on_release": bool(entry.get("persist_on_release")),
        "handed_off": bool(entry.get("handed_off")),
        "members": _job_members(entry),
    }


# Identity fields ``bind_worker_fence`` writes into the active record. The
# dispatcher's teardown event (``reclaimed_worker_session_terminated``,
# t_96759dd4) names the session from the *terminal receipt* only — the active
# file is unlinked at the same instant — so every terminal receipt writer must
# copy these fields verbatim or the event logs ``session_id=null`` (t_9967a377).
# Empty/absent values are omitted so a receipt from an old bind loads with
# exactly the keys its writer knew about.
_RECEIPT_IDENTITY_FIELDS = ("session_id", "execution_id", "task_id", "run_id", "profile_home")


def _carried_identity(data: dict[str, Any]) -> dict[str, Any]:
    """The session-identity fields an active fence record carries, for the terminal receipt."""
    return {key: data[key] for key in _RECEIPT_IDENTITY_FIELDS if data.get(key)}


def release_worker_fence() -> bool:
    """Write a durable clean-release receipt before removing active state."""
    global _state
    with _lock:
        paths = _state_paths()
        st = _state
        _state = None
    if paths is None or st is None:
        return True
    active, receipt, lock_path = paths
    identity = st["identity"]
    try:
        with _file_lock(lock_path):
            data = _load_object(active)
            if data.get("state") != "active":
                return False
            unsafe = [entry for entry in data.get("entries", {}).values() if not _preservable(entry)]
            if unsafe:
                return False
            terminal = {
                "version": FENCE_VERSION,
                "status": "clean_release",
                "worker_identity": identity,
                "released_at": time.time(),
                **_carried_identity(data),
                "preserved": [
                    _preserved_record(entry, data.get("profile_home", ""))
                    for entry in data.get("entries", {}).values()
                ],
            }
            _atomic_write(receipt, terminal)
            active.unlink()
            return True
    except FileNotFoundError:
        # Absence is clean only when the receipt survived.
        try:
            return _load_object(receipt).get("status") in {"clean_release", "fenced"}
        except Exception:  # health: allow BLE001 -- release is best-effort; the caller re-checks the fence file and audited outcome, never this call
            return False
    except Exception:
        logger.warning("worker terminal fence: clean release failed", exc_info=True)
        return False


# ---------------------------------------------------------------------------
# Owner / dispatcher side
# ---------------------------------------------------------------------------


def _parse_fingerprint_ticks(fingerprint: Any) -> Optional[int]:
    if fingerprint is None:
        return None
    text = str(fingerprint).strip()
    if not text or text == "unverified":
        return None
    try:
        return int(text.rsplit("|", 1)[-1])
    except (TypeError, ValueError):
        return None


def _target_identity(
    pid: int, birth: Any, fingerprint: Any, start_ticks: Any,
    boot_id: Optional[str], clock_ticks_per_second: Optional[int],
) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    ticks = start_ticks if start_ticks is not None else _parse_fingerprint_ticks(fingerprint)
    clock = clock_ticks_per_second
    if clock is None:
        clock = _clock_ticks_per_second()
    if ticks is None and birth is not None:
        try:
            # Legacy owner scopes carry monotonic seconds as a float. Integer
            # values are already raw ticks. Conversion uses the actual clock.
            ticks = int(birth) if isinstance(birth, int) else int(float(birth) * int(clock or 0))
        except (TypeError, ValueError):
            ticks = None
    if ticks is None:
        return None, "worker start ticks unavailable"
    if sys.platform.startswith("linux"):
        if not boot_id:
            return None, "worker boot identity unavailable"
        live_clock = _clock_ticks_per_second()
        if clock is None or live_clock is None or int(clock) != live_clock:
            return None, "worker clock-tick identity unavailable or mismatched"
    return ({
        "pid": int(pid),
        "start_ticks": int(ticks),
        "boot_id": boot_id or "",
        "clock_ticks_per_second": int(clock) if clock is not None else None,
    }, None)


def _stop_owned_scope(entry: dict[str, Any]) -> bool:
    unit = str(entry.get("systemd_unit") or "")
    if not unit:
        return True
    if not entry.get("scope_owned") or not _OWNED_SCOPE_RE.fullmatch(unit):
        return False
    try:
        from gateway.systemd_scope import _stop_systemd_unit, _systemd_unit_inactive  # health: allow PLC0415 -- lazy import: tools layer must not import the gateway package at module load (cycle)

        return bool(_stop_systemd_unit(unit) and _systemd_unit_inactive(unit))
    except Exception:
        logger.debug("worker terminal fence: owned scope stop failed for %s", unit, exc_info=True)
        return False


def _snapshot_descendants(pid: int) -> list[dict[str, Any]]:
    descendants: list[dict[str, Any]] = []
    try:
        import psutil  # health: allow PLC0415 -- optional dependency, lazy to avoid startup cost

        children = psutil.Process(pid).children(recursive=True)
    except Exception:  # health: allow BLE001 -- descendants vanish while snapshotted; a partial tree is safe, a crash is not
        return descendants
    for child in children:
        identity = _identity(child.pid)
        if identity is None:
            descendants.append({"pid": child.pid})
        else:
            descendants.append(identity)
    return descendants


def _signal_exact(identity: dict[str, Any], sig: int) -> bool:
    if not _identity_matches(identity):
        return False
    try:
        os.kill(int(identity["pid"]), sig)
        return True
    except OSError:
        return False


def _exact_alive(identity: dict[str, Any]) -> bool:
    try:
        pid = int(identity["pid"])
    except (KeyError, TypeError, ValueError):
        return False
    if not _pid_alive(pid):
        return False
    # An alive PID without complete identity is unresolved, not safely gone.
    return not identity.get("start_ticks") or _identity_matches(identity)


def _terminate_entry(entry: dict[str, Any]) -> str:
    """Fence one pending/foreground entry without ever signalling weak identity."""
    try:
        pid = int(entry.get("pid") or 0)
        pgid = int(entry.get("pgid") or 0)
    except (TypeError, ValueError):
        return "survivor"
    unit = str(entry.get("systemd_unit") or "")
    if not _pid_alive(pid):
        # Absence of the exact PID proves death: a recycled PID would read
        # alive and fall through to the identity check below, so this branch
        # can only mean "no process holds this PID". A uniquely-owned scope is
        # additionally stopped by name; with no scope there is nothing left to
        # signal and the entry must fence, or reclaim defers forever.
        if not unit:
            return "fenced"
        return "fenced" if _stop_owned_scope(entry) else "survivor"
    if not _identity_matches(entry):
        # Recycled or unreadable identity: zero signals. A uniquely-owned scope
        # may still be stopped because its name, not the PID, is the authority.
        return "fenced" if unit and _stop_owned_scope(entry) else "survivor"
    if pgid != pid or pgid <= 1 or (os.name != "nt" and pgid == os.getpgrp()):
        return "survivor"

    descendants = _snapshot_descendants(pid)

    def group_signal(sig: int) -> bool:
        # Revalidate the leader immediately before every group signal. A new
        # session's exact live leader uniquely identifies its process group.
        if os.name == "nt" or not _identity_matches(entry):
            return False
        try:
            os.killpg(pgid, sig)  # windows-footgun: ok — POSIX only
            return True
        except OSError:
            return False

    def signal_descendants(sig: int) -> None:
        for child in descendants:
            _signal_exact(child, sig)

    def any_alive() -> bool:
        return _exact_alive(entry) or any(_exact_alive(child) for child in descendants)

    if not group_signal(signal.SIGTERM):
        return "survivor"
    signal_descendants(signal.SIGTERM)
    deadline = time.monotonic() + _TERM_GRACE_SECONDS
    while any_alive() and time.monotonic() < deadline:
        time.sleep(0.1)
    if any_alive():
        group_signal(signal.SIGKILL)
        signal_descendants(signal.SIGKILL)
        deadline = time.monotonic() + _KILL_GRACE_SECONDS
        while any_alive() and time.monotonic() < deadline:
            time.sleep(0.1)
    scope_stopped = _stop_owned_scope(entry) if unit else True
    return "survivor" if any_alive() or not scope_stopped else "fenced"


def _job_members(job: dict[str, Any]) -> list[dict[str, Any]]:
    """Exact identities of everything below ``job``: its process tree plus its kernel session.

    Both are read only while the job's own process is provably the recorded one. Its pid is then
    its session id too (every managed job is started as a session leader), so a child that was
    reparented is still found; with the leader gone, that number proves nothing.
    """
    if not _identity_matches(job):
        return []
    leader = int(job["pid"])
    found = {child["pid"]: child for child in _snapshot_descendants(leader) if child.get("start_ticks")}
    try:
        import psutil  # health: allow PLC0415 -- optional dependency, lazy to avoid startup cost

        pids = psutil.pids()
    except ImportError:
        pids = []
    for pid in pids:
        if pid == leader or pid in found:
            continue
        try:
            if os.getsid(pid) != leader:
                continue
        except OSError:
            continue
        identity = _identity(pid)
        if identity is not None:
            found[pid] = identity
    # Still the same leader: the session number was this job's for the whole scan.
    return list(found.values()) if _identity_matches(job) else []


def _ignores_term(pid: int) -> bool:
    try:
        status = Path(f"/proc/{int(pid)}/status").read_text(encoding="utf-8", errors="replace")
        mask = int(re.search(r"^SigIgn:\s*([0-9a-f]+)", status, re.MULTILINE).group(1), 16)
    except (OSError, AttributeError, ValueError):
        return False
    return bool(mask >> (signal.SIGTERM - 1) & 1)


def job_alive(job: dict[str, Any]) -> bool:
    """Whether a preserved job, or a recorded member of it, is provably still running."""
    return _identity_matches(job) or any(_identity_matches(m) for m in job.get("members") or [])


def stop_preserved_job(job: dict[str, Any]) -> list[int]:
    """TERM, then KILL, one preserved job and its children; returns the pids still running.

    Only exact identities are signalled: the job, the members its receipt recorded, and what is
    found below it while it is still alive. A recycled pid is somebody else's and is left alone.
    """
    unit = str(job.get("systemd_unit") or "")
    targets: dict[int, dict[str, Any]] = {}

    def refresh() -> list[dict[str, Any]]:
        for identity in [job, *(job.get("members") or []), *_job_members(job)]:
            if _identity_matches(identity) and int(identity["pid"]) != os.getpid():
                targets[int(identity["pid"])] = identity
        return [identity for identity in targets.values() if _identity_matches(identity)]

    for sig, grace in ((signal.SIGTERM, _TERM_GRACE_SECONDS), (signal.SIGKILL, _KILL_GRACE_SECONDS)):
        # Parents first, and one that ignores TERM (the interactive shell every job runs in) is
        # killed at once: left alive, it would go on to the next command of its script when the
        # current one is terminated.
        for identity in refresh():
            _signal_exact(identity, signal.SIGKILL if _ignores_term(identity["pid"]) else sig)
        deadline = time.monotonic() + grace
        while (left := refresh()) and time.monotonic() < deadline:
            time.sleep(0.1)
        if not left:
            break
    if unit:
        _stop_owned_scope(job)
    return sorted(int(identity["pid"]) for identity in refresh())


def _audit(summary: dict[str, Any]) -> None:
    """Append a private, inter-process-serialized durable fence receipt."""
    try:
        root = _ensure_root()
        path = root / FENCE_LOG_FILENAME
        lock_path = root / ".locks" / "audit.lock"
        with _file_lock(lock_path):
            lines: list[str] = []
            if path.exists() and path.stat().st_size > _FENCE_LOG_MAX_BYTES:
                lines = path.read_text(encoding="utf-8").splitlines()[-_FENCE_LOG_KEEP_LINES:]
            lines.append(json.dumps(summary, separators=(",", ":")))
            payload = "\n".join(lines) + "\n" if len(lines) > 1 else None
            if payload is not None:
                tmp_data = {"lines": lines}
                # Write the rotated payload through a private temporary file.
                tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
                fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as handle:
                        handle.write(payload)
                        handle.flush()
                        os.fsync(handle.fileno())
                except BaseException:
                    tmp.unlink(missing_ok=True)
                    raise
                os.replace(tmp, path)
                del tmp_data
            else:
                fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
                with os.fdopen(fd, "a", encoding="utf-8") as handle:
                    handle.write(lines[-1] + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
            if os.name == "posix":
                os.chmod(path, 0o600)
    except Exception:
        logger.debug("worker terminal fence: audit write failed", exc_info=True)


def _empty_summary(reason: str) -> dict[str, Any]:
    return {
        "fenced": [], "survivors": [], "preserved": [], "gone": 0,
        "files": [], "reason": reason,
    }


def _receipt_summary(receipt: dict[str, Any], reason: str) -> dict[str, Any]:
    summary = _empty_summary(reason)
    summary["receipt"] = receipt.get("status")
    summary["preserved"] = list(receipt.get("preserved") or [])
    return summary


def fence_result_terminal(result: Any) -> bool:
    """Whether a loss result safely authorizes admission settlement/retry."""
    return bool(
        isinstance(result, dict)
        and result.get("receipt") in {"fenced", "clean_release"}
        and not result.get("error")
        and not result.get("survivors")
    )


def fence_abandoned_worker_fences(*, reason: str = "gateway_boot_recovery") -> list[dict[str, Any]]:
    """Fence every active v2 worker record before boot recovery publishes ``unknown``.

    Corrupt or malformed records are returned as unresolved errors. The caller
    must hold startup rather than allowing admission recovery to outrun terminal
    containment.
    """
    if not is_supported_platform():
        return []
    root = _fence_dir()
    if not root.is_dir():
        return []
    results: list[dict[str, Any]] = []
    for active in sorted(root.glob("*.json")):
        try:
            data = _load_object(active)
            pid = data.get("worker_pid")
            start_ticks = data.get("worker_start_ticks", data.get("worker_birth"))
            boot_id = data.get("boot_id")
            clock_ticks = data.get("clock_ticks_per_second")
            if (type(pid) is not int or type(start_ticks) is not int
                    or not isinstance(boot_id, str) or type(clock_ticks) is not int):
                raise ValueError("malformed worker terminal fence identity")
            result = fence_lost_worker(
                pid, start_ticks=start_ticks, boot_id=boot_id,
                clock_ticks_per_second=clock_ticks, reason=reason,
            )
        except Exception as exc:  # health: allow BLE001 -- startup sweep isolates per fence file: one unreadable receipt must not abort the whole recovery sweep (exc is logged by the caller's audit)
            result = _empty_summary(reason)
            result["files"].append(str(active))
            result["error"] = str(exc)
        results.append(result)
    return results


#: Board-event kinds that mean the worker BOOKED its own run's end with a
#: terminal transition (``kanban_complete`` / ``kanban_block`` /
#: ``kanban_request_review`` / ...). A fence closed after one of these for the
#: pinned run is the SELF-CLOSED case, not a takeover (t_36f1cbc7).
SELF_CLOSING_EVENT_KINDS = frozenset(
    {"completed", "blocked", "review_requested", "changes_requested", "scheduled", "archived"}
)


def registration_rejection_message() -> str:
    """Actionable refusal text for this process's own dead terminal fence.

    A reclaimed run's session keeps its pinned ``HERMES_KANBAN_RUN_ID`` after the
    dispatcher closed the fence and a successor took the card, so the bare
    ``worker terminal fence registration rejected`` read as a broken tool and the
    session silently degraded for minutes (t_96759dd4). The durable receipt for
    this exact incarnation says who closed the fence and when, and the board row
    says who owns the card now. The diagnosis is strictly best-effort: the refusal
    itself must never depend on being able to explain it.

    The dominant production shape is NOT the takeover: it is the worker that
    completed (or blocked) its own card and then kept working in the same
    session, where ``reap_terminal_workers`` closed the fence on the now-ended
    run (``terminal_worker_reap``). That self-closed case must be named
    explicitly — "your own run completed; remaining work belongs on a new
    card" — or the session reads a designed teardown as a broken tool and
    spirals (t_36f1cbc7, 97/97 sampled reaps were self-closed, never a takeover).
    """
    generic = "worker terminal fence registration rejected"
    if _state is None:
        return generic
    details: list[str] = []
    paths = _state_paths()
    if paths is not None:
        try:
            receipt = _load_object(paths[1])
            if receipt.get("status") in {"fenced", "clean_release"}:
                closed_at = receipt.get("fenced_at")
                if closed_at is not None:
                    try:
                        closed_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(float(closed_at)))
                    except (TypeError, ValueError):
                        pass
                details.append(
                    f"fence closed by {receipt.get('reason') or 'dispatcher recovery'}"
                    f" at {closed_at}"
                )
        except Exception:  # health: allow BLE001 -- refusal context is optional, never a gate on the refusal
            pass
    try:
        # The session's own pinned identity is exactly what has gone stale, so it
        # is read from this process's environment; the board row says who owns it
        # now.
        db_path = str(os.environ.get("HERMES_KANBAN_DB") or "")
        task_id = str(os.environ.get("HERMES_KANBAN_TASK") or "")
        run_id = str(os.environ.get("HERMES_KANBAN_RUN_ID") or "")
        self_closed = False
        if task_id and run_id and db_path and os.path.isfile(db_path):
            import sqlite3
            con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=1.5)
            try:
                row = con.execute(
                    "SELECT status, current_run_id, assignee FROM tasks WHERE id = ?",
                    (task_id,),
                ).fetchone()
                own_end: Optional[str] = None
                try:
                    own_row = con.execute(
                        "SELECT kind FROM task_events WHERE task_id = ? AND run_id = ? "
                        "AND kind IN ({}) ORDER BY id DESC LIMIT 1".format(
                            ",".join("?" * len(SELF_CLOSING_EVENT_KINDS))),
                        (task_id, int(run_id), *sorted(SELF_CLOSING_EVENT_KINDS)),
                    ).fetchone() if run_id.isdigit() else None
                    own_end = own_row[0] if own_row else None
                except (sqlite3.Error, ValueError):
                    own_end = None
            finally:
                con.close()
            if row:
                status, current_run, assignee = row
                if str(current_run) != run_id:
                    if current_run is None and own_end is not None:
                        # The card left `running` on THIS run's own terminal
                        # transition and no successor run has taken it: the
                        # fence was closed under a run the worker itself ended.
                        self_closed = True
                        details.append(
                            f"this session's own run {run_id} booked the terminal "
                            f"transition '{own_end}' on task {task_id} (now "
                            f"{status}); the dispatcher closed this run's terminal "
                            f"fence afterwards, so terminal/file execution is "
                            f"closed for the rest of this session"
                        )
                    else:
                        details.append(
                            f"task {task_id} is {status} under run {current_run}"
                            f"{f' ({assignee})' if assignee else ''}"
                            f", while this session is stale run {run_id}"
                        )
                else:
                    details.append(f"task {task_id} is {status} under run {current_run}")
    except Exception:  # health: allow BLE001 -- refusal context is optional, never a gate on the refusal
        pass
    if not details:
        return generic
    if self_closed:
        return (
            generic + " — " + "; ".join(details)
            + ". Your own run completed; remaining work belongs on a new card "
            "(create it with kanban_create, parented to the completed task if "
            "related). Do not retry terminal/read_file/write_file/patch on this "
            "turn; kanban tools (e.g. kanban_comment) still work."
        )
    return (
        generic + " — " + "; ".join(details)
        + ". This run is already closed: if you still hold the hand-off, use the kanban"
        " tools; otherwise stop and let the successor run finish the card."
    )


def _terminate_session_identity(identity: dict[str, Any]) -> str:
    """TERM then KILL one exact worker-session incarnation.

    Signals the session PID alone, never its process group: the run's owned
    terminals were already fenced and terminated by ``fence_lost_worker``, so
    anything else still in the group is not fence-owned and must not be
    collateral damage.
    """
    if not _exact_alive(identity):
        return "already_dead"
    if not _signal_exact(identity, signal.SIGTERM):
        return "survivor"
    deadline = time.monotonic() + _TERM_GRACE_SECONDS
    while time.monotonic() < deadline and _exact_alive(identity):
        time.sleep(0.1)
    if not _exact_alive(identity):
        return "killed"
    if not _signal_exact(identity, signal.SIGKILL):
        return "survivor"
    deadline = time.monotonic() + _KILL_GRACE_SECONDS
    while time.monotonic() < deadline and _exact_alive(identity):
        time.sleep(0.1)
    return "killed" if not _exact_alive(identity) else "survivor"


def terminate_bound_worker_sessions(
    fences: "Iterable[tuple[dict[str, Any], dict[str, Any]]]", *, reason: str = "",
) -> list[dict[str, Any]]:
    """Terminate reclaimed runs' surviving worker *sessions* (t_96759dd4).

    ``fence_lost_worker`` contains a run's owned terminals and closes its fence
    but deliberately never signals the session process itself, so a reclaimed
    session could keep thinking for minutes with no execution surface and no
    accepted board transition. Each item is ``(worker identity, fence result)``
    from that call: a session is signalled only once that call returned a durable
    terminal receipt for that exact incarnation, i.e. it provably cannot start new
    fence-owned work. Never raises — every input yields exactly one named row.

    Session naming (t_9967a377): the worker-bound identity fields
    (``session_id``/``task_id``/``run_id``/``execution_id``/``profile_home``) live
    in the active fence file, which the writers unlink at the same instant they
    publish the terminal receipt — so the receipt is the only carrier the event
    can read, and all three receipt writers copy the fields present at bind time.
    Receipts written before that carry no such keys and still load (every read is
    ``.get``-tolerant); their rows name the run at worst, never crash the reap.
    ``board`` stays in the read list for forward compatibility; the event already
    lives inside the owning board's own database.
    """
    rows: list[dict[str, Any]] = []
    for identity, fence in fences:
        if not isinstance(identity, dict):
            continue
        identity = dict(identity)
        pid = identity.get("pid")
        start_ticks = identity.get("start_ticks")
        result = fence if isinstance(fence, dict) else {}
        row: dict[str, Any] = {
            "pid": pid,
            "start_ticks": start_ticks,
            "run_id": identity.get("run_id"),
            "task_id": identity.get("task_id"),
            "session_id": identity.get("session_id"),
            "reason": reason,
            "outcome": "skipped",
        }
        rows.append(row)
        if (
            type(pid) is not int
            or type(start_ticks) is not int
            or result.get("error")
            or result.get("survivors")
            or result.get("receipt") not in {"fenced", "clean_release"}
        ):
            row["outcome"] = "fence_not_closed"
            continue
        try:
            receipt_path = _receipt_path(pid, start_ticks)
            if receipt_path.exists():
                receipt = _load_object(receipt_path)
                # Fill-only: the dispatcher annotates ``run_id``/``task_id`` from
                # the database (typed), which outranks the bind-time string the
                # fence recorded; the receipt is the sole carrier for the
                # session-side fields the dispatcher never sees.
                for key in ("session_id", "task_id", "run_id", "execution_id",
                            "profile_home", "profile", "board"):
                    if row.get(key) is None and receipt.get(key) is not None:
                        row[key] = receipt.get(key)
        except Exception:  # health: allow BLE001 -- naming context is optional; the kill decision already holds
            pass
        row["outcome"] = _terminate_session_identity(identity)
    return rows


def fence_lost_worker(
    pid: Optional[int], birth: Any = None, *, fingerprint: Any = None,
    start_ticks: Any = None, boot_id: Optional[str] = None,
    clock_ticks_per_second: Optional[int] = None, reason: str = "",
) -> dict[str, Any]:
    """Fence one exact worker incarnation and return a terminal receipt or hold.

    Missing active state is never success unless a durable ``clean_release`` or
    ``fenced`` receipt exists for the same exact incarnation.
    """
    summary = _empty_summary(reason)
    if not pid:
        summary["error"] = "worker pid unavailable"
        return summary
    target, error = _target_identity(
        int(pid), birth, fingerprint, start_ticks, boot_id, clock_ticks_per_second,
    )
    if target is None:
        summary["error"] = error or "worker identity unavailable"
        return summary
    active = _active_path(target["pid"], target["start_ticks"])
    receipt_path = _receipt_path(target["pid"], target["start_ticks"])
    lock_path = _lock_path(target["pid"], target["start_ticks"])
    summary["files"].append(str(active))
    nonce = uuid.uuid4().hex
    try:
        _ensure_root()
        with _file_lock(lock_path):
            if not active.exists():
                if receipt_path.exists():
                    return _receipt_summary(_load_object(receipt_path), reason)
                summary["error"] = "worker terminal fence missing without terminal receipt"
                return summary
            try:
                data = _load_object(active)
            except Exception:  # health: allow BLE001 -- fence must never crash the reap/settlement path; the durable fence audit is the authority
                summary["error"] = f"unreadable worker terminal fence: {active}"
                return summary
            recorded = {
                "pid": data.get("worker_pid"),
                "start_ticks": data.get("worker_start_ticks", data.get("worker_birth")),
                "boot_id": data.get("boot_id"),
                "clock_ticks_per_second": data.get("clock_ticks_per_second"),
            }
            if recorded != target or data.get("version") != FENCE_VERSION:
                summary["error"] = "worker terminal fence identity mismatch"
                return summary
            live_boot = _live_boot_id()
            if sys.platform.startswith("linux") and not live_boot:
                summary["error"] = "live boot identity unavailable"
                return summary
            if target.get("boot_id") != live_boot:
                terminal = {
                    "version": FENCE_VERSION, "status": "fenced", "worker_identity": target,
                    "fenced_at": time.time(), "reason": reason, "prior_boot": True,
                    **_carried_identity(data),
                    "preserved": [],
                }
                _atomic_write(receipt_path, terminal)
                active.unlink()
                summary["receipt"] = "fenced"
                return summary
            if data.get("state") == "fencing":
                owner = data.get("fencing_owner")
                if isinstance(owner, dict) and _identity_matches(owner):
                    summary["error"] = "worker terminal fence mutation in progress"
                    return summary
            elif data.get("state") != "active":
                summary["error"] = "worker terminal fence has invalid lifecycle state"
                return summary
            owner = _identity(os.getpid())
            if owner is None:
                summary["error"] = "fencer identity unavailable"
                return summary
            data["state"] = "fencing"
            data["fencing_owner"] = owner
            data["fencing_nonce"] = nonce
            data["fencing_started_at"] = time.time()
            data["fencing_reason"] = reason
            _atomic_write(active, data)
            entries = json.loads(json.dumps(data.get("entries") or {}))

        remaining: dict[str, dict[str, Any]] = {}
        for key, entry in entries.items():
            if not isinstance(entry, dict):
                summary["survivors"].append({"pid": None, "reason": "malformed entry"})
                continue
            if _preservable(entry):
                summary["preserved"].append(_preserved_record(entry, data.get("profile_home", "")))
                continue
            outcome = _terminate_entry(entry)
            if outcome == "fenced":
                summary["fenced"].append({
                    "pid": entry.get("pid"), "systemd_unit": entry.get("systemd_unit", ""),
                })
            else:
                summary["survivors"].append({
                    **{k: entry.get(k) for k in ("pid", "start_ticks", "boot_id", "clock_ticks_per_second")},
                    "reason": "identity or scope death unproven",
                })
                remaining[key] = entry

        with _file_lock(lock_path):
            current = _load_object(active)
            if current.get("state") != "fencing" or current.get("fencing_nonce") != nonce:
                summary["error"] = "worker terminal fence ownership changed during mutation"
                return summary
            if summary["survivors"]:
                current["entries"] = remaining
                current["fencing_owner"] = None
                current["fencing_nonce"] = ""
                current["last_fence_result"] = {
                    "at": time.time(), "reason": reason, "survivors": summary["survivors"],
                }
                _atomic_write(active, current)
            else:
                terminal = {
                    "version": FENCE_VERSION, "status": "fenced", "worker_identity": target,
                    "fenced_at": time.time(), "reason": reason,
                    **_carried_identity(data),
                    "fenced": summary["fenced"], "preserved": summary["preserved"],
                }
                _atomic_write(receipt_path, terminal)
                active.unlink()
                summary["receipt"] = "fenced"
        _audit({"at": time.time(), "worker_identity": target, **summary})
        return summary
    except Exception as exc:  # health: allow BLE001 -- fence must never crash the reap/settlement path; the durable fence audit is the authority
        logger.warning("worker terminal fence: fence failed for pid %s: %s", pid, exc)
        summary["error"] = str(exc)
        return summary
