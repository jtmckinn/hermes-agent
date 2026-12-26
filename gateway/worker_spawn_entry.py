"""The managed worker's process entry, guaranteed to carry the fleet shim seam.

Why this exists (t_705d0c4b, 2026-12-26): the shim seam installs through a
``fleet_core_shims.pth`` in each consumer interpreter's site-packages. When the
launcher rotates the bundled toolchain (python-3.14.7 -> 3.14.9 under
``~/.hermes/tools``) nobody re-runs ``fleet/shim/install.py``, and a bare
``sys.executable -m agent.managed_worker`` then imports the STOCK module while
the shim-served owner sends the KEEP bootstrap frame (scope carries the
worker-terminal-fence identity ``start_ticks``/``boot_id``/``clock_ticks_per_second``).
Stock ``validate_bootstrap`` rejects that frame, every managed worker dies before
its first receipted verb, and owner executions terminalize with zero
``worker_receipts`` rows.

The fix must not depend on a process that starts later remembering to re-run an
installer: the spawn line itself imports the bundle bootstrap before the worker
module is first imported. With the .pth present the import is a no-op (the
module is already in ``sys.modules``); without it, the finder serves the same
KEEP module the owner runs. A missing bundle (pure stock machine) is skipped
entirely; a broken bundle fails open inside the bootstrap itself.
"""
import os
import sys

BUNDLE_ENV = "HERMES_FLEET_SHIM_BUNDLE"


def fleet_shim_bundle_dir():
    """The shared fleet bundle, never a profile home (same rule as install.py's ``home()``)."""
    return os.environ.get(BUNDLE_ENV) or os.path.join(
        os.path.expanduser("~"), ".hermes", "plugins", "fleet-core-shims")


def shim_import_snippet(bundle=None):
    """``-c`` prefix that makes ``fleet_shims_bootstrap`` as installed as via the .pth.

    Stdlib-only and side-effect-free when the bundle is absent, so it is safe on a
    pure stock machine; ``runpy`` must be imported by whoever consumes this prefix.
    """
    return (
        "import os, sys; _b=%r; "
        "sys.path.insert(0, _b) if os.path.isdir(_b) and _b not in sys.path else None; "
        "__import__('fleet_shims_bootstrap') if os.path.isdir(_b) else None; "
        % (bundle or fleet_shim_bundle_dir(),)
    )


def is_worker_spawn_argv(argv):
    """Whether an argv/cmdline names the managed worker under any canonical spawn
    shape: the bare ``-m agent.managed_worker`` form or this module's shim-bootstrap
    ``-c`` form — as the whole argv, wrapped by a launcher (systemd-run appends it,
    a trampoline records the args without the interpreter), matched so a spawn-shape
    change can never silently match nothing again (t_705d0c4b)."""
    if argv[-2:] == ['-m', 'agent.managed_worker']:
        return True
    return any(a == '-c' and 'agent.managed_worker' in ' '.join(argv[i:])
               for i, a in enumerate(argv))


def managed_worker_spawn_argv(executable=None, bundle=None):
    """The worker's argv: same semantics as ``python -m agent.managed_worker``
    (``-c`` keeps cwd as ``sys.path[0]``, ``run_name='__main__'`` and ``alter_sys``
    reproduce ``-m``), with the shim seam guaranteed to be installed before the
    module is first imported."""
    return [executable or sys.executable, "-c",
            shim_import_snippet(bundle)
            + "import runpy; runpy.run_module('agent.managed_worker', run_name='__main__', alter_sys=True)"]
