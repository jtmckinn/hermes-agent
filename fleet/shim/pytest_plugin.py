"""pytest plugin seam: installs the fleet-core-shims finder inside the test process.

Use for staging census before the interpreter .pth is installed:
    PYTHONPATH=<bundle> python -m pytest -p fleet_shims_pytest_plugin ...
On production interpreters the .pth seam installs the same bootstrap at site time
and this plugin becomes a no-op (bootstrap import is idempotent per process).
"""
import fleet_shims_bootstrap  # noqa: F401  (import installs the finder)
