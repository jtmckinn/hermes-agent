"""The exact process identity a worker's scope carries beside ``pid`` and ``birth``."""
import os
import sys


def exact_identity(pid: int) -> dict:
    """``start_ticks``/``boot_id``/``clock_ticks_per_second`` of a live process, as its owner checks them."""
    from gateway.status import get_process_start_time
    from hermes_cli.process_identity import _live_boot_id
    return {'start_ticks': get_process_start_time(pid), 'boot_id': _live_boot_id(),
            'clock_ticks_per_second': os.sysconf('SC_CLK_TCK') if sys.platform.startswith('linux') else None}


def own_identity() -> dict:
    return exact_identity(os.getpid())
