"""The exact process identity a managed worker's scope carries beside ``pid`` and ``birth``."""


def own_identity() -> dict:
    """``start_ticks``/``boot_id``/``clock_ticks_per_second`` of this process, as its owner stamps them."""
    from agent.managed_worker import hello
    hello = hello()
    return {key: hello[key] for key in ('start_ticks', 'boot_id', 'clock_ticks_per_second')}
