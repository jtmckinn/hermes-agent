"""Lane-wide hermetic-home isolation for the lint-baseline tests.

On a host whose checkout sits inside the real Hermes home (the fleet main host, VM108), every test
in this lane that shells out to git errored before reaching an assertion: the live-system guard's
gateway-spawn matcher calls ``pm.environments.cli_launcher_names()`` on its first per-process call,
which reads ``<checkout-parent>/manifest.json`` — ``/home/justin/.hermes/manifest.json`` here — and
``tests/home_io_guard.py`` rightly refuses real-home I/O. Reproduced standalone at the lane's base
commit on files this lane never touched (``test_ty_gate.py``), so it is pre-existing, not something
the worktree-placement tests introduced.

Same isolation ``tests/hermes_cli/test_update_diverged_rescue_ref.py`` uses (7d2dad4c96): serve the
stable launcher names without touching disk, and pin ``HOME``/``HERMES_HOME`` to the per-test tmp
dir. No skips, no xfail, no allow-lists — the real-home I/O simply does not happen, so the guard
keeps its teeth, and product code is untouched.
"""

from __future__ import annotations

import pytest
from gateway import status as gateway_status


@pytest.fixture(autouse=True)
def _no_real_home_io(monkeypatch, tmp_path):
    monkeypatch.setattr(
        gateway_status,
        "cli_launcher_names",
        lambda: frozenset({"hermes", "hermes.exe"}),
    )
    gateway_status._gateway_command_subcommand.cache_clear()
    home = tmp_path / "fake-home"
    hermes_home = home / ".hermes"
    hermes_home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    yield
    gateway_status._gateway_command_subcommand.cache_clear()
