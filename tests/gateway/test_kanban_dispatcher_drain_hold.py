"""The embedded dispatcher holds its tick while the gateway it lives in is draining.

INC-ONEUP-UPDATE-PAUSED-20261202: the drain itself was the signal — ``gateway_state=draining``,
admission refused with ``Gateway draining: update_paused`` — yet the dispatcher loop inside the
same process kept claiming and spawning. Spawning into a drain cannot succeed (the owner refuses
every new ``kanban.run`` admission), it spends the cards' crash budget, and it keeps the
zero-worker census above zero, which is exactly what a checked restart waits for.

A SIGTERM/checked restart carries no marker the DB-level gate can see, so the loop must read its
own runner's drain state; the update-fence and drain-marker conditions are covered by
``dispatch_once``'s ``gateway_admission_hold`` (tests/hermes_cli/test_kanban_dispatch_admission_hold.py).
"""

from __future__ import annotations

import asyncio
import logging
import types
from unittest.mock import MagicMock

from gateway import kanban_watchers as kw
from gateway import kanban_watchers_common as kwc
from gateway import kanban_watchers_dispatcher as kwd
from gateway.run import GatewayRunner
from hermes_cli import kanban_db as kb
from hermes_cli.config import load_config


# ---------------------------------------------------------------------------
# The runner-state gate itself.
# ---------------------------------------------------------------------------


def test_a_running_runner_holds_nothing():
    runner = types.SimpleNamespace(_draining=False)
    assert kwc.runner_dispatch_hold(runner) is None


def test_a_runner_without_a_runtime_descriptor_is_not_draining():
    assert kwc.runner_dispatch_hold(types.SimpleNamespace()) is None


def test_a_draining_runner_reports_its_own_reason():
    runner = types.SimpleNamespace(
        _draining=True, session_runtime_descriptor={"state": "draining", "drain_reason": "restart_wait"})
    assert kwc.runner_dispatch_hold(runner) == "restart_wait"


def test_a_draining_runner_without_a_named_reason_still_holds():
    runner = types.SimpleNamespace(_draining=True, session_runtime_descriptor={"state": "draining"})
    assert kwc.runner_dispatch_hold(runner) == "draining"


# ---------------------------------------------------------------------------
# The real loop obeys the gate: while held the tick's RECLAIM leg still runs (stale claims,
# crash accounting, orphan reconcile) but the claim/spawn leg never fires and never logs; the
# release logs once, and the very tick that reports the resume dispatches again.
# ---------------------------------------------------------------------------


def _runner(tmp_path, monkeypatch, cfg_path):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    cfg_path = home / "config.yaml"
    cfg_path.write_text("kanban:\n  max_in_progress: 3\n", encoding="utf-8")
    kanban_cfg = load_config().get("kanban", {})

    runner = GatewayRunner.__new__(GatewayRunner)
    runner._running = True
    runner._draining = False
    runner.session_runtime_descriptor = {"state": "ready"}
    runner._kanban_dispatcher_boot = lambda: (load_config, kb, kanban_cfg)
    runner._release_kanban_dispatcher_lock = lambda: None
    return runner


def test_the_loop_keeps_reclaim_running_but_never_dispatches_while_the_gateway_drains(tmp_path, monkeypatch, caplog):
    # `ticks` = the whole tick ran (its reclaim leg included); `dispatch` = the claim/spawn leg
    # of that tick actually ran. Held ticks must be in the first and absent from the second.
    home_seen: dict = {"iterations": 0, "ticks": [], "dispatch": []}

    class _RecordingDispatcher(kwd._KanbanDispatcher):
        def auto_decompose_tick(self, auto_decompose_per_tick):
            return 0

        def ready_nonempty(self):
            return True  # a non-empty queue every held tick: the old "stuck" warning's trigger

        def tick_once(self):
            home_seen["ticks"].append(home_seen["iterations"])
            return []

    monkeypatch.setattr(kw, "_KanbanDispatcher", _RecordingDispatcher)
    monkeypatch.setattr(kw, "_kanban_dispatch_allowed", lambda: True)
    monkeypatch.setattr(kw, "_resolve_auto_decompose_settings", lambda _lc: (False, 3))
    monkeypatch.setattr(kw, "_log_spawn_results",
                        lambda _results: home_seen["dispatch"].append(home_seen["iterations"]) or False)
    real_sleep = asyncio.sleep

    runner = _runner(tmp_path, monkeypatch, tmp_path / "cfg.yaml")

    async def _counted_sleep(interval):
        home_seen["iterations"] += 1
        if home_seen["iterations"] == 2:
            runner._draining = True
            runner.session_runtime_descriptor = {
                "state": "draining", "drain_reason": "restart_wait"}
        if home_seen["iterations"] == 5:
            runner._draining = False
            runner.session_runtime_descriptor = {"state": "ready"}
        if home_seen["iterations"] >= 7:
            runner._running = False
        await real_sleep(0)

    monkeypatch.setattr(kw.asyncio, "sleep", lambda _s: _counted_sleep(0))
    runner._sleep_between_ticks = _counted_sleep
    caplog.set_level(logging.INFO, logger=kwd.logger.name)

    asyncio.run(runner._kanban_dispatcher_watcher())

    # The drain starts after the first tick and clears at iteration 5. Every round ticked, so
    # the reclaim leg kept converging the live-claim census all the way through the drain; only
    # rounds 1, 5 and 6 ran the claim/spawn leg — the held rounds 2-4 dispatched nothing, and
    # the first round after the clear both reports the resume and dispatches in the same tick.
    # Dispatch itself never re-opens admission by itself, the successor owner does.
    assert home_seen["ticks"] == [1, 2, 3, 4, 5, 6]
    assert home_seen["dispatch"] == [1, 5, 6]
    hold_lines = [r.getMessage() for r in caplog.records if "dispatch held" in r.getMessage()]
    resume_lines = [r.getMessage() for r in caplog.records if "dispatch resumed" in r.getMessage()]
    # One enter line, one exit line; the held ticks in between log nothing.
    assert len(hold_lines) == 1 and "restart_wait" in hold_lines[0]
    assert len(resume_lines) == 1
    # A queue pending across the drain is not "stuck": the health window is not fed by held ticks.
    assert not [r for r in caplog.records if "dispatcher stuck" in r.getMessage()]
