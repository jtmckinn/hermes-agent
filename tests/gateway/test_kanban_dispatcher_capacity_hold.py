"""A tick that spawned nothing because the slot budget is FULL says so, and names the holders.

Measured harm (t_568f2370, 2026-12-09): after the 07:53:50 boot the host cap was fully used by
two LIVE workers, yet the gateway logged ``kanban dispatcher stuck ... 6/6/11 consecutive ticks
... Check profile health (venv, PATH, credentials)`` at 08:02, 08:09 and 08:14 with no reason.
``@pve`` read a board-local defect and ``@agentops`` read a full cap; both investigated, neither
could settle it from the line. Before that boot the same blind spot hid the real fault: dead-pid
claim rows holding the only two slots, and the warning still said "profile health".

The cause was that ``_tick_spawn_budget`` returned ``(False, None)`` at the cap without recording
anything on the result, so ``describe_suppression`` had nothing to say and the tick counted as
stuck. The fix records a ``CapacityHold`` — running/cap plus every slot holder with its MEASURED
liveness — and the watcher stops feeding a proven-benign tick to the stuck window.

Alert bias is the load-bearing part (@pve's rule, acceptance-instrument-integrity v1.23.0):
suppressing the warning was the tempting wrong fix. A cap whose holders cannot all be measured
alive — dead, pid-recycled, claimed by another host, unreadable, or simply not enumerable — still
counts the tick and still pages, and the same line now names the offender. Every fixture
assertion below looks for the FIXTURE's own task ids, never a generic word, so a resolver that
wandered out of the sandbox could not pass here.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from pathlib import Path

import pytest

from gateway import kanban_watchers as kw
from gateway import kanban_watchers_dispatcher as kwd
from gateway.run import GatewayRunner
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import profiles
from hermes_cli.config import load_config


FOREIGN_HOST = "some-other-host"


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty board and a host cap of 2."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    # Synthetic assignees ("alice") have no profile directory on disk; without
    # this the dispatcher buckets them as a nonspawnable control-plane lane.
    monkeypatch.setattr(profiles, "profile_exists", lambda name: True)
    (home / "config.yaml").write_text("kanban:\n  max_in_progress: 2\n", encoding="utf-8")
    kb.init_db()
    return home


def _spawn_returning(pid: int):
    """Spawn stub that reports ``pid`` as the worker — a LIVE one for the benign fixture."""
    def _spawn(task, workspace_path, board=None):
        return pid
    return _spawn


def _never_spawned():
    def _spawn(task, workspace_path, board=None):
        raise AssertionError("a tick held by a full cap must not reach spawn")
    return _spawn


def _dead_pid() -> int:
    """A pid this host can prove does not exist (never a made-up number that might be live)."""
    pid = 4_000_000
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return pid
        except PermissionError:
            pid += 1
            continue
        pid += 1


def _hold_two_live_slots(conn, *, spawn_pid: int | None = None) -> tuple[str, str, str]:
    """Two REAL claims made by the shipped claim path, plus a third card still waiting.

    Going through ``dispatch_once`` instead of hand-writing rows is what makes these
    fixtures the production shape: the claim lock, worker pid, worker-start fingerprint
    and heartbeat are all written by the code that reads them back below.
    """
    a = kb.create_task(conn, title="holder-a", assignee="alice")
    b = kb.create_task(conn, title="holder-b", assignee="bob")
    waiting = kb.create_task(conn, title="waiting-card", assignee="carol")
    res = kbd.dispatch_once(
        conn, spawn_fn=_spawn_returning(spawn_pid or os.getpid()), max_in_progress=2,
    )
    assert len(res.spawned) == 2, res.spawned
    return a, b, waiting


def _set_holder_pid(conn, task_id: str, pid: int | None, *, fresh_start: bool = True) -> None:
    """Rewrite one holder's worker pid inside the crash-grace window.

    ``fresh_start`` keeps the dead-worker reclaim leg from freeing the row this tick, so the
    cap really is pinned by the holder under test — the pre-boot wedge shape, not a race.
    """
    cols = "worker_pid = ?"
    params: list = [pid]
    if pid is None:
        cols = "worker_pid = NULL"
        params = []
    if fresh_start:
        cols += ", started_at = ?"
        params.append(int(time.time()))
    params.append(task_id)
    conn.execute(f"UPDATE tasks SET {cols} WHERE id = ?", params)
    conn.commit()


# ---------------------------------------------------------------------------
# The dispatch layer: the cap must leave a record, with measured holder liveness.
# ---------------------------------------------------------------------------


def test_a_full_host_cap_records_the_cap_and_each_holders_measured_liveness(kanban_home):
    a, b, waiting = _hold_two_live_slots((conn := kbc.connect()))
    try:
        res = kbd.dispatch_once(conn, spawn_fn=_never_spawned(), max_in_progress=2)
        assert res.spawned == []
        hold = res.capacity_hold
        assert hold is not None, "a capped tick must record why it spawned nothing"
        assert (hold.scope, hold.running, hold.cap) == ("host", 2, 2)
        assert sorted(h.task_id for h in hold.holders) == sorted([a, b])
        assert all(h.liveness == kbd.LIVENESS_ALIVE for h in hold.holders)

        line = kbd.describe_suppression([res])
        assert "at_capacity=host cap reached (2/2)" in line, line
        # The line must name THIS fixture's cards and their measured answer.
        assert a in line and b in line and "alive" in line, line
        assert kbd.capacity_verdict([res]) == (True, hold.render())
    finally:
        conn.close()


def test_a_dead_holder_still_pages_and_names_itself(kanban_home):
    dead = _dead_pid()
    conn = kbc.connect()
    try:
        a, b, waiting = _hold_two_live_slots(conn)
        _set_holder_pid(conn, b, dead)
        res = kbd.dispatch_once(conn, spawn_fn=_never_spawned(), max_in_progress=2)

        line = kbd.describe_suppression([res])
        assert f"{b}@default" in line and "DEAD" in line, line
        assert f"pid {dead}" in line, line
        benign, rendered = kbd.capacity_verdict([res])
        assert benign is False, "a dead holder is never the benign branch"
        assert b in rendered and "DEAD" in rendered, rendered
    finally:
        conn.close()


def test_a_holder_whose_pid_was_recycled_is_dead_not_alive(kanban_home):
    """Bare pid existence would call a stranger's recycled number alive and mute the warning."""
    a, b, waiting = _hold_two_live_slots((conn := kbc.connect()))
    try:
        # Live pid (this process), but the row's start fingerprint says otherwise.
        conn.execute(
            "UPDATE tasks SET worker_started_at = 'other-process|1' WHERE id = ?", (b,))
        conn.commit()
        res = kbd.dispatch_once(conn, spawn_fn=_never_spawned(), max_in_progress=2)
        benign, rendered = kbd.capacity_verdict([res])
        assert benign is False, rendered
        assert f"{b}@default" in rendered and "DEAD" in rendered, rendered
    finally:
        conn.close()


def test_a_foreign_hosts_claim_is_never_called_alive_by_a_local_probe(kanban_home):
    """Another host's pid means nothing here: report it, do not guess it healthy."""
    a, b, waiting = _hold_two_live_slots((conn := kbc.connect()))
    try:
        conn.execute(
            "UPDATE tasks SET claim_lock = ? WHERE id = ?", (f"{FOREIGN_HOST}:999", b))
        conn.commit()
        res = kbd.dispatch_once(conn, spawn_fn=_never_spawned(), max_in_progress=2)
        line = kbd.describe_suppression([res])
        assert kbd.LIVENESS_FOREIGN in line and f"{b}@default" in line, line
        assert kbd.capacity_verdict([res])[0] is False
    finally:
        conn.close()


def test_a_claim_with_no_worker_pid_reports_no_pid_not_healthy(kanban_home):
    a, b, waiting = _hold_two_live_slots((conn := kbc.connect()))
    try:
        _set_holder_pid(conn, b, None)
        res = kbd.dispatch_once(conn, spawn_fn=_never_spawned(), max_in_progress=2)
        benign, rendered = kbd.capacity_verdict([res])
        assert benign is False, rendered
        assert "no-pid" in rendered and f"{b}@default" in rendered, rendered
    finally:
        conn.close()


def test_the_per_board_max_spawn_cap_is_named_as_a_board_cap_not_a_host_cap(kanban_home):
    a, b, waiting = _hold_two_live_slots((conn := kbc.connect()))
    try:
        res = kbd.dispatch_once(conn, spawn_fn=_never_spawned(), max_spawn=2, max_in_progress=None)
        assert res.capacity_hold is not None
        assert (res.capacity_hold.scope, res.capacity_hold.running, res.capacity_hold.cap) == (
            "board", 2, 2)
        assert "at_capacity=board cap reached (2/2)" in kbd.describe_suppression([res])
    finally:
        conn.close()


def test_a_per_profile_lane_cap_names_the_lane_and_its_holder(kanban_home):
    """The sibling case from the folded spec: the LANE predicate, not the host counter."""
    conn = kbc.connect()
    try:
        holder = kb.create_task(conn, title="lane-holder", assignee="alice")
        waiting = kb.create_task(conn, title="lane-waiting", assignee="alice")
        first = kbd.dispatch_once(conn, spawn_fn=_spawn_returning(os.getpid()),
                                  max_in_progress_per_profile=1)
        assert [t[0] for t in first.spawned] == [holder], first.spawned
        res = kbd.dispatch_once(conn, spawn_fn=_never_spawned(), max_in_progress_per_profile=1)
        assert res.spawned == []
        line = kbd.describe_suppression([res])
        assert "per_profile_capped=alice@1" in line, line
        assert f"at_capacity=lane cap reached (1/1)" in line and holder in line, line
        assert res.capacity_hold.scope == "lane"
    finally:
        conn.close()


def test_the_hold_line_counts_the_ready_work_a_full_cap_is_blocking(kanban_home):
    """A full cap with no backlog is steady state; a full cap hiding a waiting
    queue is latency nobody can see from the alert (2026-12-16: a host hold
    fired at 4/2 while cards sat unrendered; the line carried no queue at all).
    """
    a, b, waiting = _hold_two_live_slots((conn := kbc.connect()))
    try:
        depth, age = kbd._ready_queue_backlog(conn)
        assert depth == 1 and age is not None and age < 60, (depth, age)
        res = kbd.dispatch_once(conn, spawn_fn=_never_spawned(), max_in_progress=2)
        line = kbd.describe_suppression([res])
        assert "1 ready waiting (oldest " in line, line
        assert res.capacity_hold.ready_depth == 1
        # Age is the queue's, not the tick's: backdate the waiting card.
        conn.execute("UPDATE tasks SET created_at = ? WHERE id = ?",
                     (int(time.time()) - 2850, waiting))
        conn.commit()
        res = kbd.dispatch_once(conn, spawn_fn=_never_spawned(), max_in_progress=2)
        assert "1 ready waiting (oldest 47m)" in kbd.describe_suppression([res]), line
        # Drained queue says zero and carries no age parenthetical.
        conn.execute("UPDATE tasks SET status = 'done' WHERE id = ?", (waiting,))
        conn.commit()
        res = kbd.dispatch_once(conn, spawn_fn=_never_spawned(), max_in_progress=2)
        line = kbd.describe_suppression([res])
        assert "0 ready waiting" in line and "(oldest" not in line, line
    finally:
        conn.close()


def test_a_no_pid_holder_is_reported_once_not_twice(kanban_home):
    """The liveness token already says ``no-pid``; appending the legacy
    fallback as well rendered ``no-pid hb 300s no-pid`` — the review caught
    the duplicate on the shipped format."""
    a, b, waiting = _hold_two_live_slots((conn := kbc.connect()))
    try:
        _set_holder_pid(conn, b, None)
        res = kbd.dispatch_once(conn, spawn_fn=_never_spawned(), max_in_progress=2)
        benign, rendered = kbd.capacity_verdict([res])
        assert benign is False, rendered
        assert f"{b}@default (bob) no-pid" in rendered, rendered
        assert rendered.count("no-pid") == 1, rendered
    finally:
        conn.close()


def test_running_above_the_cap_says_how_far_over_and_why(kanban_home):
    """``(4/2)`` alone read as a broken counter during the 2026-12-16 incident:
    the urgent lane admits slots ABOVE ``max_in_progress``, and a cap lowered
    after admission does the same. Spell the overage and its cause."""
    burst = kbd.UrgentBurst(burst=2, used=2, free=0, threshold=3, demand=0,
                            admitted=False, board_budget=None)
    over = kbd.CapacityHold(scope="host", running=4, cap=2, holders=[],
                            urgent_lane=burst, ready_depth=0)
    assert "(4/2) [2 above cap via urgent burst]" in over.render(), over.render()
    plain = kbd.CapacityHold(scope="host", running=4, cap=2, holders=[], ready_depth=0)
    assert "(4/2) [2 above cap]" in plain.render(), plain.render()
    assert "urgent" not in plain.render(), plain.render()


def test_overage_attribution_distinguishes_burst_from_cap_lowering(kanban_home):
    """2026-12-18: a live 2→8→2 cap excursion left six NON-urgent workers
    above the cap, and the measured-``used`` attribution called all of them
    "urgent burst" residents forever. With the urgent-RUNNING count measured,
    zero urgent holders must say the cap was lowered, and real urgent holders
    must be counted."""
    no_urgent = kbd.UrgentBurst(burst=4, used=6, free=0, threshold=1000,
                                urgent_running=0)
    hold = kbd.CapacityHold(scope="host", running=8, cap=2, holders=[],
                            urgent_lane=no_urgent, ready_depth=0)
    line = hold.render()
    assert "no urgent holders; the cap was lowered after admission" in line, line
    assert "via urgent burst" not in line, line
    real_urgent = kbd.UrgentBurst(burst=4, used=6, free=0, threshold=1000,
                                  urgent_running=2)
    hold2 = kbd.CapacityHold(scope="host", running=8, cap=2, holders=[],
                             urgent_lane=real_urgent, ready_depth=0)
    line2 = hold2.render()
    assert "via urgent burst (2 urgent holder(s))" in line2, line2


def test_a_tick_with_no_cap_in_play_stays_alert_biased(kanban_home):
    """No capacity hold means no proof of benignity: the stuck path must stay armed."""
    assert kbd.capacity_verdict([kbd.DispatchResult()]) == (False, "")
    assert kbd.capacity_verdict([None]) == (False, "")
    assert kbd.capacity_verdict([]) == (False, "")

    conn = kbc.connect()
    try:
        kb.create_task(conn, title="uncapped-work", assignee="alice")
        res = kbd.dispatch_once(conn, spawn_fn=_spawn_returning(os.getpid()))
        assert len(res.spawned) == 1
        assert kbd.capacity_verdict([res]) == (False, "")
    finally:
        conn.close()


def test_a_critical_memory_pressure_tick_is_not_reported_as_benign_capacity(kanban_home):
    """Both bounds can hold at once; the pressure one is not benign and must keep counting."""
    _hold_two_live_slots((conn := kbc.connect()))
    try:
        res = kbd.dispatch_once(conn, spawn_fn=_never_spawned(), max_in_progress=2)
        res.memory_pressure = "elevated"
        assert kbd.capacity_verdict([res])[0] is False
        assert "memory_pressure=elevated" in kbd.describe_suppression([res])
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# The real watcher loop: a proven-full cap is calm, a wedged one still pages.
# ---------------------------------------------------------------------------


def _runner(monkeypatch, home: Path) -> GatewayRunner:
    kanban_cfg = load_config().get("kanban", {})
    runner = GatewayRunner.__new__(GatewayRunner)
    runner._running = True
    runner._draining = False
    runner.session_runtime_descriptor = {"state": "ready"}
    runner._kanban_dispatcher_boot = lambda: (load_config, kb, kanban_cfg)
    runner._release_kanban_dispatcher_lock = lambda: None
    monkeypatch.setattr(kw, "_kanban_dispatch_allowed", lambda: True)
    monkeypatch.setattr(kw, "_resolve_auto_decompose_settings", lambda _lc: (False, 3))
    return runner


def _drive_loop(monkeypatch, home: Path, rounds: int, spawn_pid: int) -> None:
    """Run the shipped ``_kanban_dispatcher_watcher`` for ``rounds`` rounds on the scratch board.

    Only the spawn leg and the tick counter are replaced: the loop, the board sweep,
    ``dispatch_once``, the cap math and the liveness probe are the shipped code.
    """
    seen: dict = {"rounds": 0}

    class _ScratchBoardDispatcher(kwd._KanbanDispatcher):
        def tick_once(self, *, spawn_fn=None):
            return super().tick_once(spawn_fn=_spawn_returning(spawn_pid))

    monkeypatch.setattr(kw, "_KanbanDispatcher", _ScratchBoardDispatcher)
    real_sleep = asyncio.sleep
    monkeypatch.setattr(kw.asyncio, "sleep", lambda _s: real_sleep(0))

    runner = _runner(monkeypatch, home)

    async def _counted_sleep(interval):
        seen["rounds"] += 1
        if seen["rounds"] >= rounds:
            runner._running = False

    runner._sleep_between_ticks = _counted_sleep
    asyncio.run(runner._kanban_dispatcher_watcher())
    assert seen["rounds"] >= rounds


def test_a_cap_full_of_live_holders_logs_capacity_and_never_calls_it_stuck(
        kanban_home, monkeypatch, caplog):
    home = kanban_home
    conn = kbc.connect()
    try:
        a, b, waiting = _hold_two_live_slots(conn)
    finally:
        conn.close()

    caplog.set_level(logging.INFO, logger=kwd.logger.name)
    # 9 rounds: enough to pass the 6-tick health window twice over. On base every one of
    # these ticks counted as stuck and the warning fired with "check profile health".
    _drive_loop(monkeypatch, home, rounds=9, spawn_pid=os.getpid())

    stuck = [r.getMessage() for r in caplog.records if "dispatcher stuck" in r.getMessage()]
    capacity = [r.getMessage() for r in caplog.records if "dispatcher at capacity" in r.getMessage()]
    assert stuck == [], stuck
    assert len(capacity) == 1, capacity  # throttled like the warning: one line per window
    line = capacity[0]
    assert "host cap reached (2/2)" in line, line
    assert a in line and b in line, line          # named holders
    assert "alive" in line, line                  # and their measured liveness
    assert "profile health" not in line
    assert not [r for r in caplog.records if "Check profile health" in r.getMessage()]


def test_a_cap_full_with_a_dead_holder_still_warns_and_names_the_holder(
        kanban_home, monkeypatch, caplog):
    dead = _dead_pid()
    home = kanban_home
    conn = kbc.connect()
    try:
        a, b, waiting = _hold_two_live_slots(conn)
        _set_holder_pid(conn, b, dead)
    finally:
        conn.close()

    caplog.set_level(logging.INFO, logger=kwd.logger.name)
    _drive_loop(monkeypatch, home, rounds=9, spawn_pid=os.getpid())

    stuck = [r.getMessage() for r in caplog.records if "dispatcher stuck" in r.getMessage()]
    assert stuck, "a dead holder pinning the cap must still page"
    line = stuck[0]
    assert b in line and "DEAD" in line and f"pid {dead}" in line, line
    assert "host cap reached (2/2)" in line, line
    # The hunt this wording used to send two bots on is gone from the capacity state.
    assert "Check profile health" not in line, line
    assert not [r for r in caplog.records if "dispatcher at capacity" in r.getMessage()]


def test_a_wedged_tick_under_the_cap_still_gets_the_profile_health_advice(
        kanban_home, monkeypatch, caplog):
    """The neighbour: running < cap, 0 spawned, nothing to blame but the dispatcher itself."""
    home = kanban_home
    conn = kbc.connect()
    try:
        a, b, waiting = _hold_two_live_slots(conn)
        # Free one slot: the cap is no longer what is holding the tick (1/2 running), and
        # the remaining card is deferred by a stubbed-out spawn that never claims anything.
        conn.execute(
            "UPDATE tasks SET status = 'done', claim_lock = NULL, worker_pid = NULL WHERE id = ?",
            (b,))
        conn.commit()
    finally:
        conn.close()

    class _SpawningNothingDispatcher(kwd._KanbanDispatcher):
        def ready_nonempty(self):
            return True

        def tick_once(self, *, spawn_fn=None):
            return [("default", kbd.DispatchResult())]  # a real result, no capacity hold

    monkeypatch.setattr(kw, "_KanbanDispatcher", _SpawningNothingDispatcher)
    real_sleep = asyncio.sleep
    monkeypatch.setattr(kw.asyncio, "sleep", lambda _s: real_sleep(0))
    runner = _runner(monkeypatch, home)

    seen: dict = {"rounds": 0}

    async def _counted_sleep(interval):
        seen["rounds"] += 1
        if seen["rounds"] >= 9:
            runner._running = False

    runner._sleep_between_ticks = _counted_sleep
    caplog.set_level(logging.INFO, logger=kwd.logger.name)
    asyncio.run(runner._kanban_dispatcher_watcher())

    stuck = [r.getMessage() for r in caplog.records if "dispatcher stuck" in r.getMessage()]
    assert stuck, stuck
    assert "Check profile health (venv, PATH, credentials)" in stuck[0], stuck[0]
    assert not [r for r in caplog.records if "dispatcher at capacity" in r.getMessage()]


def test_a_cross_board_cap_reports_the_queue_waiting_on_another_board(kanban_home):
    """A ``host``/``lane`` cap binds every board, so the queue it blocks is
    cross-board too — but the hold line counted only its OWN store: 699
    consecutive capacity lines read ``0 ready waiting`` while 10+ cards waited
    on the default board (t_2c3f46a3 leg e, 2026-12-18). A tick holding on a
    board whose own queue is empty must still print the depth and age of the
    work the cap is actually blocking.
    """
    kb.create_board("idle-holder")
    conn = kbc.connect(board="idle-holder")
    try:
        # Two live claims on the idle board pin the host cap of 2.
        a = kb.create_task(conn, title="holder-a", assignee="alice")
        b = kb.create_task(conn, title="holder-b", assignee="bob")
        first = kbd.dispatch_once(conn, board="idle-holder",
                                  spawn_fn=_spawn_returning(os.getpid()), max_in_progress=2)
        assert len(first.spawned) == 2, first.spawned
        # The waiting work sits on a DIFFERENT board; this board's queue is empty.
        dconn = kbc.connect()
        waiting = kb.create_task(dconn, title="waiting-elsewhere", assignee="carol")
        dconn.close()
        res = kbd.dispatch_once(conn, board="idle-holder",
                                spawn_fn=_never_spawned(), max_in_progress=2)
        assert res.spawned == []
        hold = res.capacity_hold
        assert hold is not None and hold.scope == "host", hold
        assert hold.ready_depth == 1, (
            hold.ready_depth, "the host hold must count the cross-board queue")
        assert hold.ready_oldest_age_s is not None
        benign, line = kbd.capacity_verdict([res])
        assert "1 ready waiting (oldest " in line, line
        assert a in line and b in line, line
    finally:
        conn.close()
