"""A minutes-deadline card must not wait behind multi-hour runs at a full host cap.

Measured harm (t_4600783e, 2026-12-09, twice in one day). Admission returned
``False`` once ``total_running >= max_in_progress`` whatever the card's priority,
because priority only orders the ready queue and never preempts a running worker:

* ``t_48217194`` (pri 100, URGENT DELETE of an employee-facing Slack post) sat
  ``ready`` with 0 runs for ~24 min while every slot was held by runs 3-6 h long.
  The deletion only happened because the slack-delete-verifier cron sent @1up a
  direct order; the card's first run was claimed at 18:42, 16 min AFTER the
  deletion had already landed.
* ``t_0dddad0c`` (pri 100, URGENT POS) needed a manual claim from 17:06 to 17:32.

The doctrine stopgap (``kanban-orchestrator`` 3.25.0: "a minutes-deadline card
does not wait on a full pool") sends the action straight to the owner and keeps
the card as the record — correct, but it only works when the creator remembers
the rule. This is the mechanism fix: up to ``kanban.urgent_burst`` extra slots
above ``kanban.max_in_progress``, reservable ONLY by a card explicitly flagged
``urgent`` (or at/above ``kanban.urgent_priority`` when an operator opts a band
in), and never by preempting or killing a running worker.

Abuse bound, from the live priority census on 2026-12-10: standing high-priority
work already occupies the 100+ band (``oneup-erpnext-beta11-go`` carries
priorities 130/133/134; the default board a single 100), so a priority threshold
alone would hand the burst lane to a weeks-old push card. The shipped default
therefore qualifies on the explicit flag only (``urgent_priority: 0``), and the
ceiling is ``max_in_progress + urgent_burst`` — a fully-flagged board still gets
at most the configured extra slots, never more. The per-profile cap, the board
cap, the memory-pressure guard and every respawn guard keep binding inside the
lane, and each of those is asserted below.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import profiles


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty board."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    # Synthetic assignees ("alice") have no profile directory on disk; without
    # this the dispatcher buckets them as a nonspawnable control-plane lane.
    monkeypatch.setattr(profiles, "profile_exists", lambda name: True)
    kb.init_db()
    return home


@pytest.fixture
def conn(kanban_home):
    connection = kbc.connect()
    try:
        yield connection
    finally:
        connection.close()


def _spawn_returning(pid: int, seen: list):
    def _spawn(task, workspace_path, board=None):
        seen.append(task.id)
        return pid
    return _spawn


def _no_spawn(seen: list):
    def _spawn(task, workspace_path, board=None):
        seen.append(task.id)
        return 4242
    return _spawn


def _fill(conn, n: int, *, cap: int = 2, assignees=None) -> list[str]:
    """``n`` REAL running claims made by the shipped claim path with a live
    worker pid, so they hold slots and measure alive. Holders are built by
    dispatching, not by hand-writing rows, exactly like the capacity-hold
    fixtures (t_568f2370): lock, pid, start fingerprint, heartbeat all written
    by the code that later reads them back."""
    assignees = assignees or [f"holder{i}" for i in range(n)]
    ids = [
        kb.create_task(conn, title=f"holder-{i}", assignee=name)
        for i, name in enumerate(assignees)
    ]
    res = kbd.dispatch_once(
        conn, spawn_fn=_spawn_returning(os.getpid(), []),
        max_in_progress=cap, urgent_burst=0,
    )
    assert sorted(t for t, _a, _w in res.spawned) == sorted(ids), res.spawned
    return ids


def _ready(conn, title: str, *, assignee: str = "alice", priority: int = 0, urgent: bool = False) -> str:
    return kb.create_task(
        conn, title=title, assignee=assignee, priority=priority, urgent=urgent,
    )


def _status(conn, task_id: str) -> str:
    return conn.execute("SELECT status FROM tasks WHERE id = ?", (task_id,)).fetchone()[0]


def _event_kinds(conn, task_id: str, kind: str) -> list[str]:
    return [r["kind"] for r in conn.execute(
        "SELECT kind FROM task_events WHERE task_id = ? AND kind = ?", (task_id, kind),
    )]


def _tick(conn, *, cap=2, max_spawn=None, burst=1, threshold=0, per_profile=None, seen=None):
    seen = seen if seen is not None else []
    res = kbd.dispatch_once(
        conn, spawn_fn=_no_spawn(seen),
        max_spawn=max_spawn, max_in_progress=cap,
        max_in_progress_per_profile=per_profile,
        urgent_burst=burst, urgent_priority=threshold,
    )
    return res, seen


# ---------------------------------------------------------------------------
# 1. The gap: at a full cap an urgent card gets in, ordinary work does not
# ---------------------------------------------------------------------------


def test_at_cap_ordinary_work_is_still_held(conn):
    """Base behaviour that must not regress: cap full, nothing urgent → no spawn."""
    _fill(conn, 2)
    waiting = _ready(conn, "ordinary")
    res, seen = _tick(conn)
    assert seen == [], res
    assert _status(conn, waiting) == "ready"
    assert res.capacity_hold is not None and res.capacity_hold.scope == "host"


def test_at_cap_an_urgent_card_is_admitted_into_the_burst(conn):
    """The measured defect: this is the tick that produced no spawn for ~24 min
    while t_48217194's employee-facing Slack post stayed up."""
    _fill(conn, 2)
    urgent = _ready(conn, "urgent-delete-slack-post", urgent=True)
    res, seen = _tick(conn)
    assert seen == [urgent]
    assert _status(conn, urgent) == "running"
    assert res.capacity_hold is None
    assert res.urgent_lane is not None
    assert res.urgent_lane.burst == 1
    assert urgent in res.urgent_lane.admitted


def test_burst_is_not_exceeded(conn):
    """``urgent_burst: 1`` buys ONE extra slot: a second urgent card waits."""
    _fill(conn, 2)
    first = _ready(conn, "urgent-a", priority=50, urgent=True)
    second = _ready(conn, "urgent-b", priority=10, urgent=True)
    res, seen = _tick(conn)
    assert seen == [first], "one burst slot must admit exactly one card"
    assert _status(conn, second) == "ready"

    # Next tick: the burst slot is now occupied, so nothing further gets in.
    res2, seen2 = _tick(conn)
    assert seen2 == [], res2
    assert _status(conn, second) == "ready"
    assert res2.capacity_hold is not None and res2.capacity_hold.scope == "host"
    assert res2.urgent_lane is not None and res2.urgent_lane.used == 1


def test_burst_never_preempts_a_running_worker(conn):
    """Admission is additive: existing holders keep their claims and their pids."""
    holders = _fill(conn, 2)
    _ready(conn, "urgent", urgent=True)
    _tick(conn)
    for tid in holders:
        assert _status(conn, tid) == "running"


def test_priority_alone_does_not_open_the_burst_by_default(conn):
    """Live census: 130/133/134 on oneup-erpnext-beta11-go are standing push
    cards. A number in the 100 band must not buy a burst slot by itself."""
    _fill(conn, 2)
    p100 = _ready(conn, "standing-push-card", priority=100)
    _tick(conn, threshold=0)
    assert _status(conn, p100) == "ready"


def test_configured_priority_threshold_opts_a_band_in(conn):
    _fill(conn, 2)
    over = _ready(conn, "above-threshold", priority=200)
    under = _ready(conn, "below-threshold", priority=100)
    _tick(conn, threshold=200)
    assert _status(conn, over) == "running"
    assert _status(conn, under) == "ready"


def test_urgent_burst_zero_disables_the_lane(conn):
    _fill(conn, 2)
    urgent = _ready(conn, "urgent", urgent=True)
    res, seen = _tick(conn, burst=0)
    assert seen == []
    assert res.urgent_lane is None
    assert _status(conn, urgent) == "ready"


# ---------------------------------------------------------------------------
# 2. Guards that must keep binding inside the lane
# ---------------------------------------------------------------------------


def test_burst_still_respects_the_per_profile_cap(conn):
    _fill(conn, 2, assignees=["alice", "bob"])
    urgent = _ready(conn, "urgent", assignee="alice", urgent=True)
    res, seen = _tick(conn, per_profile=1)
    assert seen == []
    assert _status(conn, urgent) == "ready"
    assert (urgent, "alice", 1) in res.skipped_per_profile_capped


def test_burst_still_respects_the_board_cap(conn):
    """``max_spawn`` is a per-board bound; the lane lifts the HOST cap only."""
    _fill(conn, 2)
    urgent = _ready(conn, "urgent", urgent=True)
    res, seen = _tick(conn, max_spawn=2)
    assert seen == []
    assert res.capacity_hold is not None and res.capacity_hold.scope == "board"
    assert _status(conn, urgent) == "ready"


def test_burst_still_respects_memory_pressure(conn, monkeypatch):
    _fill(conn, 2)
    monkeypatch.setattr(kbd, "_memory_pressure_level", lambda: "critical")
    urgent = _ready(conn, "urgent", urgent=True)
    res, seen = _tick(conn)
    assert seen == []
    assert res.memory_pressure == "critical"
    assert _status(conn, urgent) == "ready"


def test_burst_is_not_spent_on_a_respawn_guarded_card(conn):
    """A guarded urgent card must not consume the slot and then strand the lane."""
    _fill(conn, 2)
    urgent = _ready(conn, "urgent", urgent=True)
    now = int(time.time())
    with conn:
        run_id = conn.execute(
            "INSERT INTO task_runs (task_id, profile, status, started_at, ended_at, "
            "outcome, error) VALUES (?, 'alice', 'finished', ?, ?, 'failed', ?)",
            (urgent, now - 60, now - 30, "quota exceeded"),
        ).lastrowid
        conn.execute(
            "UPDATE tasks SET last_failure_error = 'quota exceeded', "
            "consecutive_failures = 1 WHERE id = ?", (urgent,),
        )
    assert run_id
    res, seen = _tick(conn)
    assert seen == [], "a guarded card must not burn the burst slot"
    assert res.respawn_guarded and res.respawn_guarded[0][0] == urgent
    assert res.respawn_guarded[0][1] == "blocker_auth"
    assert _status(conn, urgent) == "ready"


def test_urgent_lane_ignores_non_urgent_rows_entirely(conn):
    """Ordering must not let a high-priority ordinary card slip into the burst
    slot while a lower-priority urgent card waits."""
    _fill(conn, 2)
    ordinary_top = _ready(conn, "ordinary-top", priority=90)
    urgent_low = _ready(conn, "urgent-low", priority=1, urgent=True)
    res, seen = _tick(conn)
    assert seen == [urgent_low], res
    assert _status(conn, ordinary_top) == "ready"


# ---------------------------------------------------------------------------
# 3. Visibility: the event, the burst state, the suppression summary
# ---------------------------------------------------------------------------


def test_burst_admission_writes_a_distinct_event(conn):
    _fill(conn, 2)
    urgent = _ready(conn, "urgent", urgent=True)
    _tick(conn)
    assert _event_kinds(conn, urgent, "urgent_burst_admitted") == ["urgent_burst_admitted"]


def test_suppression_summary_names_the_burst_state(conn):
    """A stuck-tick line over a full pool must distinguish "burst free, nothing
    urgent" from "burst exhausted" — otherwise "at capacity" gets re-investigated
    (the t_568f2370 lesson, applied to the new lane)."""
    _fill(conn, 2)
    _ready(conn, "ordinary")
    res, _ = _tick(conn)
    line = kbd.describe_suppression([res])
    assert "at_capacity=" in line, line
    assert "urgent_burst" in line, line

    # Occupy the burst slot with a real urgent worker, then hold a tick.
    urgent = _ready(conn, "urgent", urgent=True)
    _tick(conn)
    assert _status(conn, urgent) == "running"
    _fill(conn, 0)
    res2, _ = _tick(conn)
    line2 = kbd.describe_suppression([res2])
    assert "urgent_burst" in line2, line2
    assert "1/1" in line2, line2


# ---------------------------------------------------------------------------
# 4. Config surface, schema migration, and the flag's durability
# ---------------------------------------------------------------------------


def test_urgent_config_parsing(monkeypatch):
    import hermes_cli.config as cfgmod

    for config, expected in [
        ({"kanban": {"urgent_burst": 2}}, 2),
        ({"kanban": {"urgent_burst": "3"}}, 3),
        ({"kanban": {"urgent_burst": 0}}, 0),
        ({"kanban": {"urgent_burst": -2}}, 0),
        ({"kanban": {"urgent_burst": "lots"}}, None),
        ({"kanban": {}}, None),
        ({}, None),
    ]:
        monkeypatch.setattr(cfgmod, "load_config_readonly", lambda c=config: c)
        assert kbd.configured_urgent_burst() == expected, config

    for config, expected in [
        ({"kanban": {"urgent_priority": 200}}, 200),
        ({"kanban": {"urgent_priority": 0}}, 0),
        ({"kanban": {"urgent_priority": -1}}, 0),
        ({"kanban": {"urgent_priority": "high"}}, None),
        ({}, None),
    ]:
        monkeypatch.setattr(cfgmod, "load_config_readonly", lambda c=config: c)
        assert kbd.configured_urgent_priority() == expected, config


def test_shipped_defaults(kanban_home, monkeypatch):
    """burst 1 (harmless while nothing is flagged), priority band off (opt-in):
    an upgrade changes nothing for the cards already on the boards."""
    import hermes_cli.config as cfgmod
    monkeypatch.setattr(cfgmod, "load_config_readonly", lambda: {})
    assert kbd.resolve_urgent_burst() == 1
    assert kbd.resolve_urgent_priority() == 0


def test_urgent_flag_roundtrips_and_is_settable(conn):
    flagged = _ready(conn, "flagged", urgent=True)
    plain = _ready(conn, "plain")
    assert kb.get_task(conn, flagged).urgent is True
    assert kb.get_task(conn, plain).urgent is False
    with conn:
        kb.set_task_urgent(conn, plain, urgent=True)
    assert kb.get_task(conn, plain).urgent is True
    with conn:
        kb.set_task_urgent(conn, flagged, urgent=False)
    assert kb.get_task(conn, flagged).urgent is False


def test_legacy_board_without_the_column_fails_closed(conn, kanban_home):
    """A board seeded before the column existed must keep dispatching normally
    and simply have no urgent work, rather than erroring every tick."""
    _fill(conn, 2)
    ordinary = _ready(conn, "ordinary")
    with conn:
        conn.execute("ALTER TABLE tasks DROP COLUMN urgent")
    res, seen = _tick(conn)
    assert seen == []
    assert res.capacity_hold is not None and res.capacity_hold.scope == "host"
    assert _status(conn, ordinary) == "ready"


def test_migration_adds_the_column_to_a_legacy_board(conn, kanban_home):
    with conn:
        conn.execute("ALTER TABLE tasks DROP COLUMN urgent")
    conn.close()
    kbc.init_db()
    with kbc.connect_closing() as fresh:
        cols = {r["name"] for r in fresh.execute("PRAGMA table_info(tasks)")}
        assert "urgent" in cols
        fresh.execute("SELECT urgent FROM tasks").fetchall()


# ---------------------------------------------------------------------------
# 5. The free-slot path is untouched
# ---------------------------------------------------------------------------


def test_free_slot_path_is_unchanged(conn):
    _fill(conn, 1, cap=2)
    ordinary = _ready(conn, "ordinary")
    res, seen = _tick(conn)
    assert seen == [ordinary]
    assert res.urgent_lane is None
    assert res.capacity_hold is None


# ---------------------------------------------------------------------------
# 6. Boot announcement (visibility), and its contract with the cap-change log
# ---------------------------------------------------------------------------


def _boot_lines(caplog, cfg) -> list[str]:
    from gateway import kanban_watchers_dispatcher as gwd

    with caplog.at_level(logging.INFO):
        gwd._resolve_dispatcher_settings(cfg, kb)
    return [
        record.getMessage()
        for record in caplog.records
        if "urgent admission lane" in record.getMessage()
    ]


def test_boot_announces_the_lane_by_its_own_knob(caplog):
    """Startup logs must state that the lane is open and which knob set it, so
    an operator never has to read code to know the host runs above its cap."""
    lines = _boot_lines(caplog, {"urgent_burst": 2})
    assert len(lines) == 1, lines
    assert "kanban.urgent_burst=2" in lines[0]


def test_closed_lane_logs_no_boot_line(caplog):
    """The default host (burst 0) logs nothing about a lane it does not have."""
    assert _boot_lines(caplog, {"urgent_burst": 0}) == []


def test_boot_line_stays_out_of_the_cap_change_log_filter(caplog):
    """The lane's boot line must never contain the literal ``max_in_progress``.

    ``tests/gateway/test_kanban_dispatcher_live_caps.py`` asserts the exact set
    of cap-related boot lines by filtering captured records on that substring.
    A lane line caught by that filter reads as a cap change that never happened:
    on the first revision of this patch that wording cost exactly one new
    failure in the base-vs-patch differential (it passed in the shared home,
    where an older checkout shadowed the module, and only showed under a
    hermetic run). Locking the wording here fixes the producing cause and keeps
    both tests asserting their own truth, instead of one editing the other.
    """
    assert "max_in_progress" not in _boot_lines(caplog, {"urgent_burst": 1})[0]


def _clamp_lines(caplog, cfg) -> list[tuple[int, str]]:
    from gateway import kanban_watchers_dispatcher as gwd

    with caplog.at_level(logging.INFO):
        gwd._resolve_dispatcher_settings(cfg, kb)
    return [
        (record.levelno, record.getMessage())
        for record in caplog.records
        if "burst ceiling" in record.getMessage()
    ]


def test_burst_above_the_shipped_ceiling_says_so_at_boot(caplog):
    """A configured knob the shipped ceiling silently halves must be reported.

    t_a4b87a6a (2026-12-18 finding, closure audit 2026-12-23): the capacity
    lane set ``kanban.urgent_burst: 20`` expecting twenty above-cap slots;
    ``URGENT_BURST_MAX`` resolves that to 4 and the boot line announced
    ``kanban.urgent_burst=4`` as if 4 had been configured. The lane's effective
    width disagreed with the operator knob by 5x and nothing named the reason —
    the same report-honesty defect as the old ``[N above cap via urgent burst]``
    line, just on the config side. The clamp itself stays (it bounds host
    oversubscription above the cap); what was missing was the sentence.
    """
    over = kbd.URGENT_BURST_MAX + 16
    lines = _clamp_lines(caplog, {"urgent_burst": over})
    assert len(lines) == 1, lines
    level, msg = lines[0]
    assert level == logging.WARNING, msg
    assert str(over) in msg and str(kbd.URGENT_BURST_MAX) in msg
    assert str(kbd.URGENT_BURST_MAX) in msg  # effective width stated
    # Cap-change filter contract: this warning must not read as a cap change.
    assert "max_in_progress" not in msg


def test_burst_within_the_ceiling_logs_no_clamp_warning(caplog):
    """A knob the ceiling does not touch must stay quiet — no warning theater."""
    assert _clamp_lines(caplog, {"urgent_burst": 2}) == []
    assert _clamp_lines(caplog, {"urgent_burst": kbd.URGENT_BURST_MAX}) == []
    assert _clamp_lines(caplog, {}) == []
