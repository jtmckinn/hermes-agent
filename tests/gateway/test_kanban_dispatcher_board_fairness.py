"""Host-cap fairness ACROSS boards: the board holding the best-ranked card
takes the freed slot — not the board enumerated first.

``kanban.max_in_progress`` is a HOST cap (``count_running_tasks_other_boards``),
but ``tick_once`` dispatched boards in ``_board_slugs()`` order, which is
always ``default`` first. Whenever a slot freed, ``default`` took it if it had
any spawnable card at all — whatever that card's priority or age — and every
later board starved (measured 2026-12-08: ``oneup-erpnext-later-beta-prep``
with 0 run starts for 7h while ``default`` started ~12 runs, including pri-0
cards created hours later).

Contract proven here:

1. With a shared host cap, board order follows global priority-then-age at
   board granularity: an older-but-higher-priority card on a later board wins
   the next free slot over a newer, lower-priority card on ``default``
   (the card from the incident).
2. ``default`` still wins when its card IS the global best (this is fairness,
   not anti-default rotation).
3. Single-board and uncapped ticks keep the exact old enumeration order.
4. A board whose candidate peek fails ranks last without bricking the tick.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from gateway import kanban_watchers_dispatcher as kwd
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty kanban DB and deterministic gates."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    from hermes_cli import profiles
    monkeypatch.setattr(profiles, "profile_exists", lambda name: True)
    # Deterministic spawn tier: the real host's memory pressure must not
    # decide whether a budgeted spawn happens.
    monkeypatch.setattr(kbd, "_memory_pressure_level", lambda sample=None: "ok")
    return home


def _settings(max_in_progress=None, default_assignee=None):
    return kwd._DispatcherSettings(
        60.0, None, max_in_progress, 2, 0, True, default_assignee, None,
    )


def _fake_spawn_factory(spawns: list):
    def fake_spawn(task, workspace, board=None):
        spawns.append(task.id)
        return 42
    return fake_spawn


def _plant(conn, title, *, assignee="alice", priority=0, created_at=None, status=None):
    """Create a task with an explicit age (second-granularity determinism)."""
    tid = kb.create_task(conn, title=title, assignee=assignee, priority=priority)
    with kb.write_txn(conn):
        if created_at is not None:
            conn.execute("UPDATE tasks SET created_at = ? WHERE id = ?", (created_at, tid))
        if status is not None:
            conn.execute("UPDATE tasks SET status = ? WHERE id = ?", (status, tid))
    return tid


def _task_state(board, task_id):
    with kbc.connect(board=board) as conn:
        row = conn.execute(
            "SELECT status, claim_lock FROM tasks WHERE id = ?", (task_id,)
        ).fetchone()
    return row["status"], row["claim_lock"]


# ---------------------------------------------------------------------------
# 1. The incident shape: another board's better card wins the next free slot
# ---------------------------------------------------------------------------


def test_other_boards_better_card_wins_the_next_free_slot(kanban_home):
    """``default`` holds a pri-0 card NEWER than a pri-3 card on ``alpha``;
    the host cap frees one slot (cap 1, nothing running) — ``alpha``'s card
    must win it, not ``default``'s."""
    kb.create_board("alpha")
    now = int(time.time())
    with kbc.connect(board="alpha") as conn:
        alpha_id = _plant(conn, "older pri-3 on another board", priority=3,
                          created_at=now - 1000)
    with kbc.connect(board="default") as conn:
        default_id = _plant(conn, "newer pri-0 on default", priority=0,
                            created_at=now)

    spawns: list = []
    dispatcher = kwd._KanbanDispatcher(kb, _settings(max_in_progress=1))
    results = dispatcher.tick_once(spawn_fn=_fake_spawn_factory(spawns))

    assert [slug for slug, _res in results] == ["alpha", "default"]
    assert spawns == [alpha_id]
    # The lower-ranked default card waits: still ready, never claimed.
    assert _task_state("default", default_id) == ("ready", None)


def test_review_lane_candidate_outranks_another_boards_ready_lane(kanban_home):
    """The board whose best card is the globally-best one dispatches first
    even when that card sits in the review lane."""
    kb.create_board("alpha")
    now = int(time.time())
    with kbc.connect(board="alpha") as conn:
        alpha_id = _plant(conn, "pri-3 review on another board", priority=3,
                          created_at=now - 1000, status="review")
    with kbc.connect(board="default") as conn:
        _plant(conn, "newer pri-0 on default", priority=0, created_at=now)

    spawns: list = []
    dispatcher = kwd._KanbanDispatcher(kb, _settings(max_in_progress=1))
    results = dispatcher.tick_once(spawn_fn=_fake_spawn_factory(spawns))

    assert [slug for slug, _res in results] == ["alpha", "default"]
    assert spawns == [alpha_id]


def test_default_still_wins_when_its_card_is_the_global_best(kanban_home):
    """Fairness, not rotation: when ``default`` holds the highest-ranked card
    it keeps taking the freed slot, exactly as before."""
    kb.create_board("alpha")
    now = int(time.time())
    with kbc.connect(board="alpha") as conn:
        _plant(conn, "older pri-3 on another board", priority=3, created_at=now - 1000)
    with kbc.connect(board="default") as conn:
        default_id = _plant(conn, "higher pri-5 on default", priority=5, created_at=now)

    spawns: list = []
    dispatcher = kwd._KanbanDispatcher(kb, _settings(max_in_progress=1))
    results = dispatcher.tick_once(spawn_fn=_fake_spawn_factory(spawns))

    assert [slug for slug, _res in results] == ["default", "alpha"]
    assert spawns == [default_id]


def test_age_breaks_priority_ties_across_boards(kanban_home):
    """Equal priority: the older card's board dispatches first; exact ties
    fall back to the old enumeration order (determinism, no coin flips)."""
    kb.create_board("alpha")
    now = int(time.time())
    with kbc.connect(board="alpha") as conn:
        alpha_id = _plant(conn, "older equal-priority card", priority=2,
                          created_at=now - 1000)
    with kbc.connect(board="default") as conn:
        default_id = _plant(conn, "newer equal-priority card", priority=2, created_at=now)

    spawns: list = []
    dispatcher = kwd._KanbanDispatcher(kb, _settings(max_in_progress=1))
    results = dispatcher.tick_once(spawn_fn=_fake_spawn_factory(spawns))

    assert [slug for slug, _res in results] == ["alpha", "default"]
    assert spawns == [alpha_id]

    # Exact (priority, created_at) tie → enumeration order: default first.
    with kbc.connect(board="default") as conn:
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET created_at = ? WHERE id = ?",
                         (now - 1000, default_id))
    spawns2: list = []
    dispatcher2 = kwd._KanbanDispatcher(kb, _settings(max_in_progress=2))
    results2 = dispatcher2.tick_once(spawn_fn=_fake_spawn_factory(spawns2))
    assert [slug for slug, _res in results2] == ["default", "alpha"]


# ---------------------------------------------------------------------------
# 2. Non-regression: single-board and uncapped ticks are the old loop
# ---------------------------------------------------------------------------


def test_single_board_tick_behaves_as_before(kanban_home):
    """One board: old enumeration order, old priority-then-age lane order,
    old cap semantics — nothing about the single-board path moved."""
    now = int(time.time())
    with kbc.connect(board="default") as conn:
        hi = _plant(conn, "pri 5", priority=5, created_at=now)
        old_lo = _plant(conn, "pri 3 older", priority=3, created_at=now - 100)
        _plant(conn, "pri 3 newer", priority=3, created_at=now - 50)

    spawns: list = []
    dispatcher = kwd._KanbanDispatcher(kb, _settings(max_in_progress=2))
    results = dispatcher.tick_once(spawn_fn=_fake_spawn_factory(spawns))

    assert [slug for slug, _res in results] == ["default"]
    assert spawns == [hi, old_lo]  # priority DESC, then age ASC, cap 2


def test_uncapped_tick_keeps_enumeration_order(kanban_home):
    """No host cap → no cross-board contention → the tick dispatches in the
    plain enumeration order with a better card waiting on the later board."""
    kb.create_board("alpha")
    now = int(time.time())
    with kbc.connect(board="alpha") as conn:
        _plant(conn, "pri-3 on another board", priority=3, created_at=now - 1000)
    with kbc.connect(board="default") as conn:
        _plant(conn, "pri-0 on default", priority=0, created_at=now)

    dispatcher = kwd._KanbanDispatcher(kb, _settings(max_in_progress=None))
    assert dispatcher.ordered_board_slugs() == ["default", "alpha"]


def test_both_boards_spawn_while_budget_remains(kanban_home):
    """The fairness rule must not throttle: with two free host slots and one
    spawnable card on each board, BOTH spawn in one tick."""
    kb.create_board("alpha")
    now = int(time.time())
    with kbc.connect(board="alpha") as conn:
        alpha_id = _plant(conn, "pri-3 on another board", priority=3, created_at=now - 1000)
    with kbc.connect(board="default") as conn:
        default_id = _plant(conn, "pri-0 on default", priority=0, created_at=now)

    spawns: list = []
    dispatcher = kwd._KanbanDispatcher(kb, _settings(max_in_progress=2))
    dispatcher.tick_once(spawn_fn=_fake_spawn_factory(spawns))

    assert spawns == [alpha_id, default_id]


# ---------------------------------------------------------------------------
# 3. Failure path: a broken board ranks last, the tick survives
# ---------------------------------------------------------------------------


def test_unreadable_board_ranks_last_and_the_tick_still_dispatches(kanban_home):
    """A board whose DB cannot be read must not brick the ordering: it ranks
    last (candidate None, fail-open) and the healthy board still spawns."""
    kb.create_board("alpha")
    with kbc.connect(board="alpha"):  # materialise the board DB before corrupting it
        pass
    now = int(time.time())
    board_db = kanban_home / "kanban" / "boards" / "alpha" / "kanban.db"
    assert board_db.exists(), f"board DB not where expected: {board_db}"
    board_db.write_bytes(b"this is not a sqlite database")

    with kbc.connect(board="default") as conn:
        default_id = _plant(conn, "pri-0 on default", priority=0, created_at=now)

    dispatcher = kwd._KanbanDispatcher(kb, _settings(max_in_progress=1))
    assert dispatcher.ordered_board_slugs() == ["default", "alpha"]

    spawns: list = []
    results = dispatcher.tick_once(spawn_fn=_fake_spawn_factory(spawns))
    assert spawns == [default_id]
    # The broken board's own tick fails open to None (quarantine path), it
    # never raises out of the multi-board loop.
    assert dict(results)["alpha"] is None
