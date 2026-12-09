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


# ---------------------------------------------------------------------------
# 4. Reclaim TIMING: capacity a board frees inside its own tick must be
#    ranked for, not self-refilled by that board.
#
#    ``dispatch_once`` reclaims first (``kanban_db_dispatch.py:2246``) and only
#    then computes the spawn budget (``:2257``), so a board that frees a slot
#    during its own reclaim refills it there — while the host-fair board order
#    was already fixed from a running count the reclaim just invalidated. Not
#    hypothetical: the 2026-12-09 gateway log shows 4 of 28 spawning ticks with
#    one board reporting ``spawned=1`` beside ``crashed=1..2``, including the
#    07:56:08 boot tick where a pri-3 card on ``default`` took a slot that a
#    pri-4 card on ``oneup-erpnext-later-beta-prep`` was waiting for.
# ---------------------------------------------------------------------------


def _requeue_me_broken_claim(conn, tid):
    """Force a task into ``running`` with a claim its dead worker never
    released, so the reclaim phase requeues it — the same shape
    ``tests/gateway/test_kanban_reconcile_orphans.py`` plants."""
    conn.execute(
        "UPDATE tasks SET status='running', claim_lock=NULL, claim_expires=NULL, "
        "worker_pid=NULL WHERE id=?",
        (tid,),
    )
    conn.commit()


def test_slot_freed_by_a_boards_own_reclaim_is_ranked_not_self_refilled(kanban_home):
    """``default`` holds a zombie (running, claim abandoned) plus a pri-3 card;
    ``alpha`` holds an older pri-4 card; host cap 1.

    Discriminating by construction. Without the preflight reclaim the ranking
    is computed while the zombie still counts as running, so ``alpha`` gets no
    budget at all, and ``default``'s own reclaim then frees a slot that
    ``default`` immediately fills with its pri-3 — the 07:56:08 incident in
    three cards. With the reclaim hoisted ahead of ranking, the freed slot is
    ranked and goes to the pri-4 card.
    """
    kb.create_board("alpha")
    now = int(time.time())
    with kbc.connect(board="alpha") as conn:
        alpha_id = _plant(conn, "older pri-4 on another board", priority=4,
                          created_at=now - 1000)
    with kbc.connect(board="default") as conn:
        zombie = _plant(conn, "running with an abandoned claim", priority=1,
                        created_at=now - 2000)
        _requeue_me_broken_claim(conn, zombie)
        default_id = _plant(conn, "pri-3 on default", priority=3, created_at=now)

    spawns: list = []
    dispatcher = kwd._KanbanDispatcher(kb, _settings(max_in_progress=1))
    dispatcher.tick_once(spawn_fn=_fake_spawn_factory(spawns))

    assert spawns == [alpha_id], (
        "a board refilled the slot its own reclaim freed "
        f"(pre-fix shape: default's pri-3 {default_id} won over alpha's "
        f"pri-4 {alpha_id}); spawns={spawns}"
    )
    # The reclaim really ran: the zombie is back in the lane, unclaimed, and
    # default's lower card waits for the next tick instead of stealing this one.
    assert _task_state("default", zombie) == ("ready", None)
    assert _task_state("default", default_id) == ("ready", None)


def test_preflight_reclaim_frees_capacity_without_claiming_or_spawning(kanban_home):
    """The preflight must be reclaim-only: it may requeue a zombie, but it must
    not claim or spawn anything, or it would steal the tick's own dispatch."""
    kb.create_board("alpha")
    with kbc.connect(board="default") as conn:
        zombie = _plant(conn, "running with an abandoned claim", priority=1)
        _requeue_me_broken_claim(conn, zombie)
        waiting = _plant(conn, "pri-2 waiting", priority=2)

    dispatcher = kwd._KanbanDispatcher(kb, _settings(max_in_progress=1))
    pre = dispatcher.preflight_reclaim()

    assert _task_state("default", zombie)[0] == "ready"
    assert _task_state("default", waiting) == ("ready", None)
    assert all(not getattr(res, "spawned", []) for _slug, res in pre if res is not None)


def test_new_phases_are_skipped_when_boards_do_not_contend(kanban_home, monkeypatch):
    """Uncapped ticks and single-board ticks must not pay for the preflight or
    the inversion recorder at all — their dispatch behaviour is unchanged."""
    kb.create_board("alpha")
    calls = []
    for label, settings, slugs in (
        ("uncapped", _settings(max_in_progress=None), None),
        ("single-board", _settings(max_in_progress=1), ["default"]),
    ):
        dispatcher = kwd._KanbanDispatcher(kb, settings)
        monkeypatch.setattr(dispatcher, "preflight_reclaim",
                            lambda: calls.append("preflight"))
        monkeypatch.setattr(dispatcher, "_record_fairness_inversions",
                            lambda results: calls.append("inversions"))
        if slugs is not None:
            monkeypatch.setattr(dispatcher, "_board_slugs", lambda s=slugs: s)
        dispatcher.tick_once(spawn_fn=_fake_spawn_factory([]))
        assert calls == [], f"{label} tick ran the contended-path phases: {calls}"


def test_inversion_is_recorded_when_a_boards_best_card_is_refused(
    kanban_home, monkeypatch
):
    """The accepted board-granularity limitation, measured rather than assumed.

    ``default`` ranks first on a pri-10 card the lane loop refuses (no such
    profile), then spawns its own pri-2, while ``alpha``'s pri-5 goes unserved.
    That outcome is legitimate under board-granularity ranking, but it is the
    'a lower card won' case — so the tick must say so out loud.

    The emission is captured by swapping the module logger, not with ``caplog``:
    no ``gateway.*`` record reaches the root handler in this environment (the
    tick's own ``kanban dispatcher [default]: spawned=1`` line is absent from
    ``caplog.text`` too), so a caplog-based assertion here would pass only by
    accident — or fail while the code is actually fine.
    """
    from hermes_cli import profiles
    monkeypatch.setattr(profiles, "profile_exists", lambda name: name != "ghost")
    kb.create_board("alpha")
    now = int(time.time())
    with kbc.connect(board="default") as conn:
        _plant(conn, "pri-10 on a missing profile", assignee="ghost", priority=10,
               created_at=now - 3000)
        low_id = _plant(conn, "pri-2 spawnable on default", priority=2,
                        created_at=now - 1000)
    with kbc.connect(board="alpha") as conn:
        _plant(conn, "pri-5 on another board", priority=5, created_at=now - 2000)

    lines: list[str] = []

    class _RecordingLogger:
        def _emit(self, prefix, msg, *args):
            lines.append(f"{prefix}{msg % args if args else msg}")

        def info(self, msg, *args):
            self._emit("", msg, *args)

        def debug(self, msg, *args):
            self._emit("DEBUG: ", msg, *args)

        def warning(self, msg, *args):
            self._emit("WARN: ", msg, *args)

        def exception(self, msg, *args):
            self._emit("EXC: ", msg, *args)

    monkeypatch.setattr(kwd, "logger", _RecordingLogger())

    spawns: list = []
    dispatcher = kwd._KanbanDispatcher(kb, _settings(max_in_progress=1))
    dispatcher.tick_once(spawn_fn=_fake_spawn_factory(spawns))

    assert spawns == [low_id], f"expected the refused top card to fall through: {spawns}"
    text = "\n".join(lines)
    assert "fairness inversion" in text, f"recorder never spoke; tick log lines: {text}"
    assert "pri-5" in text and "alpha" in text, text
    assert "fairness inversion check failed" not in text, text


