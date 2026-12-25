"""Regression tests for #21582 — per-profile concurrency cap in dispatcher.

When ``kanban.max_in_progress_per_profile`` is set, no single profile
gets more than N workers running at once even if the global
``max_in_progress`` cap would allow it. Prevents one profile's local
model / API quota / browser pool from being overwhelmed by a fan-out.
"""
from __future__ import annotations

import os
import tempfile

import pytest


@pytest.fixture()
def isolated_kanban_home_with_profiles(monkeypatch):
    """Spin up a fresh HERMES_HOME with kanban DB + alpha/beta profiles."""
    test_home = tempfile.mkdtemp(prefix="kanban_per_profile_cap_test_")
    for prof in ("alpha", "beta", "default"):
        os.makedirs(os.path.join(test_home, "profiles", prof), exist_ok=True)
        with open(os.path.join(test_home, "profiles", prof, "config.yaml"), "w") as fh:
            fh.write("{}\n")  # identity marker: a bare dir is not a profile
    monkeypatch.setenv("HERMES_HOME", test_home)
    from hermes_cli import kanban_db
    yield kanban_db


def _fake_spawn(*args, **kwargs):
    return 12345


def _spawn_live(*args, **kwargs):
    """A worker pid the crash sweep on a later tick will not reclaim."""
    return os.getpid()




def test_cap_2_balances_two_profiles(isolated_kanban_home_with_profiles):
    """With cap=2: 2 alpha + 2 beta dispatched; remaining 3 alpha + 1 beta
    deferred to skipped_per_profile_capped."""
    kb = isolated_kanban_home_with_profiles
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd
    with kbc.connect_closing() as conn:
        kb.create_board(slug="default", name="Test")
        for i in range(5):
            kb.create_task(conn, title=f"a{i}", assignee="alpha")
        for i in range(3):
            kb.create_task(conn, title=f"b{i}", assignee="beta")
    with kbc.connect_closing() as conn:
        res = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn, dry_run=True,
            max_in_progress_per_profile=2,
        )
    spawn_assignees = [s[1] for s in res.spawned]
    capped_assignees = [c[1] for c in res.skipped_per_profile_capped]
    assert spawn_assignees.count("alpha") == 2
    assert spawn_assignees.count("beta") == 2
    assert capped_assignees.count("alpha") == 3
    assert capped_assignees.count("beta") == 1




def test_capped_tasks_dispatched_on_subsequent_tick(isolated_kanban_home_with_profiles):
    """A task deferred this tick because its profile was at cap should be
    eligible for dispatch on the next tick (after running tasks complete).
    This verifies the cap is per-tick state, not a permanent block."""
    kb = isolated_kanban_home_with_profiles
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd
    with kbc.connect_closing() as conn:
        kb.create_board(slug="default", name="Test")
        [kb.create_task(conn, title=f"a{i}", assignee="alpha") for i in range(3)]

    # First tick: cap=1, only 1 alpha dispatched
    with kbc.connect_closing() as conn:
        res1 = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn, dry_run=False,
            max_in_progress_per_profile=1,
        )
    assert len(res1.spawned) == 1
    assert len(res1.skipped_per_profile_capped) == 2

    # Simulate the running task completing — set it back to done so the
    # 'running' count drops
    spawned_id = res1.spawned[0][0]
    with kbc.connect_closing() as conn:
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET status = 'done', claim_lock = NULL WHERE id = ?",
                (spawned_id,),
            )

    # Second tick: 1 more alpha should now dispatch
    with kbc.connect_closing() as conn:
        res2 = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn, dry_run=False,
            max_in_progress_per_profile=1,
        )
    assert len(res2.spawned) == 1
    assert len(res2.skipped_per_profile_capped) == 1
    assert res2.spawned[0][0] != spawned_id  # different task this time




def _overrides(monkeypatch, value):
    from hermes_cli import config
    monkeypatch.setattr(config, "load_config_readonly",
                        lambda *a, **k: {"kanban": {"max_in_progress_per_profile_overrides": value}})


def _fill(kb, conn, **counts):
    for name, n in counts.items():
        for i in range(n):
            kb.create_task(conn, title=f"{name}{i}", assignee=name)


def test_override_caps_only_the_named_profile(isolated_kanban_home_with_profiles, monkeypatch):
    """alpha uses its override; beta keeps the uniform cap."""
    kb = isolated_kanban_home_with_profiles
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd
    _overrides(monkeypatch, {"alpha": 1})
    with kbc.connect_closing() as conn:
        kb.create_board(slug="default", name="Test")
        _fill(kb, conn, alpha=4, beta=4)
        res = kbd.dispatch_once(conn, spawn_fn=_fake_spawn, dry_run=True, max_in_progress_per_profile=3)
    who = [s[1] for s in res.spawned]
    assert (who.count("alpha"), who.count("beta")) == (1, 3)


def test_override_works_without_a_uniform_cap(isolated_kanban_home_with_profiles, monkeypatch):
    kb = isolated_kanban_home_with_profiles
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd
    _overrides(monkeypatch, {"alpha": 1})
    with kbc.connect_closing() as conn:
        kb.create_board(slug="default", name="Test")
        _fill(kb, conn, alpha=3, beta=3)
        res = kbd.dispatch_once(conn, spawn_fn=_fake_spawn, dry_run=True)
    who = [s[1] for s in res.spawned]
    assert (who.count("alpha"), who.count("beta")) == (1, 3)


def test_override_counts_workers_on_every_board(isolated_kanban_home_with_profiles, monkeypatch):
    """A worker running on another board uses up an override, but not the uniform cap."""
    kb = isolated_kanban_home_with_profiles
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd
    _overrides(monkeypatch, {"alpha": 1})
    kb.create_board(slug="default", name="Test")
    kb.create_board(slug="second", name="Second")
    with kbc.connect_closing(board="second") as conn:
        _fill(kb, conn, alpha=1, beta=1)
        conn.execute("UPDATE tasks SET status = 'running'")
        conn.commit()
    with kbc.connect_closing() as conn:
        _fill(kb, conn, alpha=2, beta=2)
        res = kbd.dispatch_once(conn, spawn_fn=_fake_spawn, dry_run=True, max_in_progress_per_profile=2)
    who = [s[1] for s in res.spawned]
    assert (who.count("alpha"), who.count("beta")) == (0, 2)


@pytest.mark.parametrize("bad", [0, -1, True, 1.5, "2", None])
def test_bad_override_is_ignored(isolated_kanban_home_with_profiles, monkeypatch, bad):
    from hermes_cli import kanban_db_dispatch as kbd
    _overrides(monkeypatch, {"alpha": bad, "beta": 2})
    assert kbd.per_profile_cap_overrides() == {"beta": 2}


# --- t_02893014: cross-board lane-cap census must bind the board that TICKS ---
#
# 2026-12-25 incident (parent t_3dcfda95, @agentops reproduction): lane
# ``hermes-worker`` cap=1 ran TWO live workers. Root/default board claimed its
# card at 05:20:08; the sibling board ticked ~2 s later INSIDE THE SAME gateway
# tick (the board loop is serial and claims are synchronous ``ready -> running``
# writes) and claimed anyway. The census counted status='running' — which a
# claim already sets — but the normal admission path dropped the ``board``
# argument to ``_per_profile_admission_state``, so
# ``_running_on_other_boards`` resolved "current" as the DEFAULT board:
# a non-default board was blind to default-board claims and counted its own
# running rows twice (local query + cross-board sweep). Fix = pass ``board``;
# these tests pin every direction of that census.


def test_second_board_respects_claim_just_made_on_default_board(
    isolated_kanban_home_with_profiles, monkeypatch,
):
    """One gateway tick, two boards, one cap-1 profile: exactly ONE spawn.

    This is the incident shape. The gateway loop dispatches default first, then
    the sibling board; the sibling's census runs AFTER the default board's claim
    is a committed ``running`` row, so it must see it and defer. Red before the
    fix: the sibling census excluded the default board and spawned anyway.
    """
    kb = isolated_kanban_home_with_profiles
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd
    _overrides(monkeypatch, {"alpha": 1})
    kb.create_board(slug="default", name="Test")
    kb.create_board(slug="second", name="Second")
    with kbc.connect_closing(board="default") as conn:
        a0 = kb.create_task(conn, title="a0", assignee="alpha")
    with kbc.connect_closing(board="second") as conn:
        b0 = kb.create_task(conn, title="b0", assignee="alpha")
    # Leg 1: default board ticks first (host-fair order) and claims its card.
    with kbc.connect_closing(board="default") as conn:
        res1 = kbd.dispatch_once(conn, spawn_fn=_fake_spawn, board="default")
    assert [s[0] for s in res1.spawned] == [a0], res1.spawned
    # Leg 2: the sibling board ticks in the same tick; alpha's only slot is
    # already occupied by the committed claim on the default board.
    with kbc.connect_closing(board="second") as conn:
        res2 = kbd.dispatch_once(conn, spawn_fn=_fake_spawn, board="second")
    assert res2.spawned == [], res2.spawned
    # The measured cross-board count must be 1 (the default board's claim),
    # not 0 — the deferred row names the real occupancy it was deferred by.
    assert res2.skipped_per_profile_capped == [(b0, "alpha", 1)], \
        res2.skipped_per_profile_capped


def test_second_board_tick_counts_default_board_holders(
    isolated_kanban_home_with_profiles, monkeypatch,
):
    """``_running_on_other_boards`` must exclude the board that TICKS.

    Unit twin of the incident: with a default-board holder and a second-board
    tick, the holder must be counted and the ticking board must never be
    counted against itself.
    """
    kb = isolated_kanban_home_with_profiles
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd
    kb.create_board(slug="default", name="Test")
    kb.create_board(slug="second", name="Second")
    with kbc.connect_closing(board="default") as conn:
        kb.create_task(conn, title="holder", assignee="alpha")
        conn.execute("UPDATE tasks SET status = 'running'")
        conn.commit()
    with kbc.connect_closing(board="second") as conn:
        kb.create_task(conn, title="mine", assignee="alpha")
        conn.execute("UPDATE tasks SET status = 'running'")
        conn.commit()
    counts = kbd._running_on_other_boards({"alpha"}, "second")
    assert counts.get("alpha", 0) == 1, counts  # default's holder, not second's own


def test_second_board_does_not_double_count_its_own_running_workers(
    isolated_kanban_home_with_profiles, monkeypatch,
):
    """Cap 2, one own-board runner, one ready card on the same board: spawn.

    The mirror leg of the same dropped argument: without ``board``, the tick
    counted its own running row twice (2 >= cap) and deferred a card that had
    a free lane slot. Red before the fix.
    """
    kb = isolated_kanban_home_with_profiles
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd
    _overrides(monkeypatch, {"alpha": 2})
    kb.create_board(slug="default", name="Test")
    kb.create_board(slug="second", name="Second")
    with kbc.connect_closing(board="second") as conn:
        kb.create_task(conn, title="running-mine", assignee="alpha")
        # Real claim (lock + live pid), so the reclaim phase keeps it running
        # and the census reads a genuine own-board holder.
        res0 = kbd.dispatch_once(
            conn, spawn_fn=_spawn_live, board="second", max_in_progress=10,
        )
        assert len(res0.spawned) == 1, res0.spawned
        ready = kb.create_task(conn, title="ready-mine", assignee="alpha")
    with kbc.connect_closing(board="second") as conn:
        res = kbd.dispatch_once(conn, spawn_fn=_fake_spawn, board="second")
    assert [s[0] for s in res.spawned] == [ready], res.spawned


def test_claimed_then_reclaimed_slot_frees_cross_board_lane(
    isolated_kanban_home_with_profiles, monkeypatch,
):
    """A claim that comes back frees its cross-board slot for the sibling board.

    Lifecycle guard for the new semantics (card MODEL NEEDED): claimed work
    occupying the lane must not pin it after reclaim. Releasing the default
    board's claim (what release_stale_claims / crash reclaim do) must let the
    sibling board's card spawn on its next tick.
    """
    kb = isolated_kanban_home_with_profiles
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd
    _overrides(monkeypatch, {"alpha": 1})
    kb.create_board(slug="default", name="Test")
    kb.create_board(slug="second", name="Second")
    with kbc.connect_closing(board="default") as conn:
        a0 = kb.create_task(conn, title="a0", assignee="alpha")
    with kbc.connect_closing(board="second") as conn:
        b0 = kb.create_task(conn, title="b0", assignee="alpha")
    with kbc.connect_closing(board="default") as conn:
        res1 = kbd.dispatch_once(conn, spawn_fn=_fake_spawn, board="default")
    assert [s[0] for s in res1.spawned] == [a0]
    with kbc.connect_closing(board="second") as conn:
        res2 = kbd.dispatch_once(conn, spawn_fn=_fake_spawn, board="second")
    assert res2.spawned == [], res2.spawned
    # Reclaim the default-board claim exactly the reclaim paths do.
    with kbc.connect_closing(board="default") as conn:
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET status = 'ready', claim_lock = NULL, "
                "claim_expires = NULL WHERE id = ?", (a0,),
            )
    with kbc.connect_closing(board="second") as conn:
        res3 = kbd.dispatch_once(conn, spawn_fn=_fake_spawn, board="second")
    assert [s[0] for s in res3.spawned] == [b0], res3.spawned
