"""Regression tests for #21582 — per-profile concurrency cap in dispatcher.

When ``kanban.max_in_progress_per_profile`` is set, no single profile
gets more than N workers running at once even if the global
``max_in_progress`` cap would allow it. Prevents one profile's local
model / API quota / browser pool from being overwhelmed by a fan-out.
"""
from __future__ import annotations

import os
import sys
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
    for mod in list(sys.modules.keys()):
        if mod.startswith("hermes_cli") or mod.startswith("hermes_state") or mod == "hermes_constants":
            del sys.modules[mod]
    from hermes_cli import kanban_db
    from hermes_cli import kanban_db_dispatch
    # The module purge above discards the conftest's memory-sample neutralizer;
    # re-apply it so the host's live memory pressure cannot cap this tick.
    monkeypatch.setattr(kanban_db_dispatch, "_system_memory_sample", dict)
    yield kanban_db


def _fake_spawn(*args, **kwargs):
    return 12345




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
