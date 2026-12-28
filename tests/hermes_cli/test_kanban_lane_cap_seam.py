"""Claim-leg lane-cap seam — explicit claims must respect the per-profile cap.

The per-profile cap (#21582) was enforced only at dispatcher tick selection.
``claim_task``/``claim_review_task`` carry no capacity concept, so any
explicit claim — the ``hermes kanban claim`` CLI, a dashboard claim, or a
library caller — bypassed capacity entirely: production proof 2026-12-28, a
cap-1 lane held two live workers while the tick census had truthfully
refused a third minutes earlier (the second admission came from a one-shot
CLI claim under an ephemeral lock, with no dispatcher tick anywhere near
it).

The seam (``lane_admission_verdict`` + ``_lane_admission_refusal``) refuses
an over-cap explicit claim with a ``CAP_NOT_HOLDING`` event plus one warning
log naming lane/cap/live/occupants/claimer, fails CLOSED when the census
cannot be read, keeps control-plane (non-profile) assignees uncapped exactly
as the tick does, and is idempotent for the tick's own claim — it never
strands the tick's selection nor double-enforces against it.
"""
from __future__ import annotations

import argparse
import logging
import os
import tempfile

import pytest


@pytest.fixture()
def isolated_kanban_home_with_profiles(monkeypatch):
    """Spin up a fresh HERMES_HOME with kanban DB + alpha/beta profiles."""
    test_home = tempfile.mkdtemp(prefix="kanban_lane_cap_seam_test_")
    for prof in ("alpha", "beta", "default"):
        os.makedirs(os.path.join(test_home, "profiles", prof), exist_ok=True)
        with open(os.path.join(test_home, "profiles", prof, "config.yaml"), "w") as fh:
            fh.write("{}\n")  # identity marker: a bare dir is not a profile
    monkeypatch.setenv("HERMES_HOME", test_home)
    from hermes_cli import kanban_db
    yield kanban_db, test_home


def _write_config(test_home: str, kanban_section: dict) -> None:
    lines = ["kanban:"]
    for key, value in kanban_section.items():
        lines.append(f"  {key}: {value}")
    with open(os.path.join(test_home, "config.yaml"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


def _fake_spawn(*args, **kwargs):
    return 12345


def _rejected(conn, task_id):
    import json

    row = conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'claim_rejected' "
        "ORDER BY id DESC LIMIT 1",
        (task_id,),
    ).fetchone()
    return json.loads(row["payload"]) if row and row["payload"] else None


class TestExplicitClaimRefusedOverCap:
    """Cap-1 lane, one live worker, explicit claim -> refusal + event + log."""

    def test_claim_refused_with_cap_not_holding_event_and_log(
        self, isolated_kanban_home_with_profiles, caplog
    ):
        kb, test_home = isolated_kanban_home_with_profiles
        _write_config(test_home, {"max_in_progress_per_profile": 1})
        from hermes_cli import kanban_db_connect as kbc

        with kbc.connect_closing() as conn:
            kb.create_board(slug="default", name="Test")
            a = kb.create_task(conn, title="holder", assignee="alpha")
            b = kb.create_task(conn, title="intruder", assignee="alpha")

        with kbc.connect_closing() as conn:
            assert kb.claim_task(conn, a) is not None  # empty lane admits
            with caplog.at_level(logging.WARNING, logger="hermes_cli.kanban_db"):
                assert kb.claim_task(conn, b) is None  # cap-1 lane held -> refused
            rejected = _rejected(conn, b)
            assert rejected["reason"] == "CAP_NOT_HOLDING"
            assert rejected["lane"] == "alpha" and rejected["cap"] == 1 and rejected["live"] == 1
            assert rejected["occupants"][0]["task"] == a
            assert rejected["claimer"]

        text = caplog.text
        assert "CAP_NOT_HOLDING" in text
        assert "lane=alpha" in text and "cap=1" in text
        assert f"{a}#" in text  # occupant task#run named
        assert "claimer=" in text

    def test_census_error_fails_closed(self, isolated_kanban_home_with_profiles, monkeypatch):
        """An unprovable lane is not an empty lane: a census failure refuses."""
        kb, test_home = isolated_kanban_home_with_profiles
        _write_config(test_home, {"max_in_progress_per_profile": 1})
        from hermes_cli import kanban_db_connect as kbc
        from hermes_cli import kanban_db_dispatch as kbd

        def _boom(*a, **kw):
            raise RuntimeError("census unreadable")

        monkeypatch.setattr(kbd, "_profile_exists_fn", _boom)
        with kbc.connect_closing() as conn:
            kb.create_board(slug="default", name="Test")
            a = kb.create_task(conn, title="only", assignee="alpha")
            assert kb.claim_task(conn, a) is None  # refused blind, not admitted blind
            rejected = _rejected(conn, a)
            assert rejected["reason"] == "CENSUS_ERROR"
            assert "census unreadable" in rejected["error"]

    def test_empty_lane_claim_unaffected(self, isolated_kanban_home_with_profiles):
        kb, test_home = isolated_kanban_home_with_profiles
        _write_config(test_home, {"max_in_progress_per_profile": 1})
        from hermes_cli import kanban_db_connect as kbc

        with kbc.connect_closing() as conn:
            kb.create_board(slug="default", name="Test")
            a = kb.create_task(conn, title="first", assignee="alpha")
            assert kb.claim_task(conn, a) is not None

    def test_no_caps_configured_seam_inert(self, isolated_kanban_home_with_profiles):
        """Default config ships no per-profile cap: behaviour is byte-compatible."""
        kb, test_home = isolated_kanban_home_with_profiles
        _write_config(test_home, {})  # kanban section present, no caps -> defaults (None)
        from hermes_cli import kanban_db_connect as kbc

        with kbc.connect_closing() as conn:
            kb.create_board(slug="default", name="Test")
            ids = [kb.create_task(conn, title=f"a{i}", assignee="alpha") for i in range(4)]
            for tid in ids:
                assert kb.claim_task(conn, tid) is not None

    def test_control_plane_lane_not_capped(self, isolated_kanban_home_with_profiles):
        """Assignees the tick cannot spawn (not a profile) were never capped — unchanged."""
        kb, test_home = isolated_kanban_home_with_profiles
        _write_config(test_home, {"max_in_progress_per_profile": 1})
        from hermes_cli import kanban_db_connect as kbc

        with kbc.connect_closing() as conn:
            kb.create_board(slug="default", name="Test")
            a = kb.create_task(conn, title="o1", assignee="ops-lane")  # not a profile on disk
            b = kb.create_task(conn, title="o2", assignee="ops-lane")
            assert kb.claim_task(conn, a) is not None
            assert kb.claim_task(conn, b) is not None

    def test_review_claim_refused_over_cap(self, isolated_kanban_home_with_profiles):
        kb, test_home = isolated_kanban_home_with_profiles
        _write_config(test_home, {"max_in_progress_per_profile": 1})
        from hermes_cli import kanban_db_connect as kbc

        with kbc.connect_closing() as conn:
            kb.create_board(slug="default", name="Test")
            a = kb.create_task(conn, title="holder", assignee="alpha")
            b = kb.create_task(conn, title="reviewer", assignee="alpha")
            assert kb.claim_task(conn, a) is not None
            conn.execute("UPDATE tasks SET status='review' WHERE id=?", (b,))
            conn.commit()
            assert kb.claim_review_task(conn, b) is None
            rejected = _rejected(conn, b)
            assert rejected["reason"] == "CAP_NOT_HOLDING"
            assert rejected["source_status"] == "review"


class TestTickParity:
    """The seam never strands the tick and never double-enforces against it."""

    def test_ticked_claim_admits_and_second_deferred_once(
        self, isolated_kanban_home_with_profiles
    ):
        """cap-1 everywhere, two ready same-lane cards: the tick admits exactly one,
        the sibling lands in skipped_per_profile_capped (the seam never fires on a
        tick the cap already gated — no false block, no double bookkeeping)."""
        kb, test_home = isolated_kanban_home_with_profiles
        _write_config(test_home, {"max_in_progress_per_profile": 1})
        from hermes_cli import kanban_db_connect as kbc
        from hermes_cli import kanban_db_dispatch as kbd

        with kbc.connect_closing() as conn:
            kb.create_board(slug="default", name="Test")
            kb.create_task(conn, title="a1", assignee="alpha")
            kb.create_task(conn, title="a2", assignee="alpha")
        with kbc.connect_closing() as conn:
            res = kbd.dispatch_once(
                conn, spawn_fn=_fake_spawn, dry_run=False,
                max_in_progress_per_profile=1,
            )
            assert res.spawned and len(res.spawned) == 1
            assert res.skipped_per_profile_capped and len(res.skipped_per_profile_capped) == 1
            # The seam refused nothing on this tick — the tick census deferred the sibling.
            assert not conn.execute(
                "SELECT 1 FROM task_events WHERE kind = 'claim_rejected' "
                "AND json_extract(payload, '$.reason') IN ('CAP_NOT_HOLDING', 'CENSUS_ERROR') "
                "LIMIT 1"
            ).fetchone()

    def test_seam_closes_the_cap_for_a_tick_that_passed_no_cap(
        self, isolated_kanban_home_with_profiles
    ):
        """A caller that runs a tick WITHOUT the cap kwarg still cannot exceed the
        configured cap: the claim-leg seam holds the lane (the gap this PR closes —
        manual entry points resolve caps from config per #143222, the claim
        primitives now do too)."""
        kb, test_home = isolated_kanban_home_with_profiles
        _write_config(test_home, {"max_in_progress_per_profile": 1})
        from hermes_cli import kanban_db_connect as kbc
        from hermes_cli import kanban_db_dispatch as kbd

        with kbc.connect_closing() as conn:
            kb.create_board(slug="default", name="Test")
            kb.create_task(conn, title="a1", assignee="alpha")
            kb.create_task(conn, title="a2", assignee="alpha")
        with kbc.connect_closing() as conn:
            res = kbd.dispatch_once(conn, spawn_fn=_fake_spawn, dry_run=False)
            assert res.spawned and len(res.spawned) == 1
            # exactly one running worker in a cap-1 lane — the seam refused the second
            n = conn.execute(
                "SELECT COUNT(*) AS n FROM tasks WHERE status = 'running' AND assignee = 'alpha'"
            ).fetchone()["n"]
            assert n == 1


class TestCliNamesTheRefusal:
    def test_claim_cli_error_names_cap_not_holding(self, isolated_kanban_home_with_profiles, capsys):
        kb, test_home = isolated_kanban_home_with_profiles
        _write_config(test_home, {"max_in_progress_per_profile": 1})
        from hermes_cli import kanban as kcli
        from hermes_cli import kanban_db_connect as kbc

        with kbc.connect_closing() as conn:
            kb.create_board(slug="default", name="Test")
            a = kb.create_task(conn, title="holder", assignee="alpha")
            b = kb.create_task(conn, title="intruder", assignee="alpha")
            assert kb.claim_task(conn, a) is not None
        rc = kcli._cmd_claim(argparse.Namespace(task_id=b, ttl=60))
        captured = capsys.readouterr()
        assert rc != 0
        out = captured.out + captured.err
        assert "CAP_NOT_HOLDING" in out
        assert "lane=alpha" in out and "cap=1" in out
