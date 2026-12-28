"""Lane-cap seam on the claim/admission leg (t_4f08cced, 2026-12-28).

Lane caps were enforced only at tick selection. The 2026-12-28 08:37:28 incident
showed the bypass: the live behavior-correction worker (lane cap 1, holding the
lane) created its successor card and ran a one-shot
``hermes kanban --board default dispatch`` from its own profile-scoped terminal;
that process resolved ``max_in_progress_per_profile_overrides={}`` from the
PROFILE config (the overrides live only in the bus config) and claimed the card
under an ephemeral CLI lock — a second live worker in a cap-1 lane, with no
dispatcher tick and no census anywhere near it.

Two repairs, both tested here:
  * bus-config resolution — dispatch caps resolve from the shared board bus
    (account default root) for profile-scoped callers, never from the caller's
    own profile section;
  * ``CAP_NOT_HOLDING`` — claim_task/claim_review_task refuse an explicit claim
    when the assignee's live lane occupancy already meets the cap, failing
    CLOSED on census errors, and idempotently admitting the tick's own claim.
"""
from __future__ import annotations

import logging
import os
import tempfile

import pytest


@pytest.fixture()
def bus_home(monkeypatch):
    """Fresh HERMES_HOME acting as the account-default bus root, with alpha/beta profiles.

    ``account_default_hermes_home`` resolves via the password database, so the
    bus root must be patched explicitly — that is exactly the seam the fleet
    relies on (a profile terminal's bus is the account root, not its own dir).
    """
    test_home = tempfile.mkdtemp(prefix="kanban_lane_cap_seam_")
    for prof in ("alpha", "beta", "default"):
        os.makedirs(os.path.join(test_home, "profiles", prof), exist_ok=True)
        with open(os.path.join(test_home, "profiles", prof, "config.yaml"), "w") as fh:
            fh.write("{}\n")
    monkeypatch.setenv("HERMES_HOME", test_home)

    import hermes_constants
    monkeypatch.setattr(hermes_constants, "account_default_hermes_home", lambda: __import__("pathlib").Path(test_home))

    from hermes_cli import kanban_db

    yield kanban_db, test_home


def _write_bus_config(test_home: str, kanban_section: dict) -> None:
    lines = ["kanban:"]
    for key, value in kanban_section.items():
        if isinstance(value, dict):
            lines.append(f"  {key}:")
            lines.extend(f"    {k}: {v}" for k, v in value.items())
        else:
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
    """agentops verify_by shape: cap-1 lane, one live worker, explicit claim → refusal + log."""

    def test_claim_refused_with_cap_not_holding_event_and_log(self, bus_home, all_assignees_spawnable, caplog):
        kb, test_home = bus_home
        _write_bus_config(test_home, {"max_in_progress_per_profile_overrides": {"alpha": 1}})
        from hermes_cli import kanban_db_connect as kbc

        with kbc.connect_closing() as conn:
            kb.create_board(slug="default", name="Test")
            a = kb.create_task(conn, title="holder", assignee="alpha")
            b = kb.create_task(conn, title="intruder", assignee="alpha")

        with kbc.connect_closing() as conn:
            assert kb.claim_task(conn, a) is not None  # empty lane admits
            with caplog.at_level(logging.WARNING, logger="hermes_cli.kanban_db"):
                assert kb.claim_task(conn, b) is None  # cap-1 lane held → refused
            rejected = _rejected(conn, b)
            assert rejected["reason"] == "CAP_NOT_HOLDING"
            assert rejected["lane"] == "alpha" and rejected["cap"] == 1 and rejected["live"] == 1
            assert rejected["occupants"][0]["task"] == a
            assert rejected["claimer"]

        text = caplog.text
        assert "CAP_NOT_HOLDING" in text
        assert "lane=alpha" in text and "cap=1" in text
        assert f"{a}#" in text  # occupant run id named
        assert "claimer=" in text

    def test_urgent_claim_does_not_open_the_lane_seam(self, bus_home, all_assignees_spawnable):
        """The urgent lane's burst buys HOST slots, never a per-profile slot (tick parity)."""
        kb, test_home = bus_home
        _write_bus_config(test_home, {"max_in_progress_per_profile_overrides": {"alpha": 1}})
        from hermes_cli import kanban_db_connect as kbc

        with kbc.connect_closing() as conn:
            kb.create_board(slug="default", name="Test")
            a = kb.create_task(conn, title="holder", assignee="alpha")
            b = kb.create_task(conn, title="urgent intruder", assignee="alpha", urgent=True)
            assert kb.claim_task(conn, a) is not None
            assert kb.claim_task(conn, b) is None
            assert _rejected(conn, b)["reason"] == "CAP_NOT_HOLDING"

    def test_census_error_fails_closed(self, bus_home, all_assignees_spawnable, monkeypatch):
        kb, test_home = bus_home
        _write_bus_config(test_home, {"max_in_progress_per_profile_overrides": {"alpha": 1}})
        from hermes_cli import kanban_db_connect as kbc
        from hermes_cli import kanban_db_dispatch as kbd

        def _boom(*a, **kw):
            raise RuntimeError("board bus unreadable")

        monkeypatch.setattr(kbd, "_running_on_other_boards", _boom)
        with kbc.connect_closing() as conn:
            kb.create_board(slug="default", name="Test")
            a = kb.create_task(conn, title="only", assignee="alpha")
            assert kb.claim_task(conn, a) is None
            rejected = _rejected(conn, a)
            assert rejected["reason"] == "CENSUS_ERROR"
            assert "board bus unreadable" in rejected["error"]

    def test_empty_lane_claim_unaffected(self, bus_home, all_assignees_spawnable):
        kb, test_home = bus_home
        _write_bus_config(test_home, {"max_in_progress_per_profile_overrides": {"alpha": 1}})
        from hermes_cli import kanban_db_connect as kbc

        with kbc.connect_closing() as conn:
            kb.create_board(slug="default", name="Test")
            a = kb.create_task(conn, title="first", assignee="alpha")
            assert kb.claim_task(conn, a) is not None

    def test_no_caps_configured_seam_inert(self, bus_home, all_assignees_spawnable):
        kb, test_home = bus_home
        _write_bus_config(test_home, {})  # file exists, no caps → defaults (None) → seam skips
        from hermes_cli import kanban_db_connect as kbc

        with kbc.connect_closing() as conn:
            kb.create_board(slug="default", name="Test")
            ids = [kb.create_task(conn, title=f"a{i}", assignee="alpha") for i in range(4)]
            for tid in ids:
                assert kb.claim_task(conn, tid) is not None

    def test_control_plane_lane_not_capped(self, bus_home):
        """Assignees the tick cannot spawn (not a profile) were never capped — unchanged."""
        kb, test_home = bus_home
        _write_bus_config(test_home, {"max_in_progress_per_profile_overrides": {"ops-lane": 1}})
        from hermes_cli import kanban_db_connect as kbc

        with kbc.connect_closing() as conn:
            kb.create_board(slug="default", name="Test")
            a = kb.create_task(conn, title="o1", assignee="ops-lane")  # not a profile on disk
            b = kb.create_task(conn, title="o2", assignee="ops-lane")
            assert kb.claim_task(conn, a) is not None
            assert kb.claim_task(conn, b) is not None

    def test_review_claim_refused_over_cap(self, bus_home, all_assignees_spawnable):
        kb, test_home = bus_home
        _write_bus_config(test_home, {"max_in_progress_per_profile_overrides": {"alpha": 1}})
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


class TestTickPathNotDoubleEnforced:
    def test_ticked_claim_admits_and_second_deferred(self, bus_home, all_assignees_spawnable):
        """cap-1 lane, two ready same-lane cards: the tick admits exactly one (no false block,
        no double admit — the seam must never strand the tick's own selection)."""
        kb, test_home = bus_home
        _write_bus_config(test_home, {"max_in_progress_per_profile_overrides": {"alpha": 1}})
        from hermes_cli import kanban_db_connect as kbc
        from hermes_cli import kanban_db_dispatch as kbd

        with kbc.connect_closing() as conn:
            kb.create_board(slug="default", name="Test")
            kb.create_task(conn, title="a1", assignee="alpha")
            kb.create_task(conn, title="a2", assignee="alpha")
        with kbc.connect_closing() as conn:
            res = kbd.dispatch_once(conn, spawn_fn=_fake_spawn, dry_run=False, board="default")
            assert res.spawned and len(res.spawned) == 1
            assert res.skipped_per_profile_capped and len(res.skipped_per_profile_capped) == 1


class TestBusConfigResolution:
    """The incident vector: a profile-scoped caller resolving caps from ITS profile config."""

    def test_profile_home_resolves_bus_overrides(self, bus_home, monkeypatch):
        kb, test_home = bus_home
        _write_bus_config(test_home, {
            "max_in_progress_per_profile": 5,
            "max_in_progress_per_profile_overrides": {"alpha": 1},
        })
        # The calling profile's own config disagrees — the bus must win.
        prof_cfg = os.path.join(test_home, "profiles", "alpha", "config.yaml")
        with open(prof_cfg, "w") as fh:
            fh.write("kanban:\n  max_in_progress_per_profile: 20\n")
        monkeypatch.setenv("HERMES_HOME", os.path.join(test_home, "profiles", "alpha"))

        from hermes_cli import kanban_db_dispatch as kbd

        assert kbd.per_profile_cap_overrides() == {"alpha": 1}
        assert kbd._kanban_config().get("max_in_progress_per_profile") == 5

    def test_root_process_read_is_unchanged(self, bus_home, monkeypatch):
        """A process at the bus root keeps its exact merged read (gateway/dashboard parity)."""
        kb, test_home = bus_home
        _write_bus_config(test_home, {"max_in_progress_per_profile": 5})
        from hermes_cli import kanban_db_dispatch as kbd
        from hermes_cli.config import load_config_readonly

        assert kbd._kanban_config() == (load_config_readonly() or {}).get("kanban")

    def test_explicit_foreign_root_stays_authoritative(self, bus_home, monkeypatch, tmp_path):
        """An unrelated explicit home (a staging root) governs itself, not the account bus."""
        kb, test_home = bus_home
        _write_bus_config(test_home, {"max_in_progress_per_profile": 5})
        staging = tmp_path / "hermes-staging"
        staging.mkdir()
        (staging / "config.yaml").write_text(
            "kanban:\n  max_in_progress_per_profile: 9\n", encoding="utf-8"
        )
        monkeypatch.setenv("HERMES_HOME", str(staging))

        from hermes_cli import kanban_db_dispatch as kbd

        assert kbd._kanban_config().get("max_in_progress_per_profile") == 9

    def test_bus_config_absent_falls_back_to_process_config(self, bus_home, monkeypatch):
        kb, test_home = bus_home  # no root config.yaml written at all
        prof = os.path.join(test_home, "profiles", "alpha")
        with open(os.path.join(prof, "config.yaml"), "w") as fh:
            fh.write("kanban:\n  max_in_progress_per_profile: 20\n")
        monkeypatch.setenv("HERMES_HOME", prof)

        from hermes_cli import kanban_db_dispatch as kbd

        assert kbd._kanban_config().get("max_in_progress_per_profile") == 20
