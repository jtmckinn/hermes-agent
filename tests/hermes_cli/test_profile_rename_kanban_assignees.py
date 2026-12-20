"""Profile rename must rekey kanban assignees across every board.

``rename_profile`` moves ``profiles/<old>/`` to ``profiles/<new>/`` and rekeys session,
routing, heartbeat, delivery-obligation and checkpoint identity, but kanban
``tasks.assignee`` rows keep naming the old slug. Kanban spawnability is a plain profile
lookup (``kanban_db_dispatch._profile_exists_fn``), so a stranded row is unclaimable
forever: the dispatcher skips it on every tick into the ``skipped_nonspawnable`` bucket and
writes that task event once, while the card looks perfectly ready — only the
dispatcher-liveness monitor's ``DISPATCH_NONSPAWNABLE`` census surfaces it.

Terminal rows (``done``/``archived``) are history — they record who actually did the work
and must keep the name they were written with. Every non-terminal row on every board store
(default root DB, named boards, archived boards) must name the live profile.
"""

from __future__ import annotations

import os
import sqlite3
import subprocess
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import profiles
from hermes_cli.profile_identity import migrate_profile_identity
from hermes_cli.profiles import create_profile, rename_profile
from hermes_constants import reset_hermes_home_override, set_hermes_home_override


@pytest.fixture()
def rename_env(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with profiles and several kanban stores."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    # ``rename_profile`` checks alias collisions against installed memory providers, and a
    # provider reads its state from the REAL home. That step is not under test here.
    import plugins.memory as _plugins_memory

    monkeypatch.setattr(_plugins_memory, "list_memory_provider_names", lambda: ())
    # The same check shells out for ``which <alias>``; the suite's subprocess guard answers
    # that by enumerating live gateways, which reads the real home. Answer it directly.
    monkeypatch.setattr(
        profiles.subprocess, "run",
        lambda *a, **kw: subprocess.CompletedProcess(a, 1, stdout="", stderr=""),
    )
    token = set_hermes_home_override(home)
    yield home
    reset_hermes_home_override(token)


def _seed_stores(home: Path):
    """One row per lifecycle status across the default board, two named boards and an
    archived board, plus one control row belonging to a different profile.

    Returns ``(stores, ids)`` where ``stores`` maps board label → DB path and ``ids`` maps a
    label → ``(board, task_id)``.

    Named boards are made with ``create_board``, not bare ``init_db``: ``board.json`` is the
    identity marker (``kanban_db_boards._dir_holds_board``) and the dispatcher enumerates
    boards through the registry — a DB-only directory is a stub that is never dispatched, so
    seeding one would test a board that does not exist.
    """
    stores: dict[str, Path] = {"default": kbc.init_db()}
    ids: dict[str, tuple[str, str]] = {}

    def add(board: str, label: str, assignee: str, status: str) -> None:
        with kbc.connect(stores[board]) as conn:
            task_id = kb.create_task(conn, title=f"{label} body", assignee=assignee)
            conn.execute("update tasks set status = ? where id = ?", (status, task_id))
            conn.commit()
        ids[label] = (board, task_id)

    for board in ("alpha", "beta"):
        kb.create_board(board)
        stores[board] = kb.kanban_db_path(board=board)

    # A board removed with archive=True is moved to ``boards/_archived/<slug>-<ts>/`` and drops
    # out of the registry, so the dispatcher cannot reach it — but restoring it makes its rows
    # dispatchable again with the old assignee intact. Seed one to prove the inert store is
    # rekeyed too.
    kb.create_board("oldarchive")
    stores["oldarchive"] = kb.kanban_db_path(board="oldarchive")
    add("oldarchive", "oldarchive:ready", "oldname", "ready")
    kb.remove_board("oldarchive", archive=True)
    archived = sorted((home / "kanban" / "boards" / "_archived").glob("*/kanban.db"))
    assert len(archived) == 1, archived
    stores["oldarchive"] = archived[0]

    for board in ("default", "alpha", "beta"):
        for status in ("ready", "blocked", "running", "review", "done", "archived"):
            add(board, f"{board}:{status}", "oldname", status)
    add("default", "control:otherbot", "otherbot", "ready")
    return stores, ids


def _assignee(stores: dict[str, Path], ids: dict[str, tuple[str, str]], label: str) -> str:
    board, task_id = ids[label]
    with sqlite3.connect(stores[board]) as conn:
        return conn.execute(
            "select assignee from tasks where id = ?", (task_id,)
        ).fetchone()[0]


LIVE_STATUSES = ("ready", "blocked", "running", "review")
BOARDS = ("default", "alpha", "beta")


def _rename_old_to_new() -> None:
    create_profile("oldname", no_alias=True)
    create_profile("otherbot", no_alias=True)
    rename_profile("oldname", "newname")


def test_rename_rekeys_live_kanban_assignees_across_boards(rename_env):
    """A rename must leave no dispatchable row naming the dead slug, on any board."""
    stores, ids = _seed_stores(rename_env)
    _rename_old_to_new()

    for board in BOARDS:
        for status in LIVE_STATUSES:
            assert _assignee(stores, ids, f"{board}:{status}") == "newname", f"{board}:{status}"
    assert _assignee(stores, ids, "oldarchive:ready") == "newname"


def test_rename_keeps_terminal_history_and_other_assignees(rename_env):
    """``done``/``archived`` rows record who did the work; other bots are untouched."""
    stores, ids = _seed_stores(rename_env)
    _rename_old_to_new()

    for board in BOARDS:
        assert _assignee(stores, ids, f"{board}:done") == "oldname", board
        assert _assignee(stores, ids, f"{board}:archived") == "oldname", board
    assert _assignee(stores, ids, "control:otherbot") == "otherbot"


def test_migrate_identity_retry_is_idempotent_for_kanban(rename_env):
    """``hermes profile migrate-identity`` is the documented retry; re-running is a no-op."""
    stores, ids = _seed_stores(rename_env)
    _rename_old_to_new()

    assert migrate_profile_identity("oldname", "newname") is True
    assert _assignee(stores, ids, "default:ready") == "newname"
    assert _assignee(stores, ids, "default:done") == "oldname"


def test_purge_of_deleted_profile_unassigns_live_rows_and_keeps_history(rename_env):
    """A deleted profile can never be spawned again, so its live rows must go unassigned.

    Clearing the assignee is the operator-actionable state: the dispatcher's nonspawnable
    reason becomes ``unassigned`` (reassignable by a human or orchestrator) instead of a
    permanent ``missing_profile`` stall. Terminal rows keep the name that did the work.
    """
    from hermes_cli.profile_identity import _purge_profile_identity

    stores, ids = _seed_stores(rename_env)
    create_profile("oldname", no_alias=True)

    assert _purge_profile_identity("oldname", False) is True

    for board in BOARDS:
        for status in LIVE_STATUSES:
            assert _assignee(stores, ids, f"{board}:{status}") is None, f"{board}:{status}"
    assert _assignee(stores, ids, "oldarchive:ready") is None
    for board in BOARDS:
        assert _assignee(stores, ids, f"{board}:done") == "oldname", board
    assert _assignee(stores, ids, "control:otherbot") == "otherbot"


def test_unwritable_store_reports_failure_instead_of_silence(rename_env, capsys):
    """A board DB that cannot be written must fail loudly, never report a clean migration."""
    stores, ids = _seed_stores(rename_env)
    _rename_old_to_new()

    # Strand a row on the alpha store by hand, then make that store unwritable: the retry
    # verb must surface the failure rather than return True.
    with sqlite3.connect(stores["alpha"]) as conn:
        conn.execute(
            "update tasks set assignee = 'oldname' where id = ?",
            (ids["alpha:ready"][1],),
        )
        conn.commit()
    os.chmod(stores["alpha"], 0o000)
    try:
        ok = migrate_profile_identity("oldname", "newname")
    finally:
        os.chmod(stores["alpha"], 0o644)
    printed = capsys.readouterr().err

    assert ok is False
    assert printed.strip(), "failure must be reported on stderr, not swallowed"
    assert _assignee(stores, ids, "alpha:ready") == "oldname"


def _stub_gateway(monkeypatch, verb: str, answer):
    """Answer the gateway half of an identity migration without a running gateway."""
    import gateway.control_socket as control

    monkeypatch.setattr(control, verb, lambda *a, **kw: answer, raising=False)


def test_live_gateway_rename_still_rekeys_kanban_assignees(rename_env, monkeypatch):
    """The incident path: a rename/migration run while a gateway is live — the normal case.

    The gateway branch of ``_migrate_profile_identity`` *returns*, and the kanban step used to sit
    below it, so routing migrated, the verb printed success, and every dispatchable card stayed on
    the dead slug: permanently ``skipped_nonspawnable``, and a retry then reported "nothing to
    migrate" because the old name no longer resolved to a profile directory.
    """
    from hermes_cli import profile_identity

    stores, ids = _seed_stores(rename_env)
    create_profile("oldname", no_alias=True)
    create_profile("newname", no_alias=True)
    _stub_gateway(monkeypatch, "migrate_gateway_profile_identity", {"ok": True})
    monkeypatch.setattr(profiles, "_live_default_multiplexer", lambda: True)

    assert profile_identity.migrate_profile_identity("oldname", "newname") is True

    for board in BOARDS:
        for status in LIVE_STATUSES:
            assert _assignee(stores, ids, f"{board}:{status}") == "newname", f"{board}:{status}"
    assert _assignee(stores, ids, "default:done") == "oldname"


def test_live_gateway_refusal_keeps_kanban_repair_and_reports_failure(rename_env, monkeypatch, capsys):
    """A gateway that refuses the routing migration must not cost the kanban repair, and must
    not let the verb report success."""
    from hermes_cli import profile_identity

    stores, ids = _seed_stores(rename_env)
    create_profile("oldname", no_alias=True)
    create_profile("newname", no_alias=True)
    _stub_gateway(monkeypatch, "migrate_gateway_profile_identity", None)
    monkeypatch.setattr(profiles, "_live_default_multiplexer", lambda: True)

    assert profile_identity.migrate_profile_identity("oldname", "newname") is False

    for board in BOARDS:
        assert _assignee(stores, ids, f"{board}:ready") == "newname", board
    captured = capsys.readouterr()
    assert "could not migrate session identity" in captured.err
    assert "kanban" not in captured.err  # the kanban half succeeded and raised no second alarm


def test_live_gateway_delete_still_unassigns_kanban_rows(rename_env, monkeypatch):
    """Same hole, sibling path: purge must unassign before the gateway branch returns."""
    from hermes_cli import profile_identity

    stores, ids = _seed_stores(rename_env)
    create_profile("oldname", no_alias=True)
    _stub_gateway(monkeypatch, "purge_gateway_profile_identity", {"ok": True})

    assert profile_identity._purge_profile_identity("oldname", True) is True

    for board in BOARDS:
        for status in LIVE_STATUSES:
            assert _assignee(stores, ids, f"{board}:{status}") is None, f"{board}:{status}"
    assert _assignee(stores, ids, "default:done") == "oldname"


# --- rollback -------------------------------------------------------------
# A rename has no separate ``--undo`` flag: it reverses through the same verb. Both reversal
# paths must be pinned, because "just rename it back" is the operator's only one-command undo
# for the kanban half, and it is also what makes the repair safe to attempt at all.


def test_renaming_back_reverses_the_kanban_rekey_and_leaves_history_intact(rename_env):
    """``rename <new> <old>`` puts every non-terminal row back on the old name.

    Terminal rows must never have moved in either direction: they are the who-did-what
    record, and if a rollback dragged them along, a rename round-trip would silently
    rewrite completed-work attribution.
    """
    stores, ids = _seed_stores(rename_env)
    _rename_old_to_new()
    assert _assignee(stores, ids, "default:ready") == "newname"

    rename_profile("newname", "oldname")  # the slug is free: the first rename moved the dir

    for board in BOARDS:
        for status in LIVE_STATUSES:
            assert _assignee(stores, ids, f"{board}:{status}") == "oldname", f"{board}:{status}"
    assert _assignee(stores, ids, "oldarchive:ready") == "oldname"
    for board in BOARDS:
        for status in ("done", "archived"):
            assert _assignee(stores, ids, f"{board}:{status}") == "oldname", f"{board}:{status}"
    assert _assignee(stores, ids, "control:otherbot") == "otherbot"


def test_migrate_identity_reverse_is_the_operator_facing_undo(rename_env):
    """``migrate-identity <new> <old>`` re-keys stranded rows back without moving any profile.

    This is the rollback for the repair verb used on the live ``cachyos → home-network``
    incident: it works while the profile keeps its new name, so an operator can reverse a
    mistaken re-assignment of the queue without renaming the profile twice.
    """
    stores, ids = _seed_stores(rename_env)
    _rename_old_to_new()
    assert migrate_profile_identity("oldname", "newname") is True

    # The repair moved the *rows* only; the profile is still ``newname``, so a reverse pass
    # needs the old slug to be a real profile (that is what the rollback rename would create).
    create_profile("oldname", no_alias=True)
    assert migrate_profile_identity("newname", "oldname") is True

    for board in BOARDS:
        for status in LIVE_STATUSES:
            assert _assignee(stores, ids, f"{board}:{status}") == "oldname", f"{board}:{status}"
    for board in BOARDS:
        assert _assignee(stores, ids, f"{board}:done") == "oldname", board
