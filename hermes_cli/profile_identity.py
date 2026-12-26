"""Rekey a renamed profile's durable identity (#111926), and purge a deleted profile's (#112727).

``rename_profile`` moves ``profiles/<old>/`` to ``profiles/<new>/`` so row DATA travels with the
directory, but several identities are derived from the old name or absolute path and do not:
``agent:<old>:*`` session-key namespaces (routing index + the profile's own ``sessions`` rows),
``sessions.profile_name``, ``gateway_heartbeats.profile``, ``delivery_obligations``, kanban
``tasks.assignee`` on every board, and checkpoint project refs/metadata/ledgers keyed by the
absolute workdir path. Left alone, routing resolves to a profile that no longer exists,
profile-local `/rollback` history disappears under the new path, and a card assigned to the old
name stops being spawnable while still looking ready.

The same identity has to be *purged* when a profile is deleted — the mirror image of the rekey,
and ``delete_profile`` calls :func:`purge_profile_identity` for it.

Ownership decides who rewrites: a live multiplexer holds the routing index in memory
(``SessionStore._entries``) and writes it back periodically, so a CLI-side DB rewrite would be
clobbered on its next save — the CLI delegates the rename to the ``migrate-profile-identity``
control verb and the delete to the delete-only ``purge-profile-identity`` verb. Neither runs inside
``_unserve_profile()``: that hook fires for every name leaving the served set, and a rename's old
name leaves it exactly like a deleted one, so identity must survive it for the rekey that follows.
With no live multiplexer nothing else holds the store and the durable rewrite is safe here.
Checkpoint project state has no live in-memory owner and is rekeyed locally after the directory move.
"""
from __future__ import annotations

import contextlib
import sys
from pathlib import Path
from typing import Optional


# Statuses that are a RECORD of who did the work. Every other row still describes work an
# agent is expected to pick up, so it must name a profile that can actually be spawned.
_TERMINAL_KANBAN_STATUSES = ("done", "archived")


def _iter_kanban_stores() -> tuple[list[tuple[str, Path]], list[str]]:
    """Every kanban DB this home can dispatch from, plus the slugs that could not be resolved.

    Returns ``(stores, unresolved)`` where ``stores`` is ``[(board slug, store path)]``. A slug
    that belongs on the list but whose store path could not be resolved lands in ``unresolved``:
    the caller must not read that board as migrated.

    Enumeration and paths come from the board module's own resolvers, so a board this code
    never heard of is still in the population. ``default`` is included because the registry
    always reports it and its store is the root DB — the board an unscoped worker falls back
    to. Archived boards are included: ``remove_board(archive=True)`` moves the directory, and
    a board revived from the archive makes its rows dispatchable again, so a stranded
    assignee there is latent rather than historical. Pin-free physical paths are deliberate:
    ``HERMES_KANBAN_DB`` pins a *worker's* store, and a migration must reach every board, not
    just the one the invoking shell happens to pin.

    A slug whose DB does not exist yet (board dir created, never opened) is skipped: creating
    a store here would hand out a board that is still being built.
    """
    from hermes_cli import kanban_db as _kb

    stores: list[tuple[str, Path]] = []
    unresolved: list[str] = []
    seen_paths: set[Path] = set()

    def _add(label: str, path: object) -> None:
        if not isinstance(path, Path) or not path.exists():
            return
        try:
            key = path.resolve()
        except Exception:
            key = path
        if key in seen_paths:
            return
        seen_paths.add(key)
        stores.append((label, path))

    for slug in _kb._board_slugs(include_archived=True):
        try:
            path = _kb._raw_board_db_path(slug)
        except Exception as exc:  # a junk board dir must not cancel the whole migration
            print(
                f"  ⚠ kanban: board '{slug}' path unresolved, NOT migrated: {exc}",
                file=sys.stderr,
            )
            unresolved.append(slug)
            continue
        _add(slug, path)

    # Archived boards live at ``boards/_archived/<slug>-<ts>/`` (``remove_board(archive=True)``)
    # and are deliberately NOT reported by the registry, so the dispatcher cannot reach them —
    # over-inclusive here on purpose: rekeying an inert store costs one UPDATE and a board
    # restored from the archive comes back dispatchable with its rows still naming the old
    # profile, which would re-open this exact stall after the rename looked clean.
    try:
        _archived_root = _kb.boards_root() / "_archived"
        if _archived_root.is_dir():
            for child in sorted(_archived_root.iterdir(), key=lambda p: p.name.lower()):
                _add(f"_archived/{child.name}", child / "kanban.db")
    except Exception as exc:
        print(f"  ⚠ kanban: archived boards not scanned, NOT migrated: {exc}", file=sys.stderr)
        unresolved.append("_archived/*")

    return stores, unresolved


def _migrate_kanban_assignees(
    old_name: str, new_name: Optional[str], *, label: str = "reassigned"
) -> bool:
    """Repoint dispatchable kanban rows from *old_name* to *new_name* on every board.

    Spawnability is a plain profile lookup (dispatcher ``_profile_exists_fn``), so a row
    naming a profile that no longer exists is skipped on every tick into
    ``skipped_nonspawnable`` and records the ``skipped_nonspawnable`` task event once — the
    card sits in ``ready`` looking actionable forever, and only the dispatcher-liveness
    monitor's nonspawnable census surfaces it. ``claim_task`` re-checks the profile, so a
    rekeyed row is spawnable on the next tick with no dispatcher restart.

    Terminal rows keep the name they were written with: ``done``/``archived`` rows are the
    record of who did the work, and rewriting them would credit a bot that did not do it.

    *new_name* ``None`` unassigns instead (profile deleted): the rows move to the
    ``skipped_unassigned`` bucket, which is operator-actionable by assigning a live profile,
    instead of a stall nobody can fix.

    Returns False if any store could not be migrated, so the retry verb
    (``hermes profile migrate-identity``) can be re-run after the store is fixed. A board
    whose DB cannot be opened must never read as a clean migration.
    """
    from hermes_cli import kanban_db_connect as _kbc

    ok = True
    moved_total = 0
    stores, unresolved = _iter_kanban_stores()
    if unresolved:
        ok = False
    for board_label, store in stores:
        conn = None
        try:
            conn = _kbc.connect(store)
            placeholders = ",".join("?" for _ in _TERMINAL_KANBAN_STATUSES)
            cur = conn.execute(
                f"UPDATE tasks SET assignee = ? "
                f"WHERE assignee = ? AND status NOT IN ({placeholders})",
                (new_name, old_name, *_TERMINAL_KANBAN_STATUSES),
            )
            moved = cur.rowcount or 0
            conn.commit()
        except Exception as exc:  # sqlite3.Error plus anything the store layer raises
            # ``connect()`` opens read-only for a fenced/delegated process, so a write here can
            # legitimately fail; that must read as a failed migration, never as "nothing to do".
            print(
                f"  ⚠ kanban: board '{board_label}' assignees NOT migrated ({store}): {exc}",
                file=sys.stderr,
            )
            ok = False
            continue
        finally:
            if conn is not None:
                with contextlib.suppress(Exception):
                    conn.close()
        if moved:
            target = new_name or "unassigned"
            print(f"  kanban board '{board_label}': {label} {moved} task(s) → {target}")
            moved_total += moved
    if not moved_total:
        print("  kanban: no dispatchable rows named the old profile")
    return ok


def migrate_profile_identity(old_name: str, new_name: str) -> bool:
    """Retry the durable identity migration of a rename that already completed.

    ``rename_profile`` runs the migration itself; this is the standalone retry behind
    ``hermes profile migrate-identity <old> <new>`` for when that attempt failed. The rename
    cannot simply be repeated — ``profiles/<old>`` is gone — and the identity to migrate is read
    from rows/metadata that still name the old profile or old absolute workdir, so only the new
    profile has to exist here.

    A live multiplexer holds the routing index in memory and therefore stays the owner of that
    portion of the migration (the CLI delegates to its control verb); checkpoint identity and,
    with no live multiplexer, session identity are durable-only and safe to rewrite here.
    Idempotent: re-running a completed migration succeeds with nothing left to rekey. Returns True
    when all applicable identity was migrated, False when any durable migration failed or a live
    gateway would not accept the routing migration.
    """
    from hermes_cli.profiles import _canon_valid, _live_default_multiplexer, _unknown_profile_error, get_profile_dir
    old_canon = _canon_valid(old_name)
    new_canon = _canon_valid(new_name)
    if "default" in (old_canon, new_canon):
        raise ValueError("Identity migration applies to named profiles only.")
    if not get_profile_dir(new_canon).is_dir():
        raise _unknown_profile_error(new_canon)
    return _migrate_profile_identity(old_canon, new_canon, _live_default_multiplexer())


def purge_profile_identity(profile: str) -> bool:
    """Purge a deleted profile's session/routing identity from the durable stores (#111926).

    The mirror of :func:`migrate_profile_identity`: a rename must rekey a profile's identity, a
    delete must purge it. ``agent:<name>:*`` routing keys, ``gateway_heartbeats.profile`` and
    ``delivery_obligations`` rows are bookkeeping for a profile that no longer exists; left behind,
    every inbound event on a chat keyed to the deleted name enters the routing index, resolves a
    profile whose directory is gone, and logs ``Profile '<name>' does not exist`` on each event.

    A live multiplexer holds that index in memory and writes it back periodically, so it owns the
    purge exactly as it owns the rename migration: the delete path asks it through the
    ``purge-profile-identity`` control verb and treats the answer as the settlement — a gateway that
    times out, predates the verb, or fails the purge is reported with a retry command instead of
    being silently assumed. With no live multiplexer nothing else holds the store and the durable
    delete happens here. Session history rows are not part of this purge — it settles identity only.
    Refuses a name that is a live profile again: the purge keys off the name alone, so a same-name
    profile created after the delete (the very case a failed settlement leaves behind) would
    otherwise have the new incarnation's routing/heartbeat identity deleted from under it. The
    delete path tombstones the directory before calling this, so the guard never blocks it.
    Idempotent: purging an already-purged profile succeeds. Returns False only when the identity was
    not settled — by this process or by the live gateway.
    """
    from hermes_cli.profiles import _canon_valid, _live_default_multiplexer, profile_exists
    canon = _canon_valid(profile)
    if canon == "default":
        raise ValueError("Identity purge applies to named profiles only.")
    if profile_exists(canon):
        raise ValueError(
            f"Profile '{canon}' exists; purge-identity only settles the identity of a delete that "
            "has already completed.")
    return _purge_profile_identity(canon, _live_default_multiplexer())


def _purge_profile_identity(canon: str, live_mux: bool) -> bool:
    """Purge deleted-profile identity without racing a live gateway's in-memory routing index.

    Returns True when the identity was purged — by the gateway's control verb, or by this process's
    durable delete when no gateway holds the store — and False when a live gateway did not accept
    it. Never fatal to the delete, which has already happened by this point.

    Kanban rows are unassigned first, on every path: a deleted profile makes its non-terminal
    rows permanently nonspawnable (``skipped_nonspawnable``, see
    ``_migrate_kanban_assignees``), and clearing the assignee is the operator-actionable state
    — the dispatcher reports them as unassigned and a human or orchestrator can reassign them.
    """
    kanban_ok = _migrate_kanban_assignees(canon, None, label="unassigned")

    if live_mux:
        from hermes_constants import get_default_hermes_root
        root = get_default_hermes_root()
        try:
            from gateway.control_socket import purge_gateway_profile_identity
            answer = purge_gateway_profile_identity(root, canon)
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
        else:
            if isinstance(answer, dict) and answer.get("ok") is True:
                return kanban_ok
            reason = _control_answer_failure(answer)
            if answer is None and _gateway_accepts_profile_identity_verb(root):
                reason += (" — the gateway is running but does not implement "
                           "'purge-profile-identity' (an older process than this CLI)")
        print(
            "⚠ Profile was deleted, but the live gateway could not purge its session identity"
            f" ({reason}). Restart the gateway, then run:\n"
            f"    hermes profile purge-identity {canon}",
            file=sys.stderr)
        return False

    from hermes_cli.profiles import get_profile_dir
    from hermes_constants import get_default_hermes_root
    from persistence_assembly import open_persistence, profile_scope, store_exists, store_location
    root = get_default_hermes_root()
    purged = True
    for scope in (profile_scope(home=root), profile_scope(home=get_profile_dir(canon))):
        if not store_exists(scope):
            continue
        store = None
        try:
            store = open_persistence(scope)
            store.profile_identity.purge_profile(canon)
        except Exception as exc:
            purged = False
            print(
                f"⚠ Profile was deleted, but identity purge failed for {store_location(scope) or scope.profile_dir}: "
                f"{_store_error_text(exc)}",
                file=sys.stderr)
        finally:
            if store is not None:
                with contextlib.suppress(Exception):
                    store.close()
    return purged and kanban_ok


def _store_error_text(exc: Exception) -> str:
    """``<class>: <message>`` for a failed identity rewrite, naming the class the store raised underneath: a
    collision is a ``ValueError``, a store failure the SQLite error the storage error chains."""
    from persistence import ProfileIdentityCollision
    from storage_user_copy import error_type_name
    name = ValueError.__name__ if isinstance(exc, ProfileIdentityCollision) else error_type_name(exc)
    return f"{name}: {exc}"


def _control_answer_failure(answer) -> str:
    """Why a control-socket answer is not a success. Keeps the raw answer when the payload carries
    no reason field, so a malformed or old-gateway response stays diagnosable instead of
    collapsing into a generic warning."""
    if isinstance(answer, dict):
        failure = answer.get("error") or answer.get("message") or answer.get("detail")
        return str(failure) if failure else repr(answer)
    if answer is not None:
        return repr(answer)
    return "no response from gateway control socket"


def _gateway_accepts_profile_identity_verb(root: Path) -> bool:
    """True when the gateway at *root* answers a verb it has always had. Distinguishes a failed
    migration verb caused by an older gateway process from one caused by no gateway at all."""
    try:
        from gateway.control_socket import identify_gateway
        return identify_gateway(root) is not None
    except Exception:
        return False


def _migrate_checkpoint_identity(old_canon: str, new_canon: str) -> bool:
    """Rekey checkpoint projects whose absolute workdirs moved with the profile directory."""
    from hermes_cli.profiles import get_profile_dir
    from agent.checkpoints.manager_profile_rename import migrate_profile_checkpoint_projects

    old_dir = get_profile_dir(old_canon)
    new_dir = get_profile_dir(new_canon)
    result = migrate_profile_checkpoint_projects(old_dir, new_dir)
    if result["migrated"]:
        print(f"✓ Checkpoint identity updated: {result['migrated']} project(s)")
    if not result["errors"]:
        return True
    print(
        "⚠ Profile was renamed, but checkpoint identity migration failed for "
        f"{result['errors']} project(s). Retry with:\n"
        f"    hermes profile migrate-identity {old_canon} {new_canon}",
        file=sys.stderr,
    )
    return False


def _migrate_kanban_board_owners(old_canon: str, new_canon: str) -> bool:
    """Re-point shared Kanban boards whose project the renamed agent owns (``project_profile``):
    the project moved with the agent's ``projects.db``, and a stale owner refuses new tasks."""
    from hermes_cli.kanban_db_boards import retarget_project_owner
    try:
        changed = retarget_project_owner(old_canon, new_canon)
    except OSError as exc:
        print(
            f"⚠ Profile was renamed, but Kanban board project owners were not updated ({exc}). Retry with:\n"
            f"    hermes profile migrate-identity {old_canon} {new_canon}",
            file=sys.stderr)
        return False
    if changed:
        print(f"✓ Kanban board project owner updated: {', '.join(changed)}")
    return True


def _migrate_profile_identity(old_canon: str, new_canon: str, live_mux: bool) -> bool:
    """Rekey renamed-profile identity without racing a live gateway's in-memory routing index.

    Returns True when every applicable identity was migrated. Session/routing identity is handled
    by the gateway's control verb when it owns the live store, otherwise by this process; checkpoint
    project identity is always durable-only. Never fatal to the rename, which has already happened
    by this point.
    """
    # Kanban assignees have no live in-memory owner — the dispatcher re-reads each board DB on
    # every tick — so they migrate here whatever owns the routing index. The call is hoisted above
    # the gateway branch because that branch RETURNS: a rename run while a gateway is live (the
    # normal case) would otherwise migrate routing and exit, leaving every dispatchable row on the
    # dead slug and permanently ``skipped_nonspawnable``.
    kanban_migrated = _migrate_kanban_assignees(old_canon, new_canon)

    checkpoint_migrated = _migrate_checkpoint_identity(old_canon, new_canon)
    checkpoint_migrated = _migrate_kanban_board_owners(old_canon, new_canon) and checkpoint_migrated

    if live_mux:
        from hermes_constants import get_default_hermes_root
        root = get_default_hermes_root()
        try:
            from gateway.control_socket import migrate_gateway_profile_identity
            answer = migrate_gateway_profile_identity(root, old_canon, new_canon)
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
        else:
            if isinstance(answer, dict) and answer.get("ok") is True:
                return checkpoint_migrated and kanban_migrated
            reason = _control_answer_failure(answer)
            if answer is None and _gateway_accepts_profile_identity_verb(root):
                reason += (" — the gateway is running but does not implement "
                           "'migrate-profile-identity' (an older process than this CLI)")
        print(
            "⚠ Profile was renamed, but the live gateway could not migrate session identity"
            f" ({reason}). Restart the gateway, then run:\n"
            f"    hermes profile migrate-identity {old_canon} {new_canon}",
            file=sys.stderr)
        return False

    from hermes_cli.profiles import get_profile_dir
    from hermes_constants import get_default_hermes_root
    from persistence_assembly import open_persistence, profile_scope, store_exists, store_location
    root = get_default_hermes_root()
    migrated = checkpoint_migrated
    for scope in (profile_scope(home=root), profile_scope(home=get_profile_dir(new_canon))):
        if not store_exists(scope):
            continue
        store = None
        try:
            store = open_persistence(scope)
            store.profile_identity.rekey_profile(old_canon, new_canon)
        except Exception as exc:
            migrated = False
            print(
                f"⚠ Profile was renamed, but identity migration failed for {store_location(scope) or scope.profile_dir}: "
                f"{_store_error_text(exc)}",
                file=sys.stderr)
        finally:
            if store is not None:
                with contextlib.suppress(Exception):
                    store.close()
    return migrated and kanban_migrated


def _record_profile_rename(new_dir: Path, old_canon: str) -> None:
    """Append ``old_canon`` to the renamed profile's ``previous_names`` history.
    Best-effort: never raises, so a metadata write failure cannot fail the rename.

    Only reached for a real slug change — ``rename_profile`` returns early for the
    default profile (display-name only) and refuses ``old == new`` (target exists)."""
    from hermes_cli import profiles as _profiles
    try:
        history = _profiles.read_profile_meta(new_dir).get("previous_names") or []
        if old_canon not in history:
            history = [*history, old_canon]
        _profiles.write_profile_meta(new_dir, previous_names=history)
    except Exception as exc:  # unwritable / corrupt profile.yaml — history is advisory
        _profiles.logger.debug("profile rename: could not record previous name %r in %s: %s", old_canon, new_dir, exc)
