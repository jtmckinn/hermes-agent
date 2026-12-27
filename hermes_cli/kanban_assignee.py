"""Assignee validation for every CLI path that writes ``tasks.assignee``.

The defect class (three unclaimable cards by 2026-12-24, e.g. ``t_acb7258a`` unclaimable
3 h 25 m, ``t_3dcfda95`` 235 h): a card filed through ``hermes kanban create --assignee
hermes`` — or ``assign``/``reassign``/``request-review --reviewer``/``swarm --verifier`` to
a non-profile name. ``hermes`` is the default profile's *chat handle*, so
``profile_exists("hermes")`` is False and the dispatcher skips the card on every tick as
``skipped_nonspawnable``: invisible work, not failed work, while all other telemetry stays
green. The agent tool path was guarded (``plugins/kanban-assignee-guard``) but the CLI was
not, and the documented lesson did not stop the third occurrence — hence enforcement here.

Contract (deliberately stricter than the tool-hook guard, which rewrites-and-warns so the
agent's card still lands): the CLI **fails the command** (rc 2, argparse-style usage error)
naming the offending value, and names the correct profile id when the value is the known
chat handle (``hermes -> default``). A script that passed a handle gets a loud failure at
the moment it matters instead of a card that silently never dispatches. Absent/empty values
keep today's default behaviour; valid profile ids behave exactly as before.

Wired at the ``_HANDLERS`` layer of ``hermes_cli/kanban.py`` — the single dispatch shared
by the ``hermes kanban`` CLI and the ``/kanban`` slash entry — so every current and future
subcommand that writes an assignee validates through this one function. Filters that merely
*select* by assignee (``list --assignee``, ``tail --assignee``) are deliberately NOT
validated: a historical or dead assignee is a legitimate lookup key.
"""

from __future__ import annotations

import sys
from typing import Optional

#: Fallback when the peer module cannot answer; the failure mode of a stale fallback is a
#: less specific error message, never a wrongly-accepted value (profile_exists still gates).
_DEFAULT_HANDLE_FALLBACK = "hermes"

_CONSEQUENCE = (
    "A non-profile assignee is never spawnable: the dispatcher skips the card on every tick "
    "as skipped_nonspawnable, so the work is invisible, not failed. "
    "List valid profile ids with: hermes kanban assignees"
)


def default_profile_handle() -> str:
    """The @handle the host shows for its default profile — the value that is *not* a profile id."""
    try:
        from hermes_cli.subcommands.peer import DEFAULT_PROFILE_HANDLE
        if isinstance(DEFAULT_PROFILE_HANDLE, str) and DEFAULT_PROFILE_HANDLE.strip():
            return DEFAULT_PROFILE_HANDLE.strip()
    except Exception:  # pragma: no cover - import shape drift
        pass
    return _DEFAULT_HANDLE_FALLBACK


def assignee_error(value: Optional[str], *, field: str) -> Optional[str]:
    """Error text when *value* would produce an undispatchable assignee, else ``None``.

    ``field`` labels the offending CLI surface (e.g. ``--assignee``, ``swarm --verifier``)
    so the refusal names exactly what the caller typed where it typed it.
    """
    if value is None or not isinstance(value, str) or not value.strip():
        return None  # absent/empty: normal default-assignment behaviour, never blocked
    name = value.strip()
    try:
        from hermes_cli.profiles import profile_exists
        known = profile_exists(name)
    except Exception as exc:  # the checker itself broken must not wedge every write path
        print(f"kanban: assignee validation unavailable ({exc}); accepting {field} {value!r}",
              file=sys.stderr)
        return None
    if known:
        return None
    bare = name.lstrip("@").lower()
    handle = default_profile_handle()
    if bare == handle.lower():
        return (f"{field} {value!r} is not a Hermes profile id: '@{handle}' is the default "
                f"profile's chat handle, and its profile id is 'default'. {_CONSEQUENCE}")
    return f"{field} {value!r} is not a Hermes profile id. {_CONSEQUENCE}"
