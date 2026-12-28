"""Embedded kanban dispatcher: settings resolution and per-tick board work.

``GatewayKanbanWatchersMixin._kanban_dispatcher_watcher`` owns the loop,
the singleton lock and the health telemetry; everything that only needs the
``kanban_db`` module and the resolved settings lives here.
"""

from __future__ import annotations

import contextlib
import sqlite3
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

from gateway.kanban_watchers_common import _board_slugs, _cap_int, _positive_int_setting, logger


def _kbc():
    from hermes_cli import kanban_db_connect
    return kanban_db_connect


def _kbd():
    from hermes_cli import kanban_db_dispatch
    return kanban_db_dispatch

_CORRUPT_DB_MARKERS = ("file is not a database", "database disk image is malformed")


@dataclass
class _DispatcherSettings:
    """``kanban.*`` dispatch settings, resolved at boot.

    The concurrency caps (``max_spawn``, ``max_in_progress``,
    ``max_in_progress_per_profile``) are re-read every tick by
    :meth:`_KanbanDispatcher.refresh_caps`; everything else needs a restart.
    """

    interval: float
    max_spawn: Any
    max_in_progress: Optional[int]
    failure_limit: int
    stale_timeout_seconds: int
    reconcile_orphans: bool
    default_assignee: Optional[str]
    max_in_progress_per_profile: Optional[int]
    # Urgent admission lane (t_4600783e). ``urgent_burst`` is the extra slots
    # above ``max_in_progress`` a lane-eligible card may occupy; 0 (the default)
    # closes the lane and leaves the host cap exactly as strict as before.
    # Re-read every tick like the other caps, so opening or narrowing the lane
    # needs no restart.
    urgent_burst: int = 0
    urgent_priority: int = 0


def _resolve_dispatcher_settings(kanban_cfg: dict, kb: Any) -> _DispatcherSettings:
    """Parse and log the dispatcher settings in their established order."""
    try:
        interval = float(kanban_cfg.get("dispatch_interval_seconds", 60) or 60)
    except (ValueError, TypeError):
        logger.warning("kanban dispatcher: invalid dispatch_interval_seconds=%r, using default 60",
                       kanban_cfg.get("dispatch_interval_seconds"))
        interval = 60.0
    interval = max(interval, 1.0)  # sanity floor — tighter than this is a footgun

    max_spawn = kanban_cfg.get("max_spawn")
    if max_spawn is not None:
        logger.info("kanban dispatcher: max_spawn=%s", max_spawn)

    # Cap simultaneously running tasks so slow workers don't pile up and time
    # out. Explicit config wins; otherwise a memory-derived default (unbounded
    # fan-out swap-thrashes small hosts), or None where total memory can't be read.
    max_in_progress = _positive_int_setting(kanban_cfg, "max_in_progress")
    effective_max_in_progress = _kbd().resolve_max_in_progress(max_in_progress)
    if max_in_progress is None and effective_max_in_progress is not None:
        logger.info(
            "kanban dispatcher: kanban.max_in_progress unset; using "
            "memory-derived default max_in_progress=%d "
            "(set kanban.max_in_progress in config.yaml to override)",
            effective_max_in_progress,
        )

    raw_failure_limit = kanban_cfg.get("failure_limit", kb.DEFAULT_FAILURE_LIMIT)
    try:
        failure_limit = int(raw_failure_limit)
    except (TypeError, ValueError):
        logger.warning("kanban dispatcher: invalid kanban.failure_limit=%r; using default %d",
                       raw_failure_limit, kb.DEFAULT_FAILURE_LIMIT)
        failure_limit = kb.DEFAULT_FAILURE_LIMIT
    if failure_limit < 1:
        logger.warning("kanban dispatcher: kanban.failure_limit=%r is below 1; using default %d",
                       raw_failure_limit, kb.DEFAULT_FAILURE_LIMIT)
        failure_limit = kb.DEFAULT_FAILURE_LIMIT

    # 0 disables stale detection.
    raw_stale = kanban_cfg.get("dispatch_stale_timeout_seconds", 0)
    try:
        stale_timeout_seconds = int(raw_stale or 0)
    except (TypeError, ValueError):
        logger.warning("kanban dispatcher: invalid kanban.dispatch_stale_timeout_seconds=%r; "
                       "disabling stale detection", raw_stale)
        stale_timeout_seconds = 0

    # Fallback profile for tasks created without an assignee (e.g. via the
    # dashboard). Empty (the schema default) keeps skipping them.
    # When set, the dispatcher applies it to unassigned ready tasks instead of skipping them indefinitely
    # (#27145). Empty string (the schema default) means "no fallback, keep skipping" — backward-compatible
    # with existing installs.
    default_assignee = (kanban_cfg.get("default_assignee") or "").strip() or None
    if default_assignee:
        logger.info("kanban dispatcher: default_assignee=%r (unassigned ready tasks "
                    "will route to this profile)", default_assignee)

    # Urgent admission lane. Resolved by the shared pure resolvers so the boot
    # snapshot and the per-tick re-read cannot disagree about what a bad value
    # means (see hermes_cli.kanban_db_dispatch for the policy text).
    urgent_priority = _kbd().urgent_priority_threshold(kanban_cfg)
    urgent_burst = _kbd().urgent_burst_slots(kanban_cfg, "ok")
    _configured_burst = _kbd().configured_urgent_burst(kanban_cfg)
    if _configured_burst is not None and _configured_burst > _kbd().URGENT_BURST_MAX:
        # t_a4b87a6a closure audit 2026-12-23: the capacity lane set
        # kanban.urgent_burst=20 expecting twenty above-cap slots; the shipped
        # ceiling resolves that to 4 and the boot line below announced
        # "kanban.urgent_burst=4" as if 4 had been configured — the lane's
        # effective width silently disagreed with the operator knob by 5x and
        # nothing named the reason. The clamp stays (it bounds host
        # oversubscription above the cap); what was missing was the sentence.
        # Same cap-change filter contract as the lane line below: no literal
        # "max_in_progress" here.
        logger.warning(
            "kanban dispatcher: kanban.urgent_burst=%d exceeds the shipped "
            "burst ceiling %d; the urgent admission lane runs %d extra slot(s). "
            "Raise URGENT_BURST_MAX in hermes_cli/kanban_db_dispatch.py to "
            "widen the lane deliberately.",
            _configured_burst, _kbd().URGENT_BURST_MAX, urgent_burst,
        )
    if urgent_burst:
        _eligibility = (
            f"cards marked urgent or at priority >= {urgent_priority}"
            if urgent_priority > 0
            else "cards marked urgent only (priority fallback off)"
        )
        # Wording is load-bearing: this boot line must NOT contain the literal
        # "max_in_progress". tests/gateway/test_kanban_dispatcher_live_caps.py
        # asserts the exact set of cap-related boot lines by filtering on that
        # substring, and an urgent-lane line caught by that filter reads as a
        # cap-change log that never happened. It names its own knob instead.
        logger.info(
            "kanban dispatcher: urgent admission lane OPEN — up to %d extra "
            "slot(s) above the host cap for %s (kanban.urgent_burst=%d; never "
            "more than one admission per tick, never while memory pressure is "
            "critical, and a running worker is never preempted)",
            urgent_burst, _eligibility, urgent_burst,
        )

    return _DispatcherSettings(
        interval=interval,
        max_spawn=max_spawn,
        max_in_progress=effective_max_in_progress,
        failure_limit=failure_limit,
        stale_timeout_seconds=stale_timeout_seconds,
        # Requeue 'running' cards with broken claim bookkeeping (zombie-card
        # reconciliation); false keeps orphans frozen for manual forensics.
        reconcile_orphans=bool(kanban_cfg.get("reconcile_orphans", True)),
        default_assignee=default_assignee,
        # Per-profile concurrency cap: no single profile's local model / API
        # quota / browser pool gets overwhelmed by a fan-out.
        max_in_progress_per_profile=_positive_int_setting(kanban_cfg, "max_in_progress_per_profile"),
        urgent_burst=urgent_burst,
        urgent_priority=urgent_priority,
    )


class _UntrustedCapRead(Exception):
    """This tick's config read cannot replace the live caps; the message names why."""


def _spawn_cap(raw: Any) -> Optional[int]:
    # bool is an int subclass, and ``max_spawn: yes`` is a typo, not a cap of 1.
    if raw is None or (isinstance(raw, int) and not isinstance(raw, bool)):
        return raw
    raise _UntrustedCapRead(f"kanban.max_spawn={raw!r} is not an integer")


def _positive_cap(key: str, raw: Any) -> Optional[int]:
    value = _cap_int(raw)
    if raw is not None and value is None:
        raise _UntrustedCapRead(f"kanban.{key}={raw!r} is not an integer >= 1")
    return value


_LIVE_CAP_PARSERS = {
    "max_spawn": _spawn_cap,
    "max_in_progress": lambda raw: _kbd().resolve_max_in_progress(_positive_cap("max_in_progress", raw)),
    "max_in_progress_per_profile": lambda raw: _positive_cap("max_in_progress_per_profile", raw),
    # The urgent lane travels with the caps for the same reason: a bad value must
    # keep the last good lane rather than silently closing (or widening) it, and a
    # mid-save truncation of these keys is the same race the caps guard against.
    # Memory pressure is NOT applied here — the tick applies it itself, so a
    # critical-pressure tick closes the lane without a config write.
    "urgent_burst": lambda raw: _kbd().urgent_burst_slots({"urgent_burst": raw}, "ok"),
    "urgent_priority": lambda raw: _kbd().urgent_priority_threshold({"urgent_priority": raw}),
}


def _live_caps(load_config) -> dict:
    """The three caps from a fresh config read; raises ``_UntrustedCapRead`` instead of guessing."""
    from hermes_cli.config import get_config_path, read_raw_config
    from hermes_cli.config_backend import config_cache_version_or_none
    from hermes_cli.config_read_errors import FailedConfigRead
    path = get_config_path()
    try:
        before = config_cache_version_or_none(path)
        raw, cfg = read_raw_config(), load_config()
        after = config_cache_version_or_none(path)
    except Exception as exc:  # health: allow BLE001 -- load_config can raise OSError/YAML/decode mid-write; the last good caps must keep serving
        raise _UntrustedCapRead(f"cannot load config: {exc}") from exc
    # Two reads: a save landing between them pairs one file's checks with another file's caps.
    # The signature catches a save that changed the bytes or the timestamps.
    if before != after:
        raise _UntrustedCapRead("config.yaml changed during the read")
    if isinstance(cfg, FailedConfigRead) or isinstance(raw, FailedConfigRead):
        raise _UntrustedCapRead("config.yaml could not be read")
    if not raw:
        raise _UntrustedCapRead("config.yaml is empty")
    kanban_cfg = cfg.get("kanban")
    # The loader ignores a bare ``kanban:`` (a file cut off mid-save), so check the file itself.
    if not isinstance(kanban_cfg, dict) or ("kanban" in raw and not isinstance(raw["kanban"], dict)):
        raise _UntrustedCapRead("the kanban section is not a mapping")
    # A truncate-then-restore of the same bytes inside one coarse-clock tick leaves the signature
    # unchanged, so the file the checks read must also vouch for the load: the loader never drops
    # a cap the file sets, and a load that did came from the truncated file. A key the managed
    # overlay sets (``null`` included) legitimately replaces the file's value, so it is exempt.
    from hermes_cli.managed_scope import load_managed_config
    managed_kanban = (load_managed_config() or {}).get("kanban")
    managed_keys = managed_kanban.keys() if isinstance(managed_kanban, dict) else ()
    raw_kanban = raw.get("kanban") or {}
    dropped = [key for key in _LIVE_CAP_PARSERS if key not in managed_keys
               and raw_kanban.get(key) is not None and kanban_cfg.get(key) is None]
    if dropped:
        raise _UntrustedCapRead(f"the load lost kanban.{dropped[0]} that config.yaml sets (a save interleaved it)")
    return {key: parse(kanban_cfg.get(key)) for key, parse in _LIVE_CAP_PARSERS.items()}


class _KanbanDispatcher:
    """Per-tick board work for the embedded dispatcher (runs in worker threads).

    Boards are enumerated every tick so a board created mid-run is picked up
    without a restart. Corrupt-looking board DBs are quarantined per
    fingerprint and retried after ``CORRUPT_BOARD_RETRY_AFTER_SECONDS``:
    transient WAL/open races can look like "malformed" for one tick.
    """

    CORRUPT_BOARD_RETRY_AFTER_SECONDS = 300

    def __init__(self, kb: Any, settings: _DispatcherSettings) -> None:
        self.kb = kb
        self.settings = settings
        self.disabled_corrupt_boards: dict[str, tuple[tuple[str, int | None, int | None], float]] = {}
        self._cap_read_warned = False

    def refresh_caps(self, load_config) -> None:
        """Re-read the concurrency caps so a config edit applies on the next tick.

        A frozen boot snapshot meant editing ``kanban.max_in_progress`` needed a
        gateway restart, and a restart strands in-flight workers. A removed key
        returns to its boot meaning (``max_spawn`` unset, the memory-derived
        ``max_in_progress`` default, no per-profile cap). A read that cannot be
        trusted keeps every current cap: an unreadable or empty file (an editor
        mid-save truncates before it writes, and the loader's defaults would
        lift a ``max_spawn: 0`` pause), a ``kanban`` section that is not a
        mapping, or a cap that is not a valid number (a string ``max_spawn``
        made every tick raise). Warned once per bad stretch, not per tick.
        """
        try:
            live = _live_caps(load_config)
        except _UntrustedCapRead as exc:
            if not self._cap_read_warned:
                logger.warning("kanban dispatcher: cap re-read skipped (%s); keeping the current caps", exc)
                self._cap_read_warned = True
            return
        self._cap_read_warned = False
        for key, value in live.items():
            old = getattr(self.settings, key)
            if value != old:
                logger.info("kanban dispatcher: %s %s -> %s (config changed; applies without a restart)",
                            key, old, value)
                setattr(self.settings, key, value)

    def _board_slugs(self) -> list:
        return _board_slugs(self.kb)

    def board_db_fingerprint(self, slug: str) -> tuple[str, int | None, int | None]:
        from hermes_cli import kanban_db as _kb
        with _kb.pin_first_board_resolution():
            path = self.kb.kanban_db_path(slug)
        try:
            resolved = str(path.expanduser().resolve())
        except Exception:
            resolved = str(path)
        try:
            stat = path.stat()
        except OSError:
            return (resolved, None, None)
        return (resolved, stat.st_mtime_ns, stat.st_size)

    def is_corrupt_board_db_error(self, exc: Exception) -> bool:
        if isinstance(exc, _kbc().KanbanDbCorruptError):
            return True
        return isinstance(exc, sqlite3.DatabaseError) and any(m in str(exc).lower() for m in _CORRUPT_DB_MARKERS)

    def _quarantine_lifted(self, slug: str, fingerprint: tuple) -> bool:
        """Return False while *slug* stays quarantined; lift (and log) otherwise."""
        disabled_entry = self.disabled_corrupt_boards.get(slug)
        if disabled_entry is None:
            return True
        disabled_fingerprint, disabled_at = disabled_entry
        age = time.monotonic() - disabled_at
        if disabled_fingerprint == fingerprint and age < self.CORRUPT_BOARD_RETRY_AFTER_SECONDS:
            return False
        if disabled_fingerprint == fingerprint:
            logger.info("kanban dispatcher: board %s database fingerprint unchanged "
                        "after %.0fs quarantine; retrying dispatch", slug, age)
        else:
            logger.info("kanban dispatcher: board %s database changed; retrying dispatch", slug)
        self.disabled_corrupt_boards.pop(slug, None)
        return True

    def tick_once_for_board(self, slug: str, *, spawn_fn=None,
                            reclaim_only: bool = False) -> Optional[object]:
        """Run one dispatch_once for a specific board.

        The per-board DB is opened explicitly so boards never share a
        connection or claim across each other. ``spawn_fn`` is an optional
        ``dispatch_once`` override (tests); ``None`` keeps the production
        default spawn, so the shipped path is untouched.

        ``reclaim_only`` runs the shipped reclaim/promote phase and nothing
        else: it forces ``max_spawn=0``, and ``_tick_spawn_budget`` returns
        ``(False, None)`` for it because ``running_count >= 0`` always holds
        (``kanban_db_dispatch.py:2131``), so ``_dispatch_once_locked`` returns
        at its ``may_spawn`` gate right after the reclaim at ``:2246``. Nothing
        is claimed or spawned, and the reclaim still runs under the board's own
        dispatch tick lock — which is why this reuses ``dispatch_once`` instead
        of re-implementing the sweep, and why a concurrent CLI dispatcher
        cannot race the same reclaim twice.
        """
        conn = None
        fingerprint = self.board_db_fingerprint(slug)
        if not self._quarantine_lifted(slug, fingerprint):
            return None
        kwargs = {k: v for k, v in asdict(self.settings).items() if k != "interval"}
        if reclaim_only:
            kwargs["max_spawn"] = 0
        if spawn_fn is not None:
            kwargs["spawn_fn"] = spawn_fn
        try:
            # No explicit init_db(): connect() runs the migration once per
            # process (see the matching note in the notifier collector).
            # Pin-first: the tick is machine flow — on a box whose env pins
            # HERMES_KANBAN_DB every enumerated slug must resolve to the pinned
            # file, or the dispatcher reads per-slug DBs nobody writes.
            from hermes_cli import kanban_db as _kb
            # Same scope the auto-decompose tick installs: the hook fired by
            # dispatch_once runs off-turn, where get_secret fails closed (#151126).
            with _default_profile_secret_scope(), _kb.pin_first_board_resolution():
                conn = _kbc().connect(board=slug)
                return _kbd().dispatch_once(conn, board=slug, **kwargs)
        except Exception as exc:
            if self.is_corrupt_board_db_error(exc):
                self.disabled_corrupt_boards[slug] = (fingerprint, time.monotonic())
                logger.error(
                    "kanban dispatcher: board %s database %s is not a valid "
                    "SQLite database; pausing dispatch for this board until "
                    "the file changes, the gateway restarts, or the "
                    "quarantine timer expires. Move or restore the file, "
                    "then run `hermes kanban init` if you need a fresh board.",
                    slug, fingerprint[0],
                )
                return None
            logger.exception("kanban dispatcher: tick failed on board %s", slug)
            return None
        finally:
            if conn is not None:
                with contextlib.suppress(Exception):
                    conn.close()

    def _board_candidate(self, slug: str) -> Optional[tuple[int, int]]:
        """Best-ranked unclaimed spawnable candidate on one board as
        ``(priority, created_at)``; ``None`` when there is none or the peek
        fails.

        Read-only probe for :meth:`ordered_board_slugs`. It mirrors the
        dispatcher's own lane order (``_lane_rows``: unclaimed rows, priority
        DESC then age; the review lane only while review dispatch is on, and
        only ready rows may lean on ``default_assignee``) but deliberately
        does NOT re-run the profile/respawn/per-profile gates: a top row the
        lane loop would refuse this tick merely ranks its board first and
        spawns nothing, and the untouched budget still reaches the next board
        in the same tick. Fails open to ``None`` (rank last) on any read
        error — a broken board must never brick the tick ordering.
        """
        statuses = ["ready"]
        if _kbd().review_dispatch_enabled():
            statuses.append("review")
        conn = None
        try:
            from hermes_cli import kanban_db as _kb
            with _kb.pin_first_board_resolution():
                conn = _kbc().connect(board=slug)
            row = conn.execute(
                f"SELECT priority, created_at FROM tasks "
                f"WHERE status IN ({','.join('?' * len(statuses))}) "
                "AND claim_lock IS NULL "
                "AND (assignee IS NOT NULL OR (status = 'ready' AND ?)) "
                "ORDER BY priority DESC, created_at ASC LIMIT 1",
                (*statuses, self.settings.default_assignee is not None),
            ).fetchone()
        except Exception:  # health: allow BLE001 -- fail-open read probe: a board that cannot answer the peek ranks last, it must never brick the tick ordering
            logger.debug("kanban dispatcher: ranking peek failed on board %s", slug,
                         exc_info=True)
            return None
        finally:
            if conn is not None:
                with contextlib.suppress(Exception):
                    conn.close()
        if row is None:
            return None
        return (int(row["priority"] or 0), int(row["created_at"] or 0))

    def ordered_board_slugs(self) -> list:
        """This tick's board order: the board holding the globally-best card
        dispatches first.

        ``max_in_progress`` is a HOST cap — every board's running workers
        count against one budget (``count_running_tasks_other_boards``) — but
        the loop dispatched boards in enumeration order, which is always
        ``default`` first. With a shared cap, board order IS allocation: the
        first board with any spawnable card took every freed slot whatever
        its priority or age, and later boards starved (measured 2026-12-08: a
        non-default board with 0 run starts for 7h while ``default`` started
        ~12). So when the host cap is in force, rank boards by their best
        candidate (priority DESC, then age ASC) — global priority-then-age at
        board granularity; the board with the global winner claims the freed
        slot first, and the claim lands before any other board re-reads the
        budget. Boards with no candidate keep the old enumeration order
        behind the ranked ones, and ties fall back to enumeration order, so a
        tick where nothing is spawnable dispatches exactly the old loop. With
        the host cap unset the boards do not contend for a slot at all, so
        the enumeration order is returned untouched — single-board and
        uncapped behaviour are byte-for-byte unchanged.
        """
        slugs = self._board_slugs()
        if len(slugs) < 2 or self.settings.max_in_progress is None:
            return slugs
        ranked = []
        for idx, slug in enumerate(slugs):
            candidate = self._board_candidate(slug)
            if candidate is None:
                ranked.append(((1, 0, 0, idx), slug))
            else:
                priority, created_at = candidate
                ranked.append(((0, -priority, created_at, idx), slug))
        ranked.sort(key=lambda entry: entry[0])
        return [slug for _key, slug in ranked]

    def tick_once(self, *, spawn_fn=None) -> list[tuple[str, Optional[object]]]:
        """Run one dispatch_once per board, in host-fair board order
        (:meth:`ordered_board_slugs`). Returns (slug, result) pairs in the
        order the boards were dispatched. ``spawn_fn`` is an optional
        ``dispatch_once`` override (tests).

        Order inside the tick is load-bearing: reclaim, then rank, then
        dispatch. Ranking first would read a running count that a board's own
        reclaim is about to invalidate mid-tick — see
        :meth:`preflight_reclaim`. The inversion recorder runs last so it
        observes the tick that just happened, not the state before it. When
        boards do not contend for a shared host cap (single board, or the cap
        unset) none of this runs and the tick is the old loop unchanged.
        """
        slugs = self._board_slugs()
        contended = len(slugs) > 1 and self.settings.max_in_progress is not None
        if contended:
            self.preflight_reclaim()
        order = self.ordered_board_slugs() if contended else slugs
        results = [
            (slug, self.tick_once_for_board(slug, spawn_fn=spawn_fn))
            for slug in order
        ]
        if contended:
            # Observational only: a fairness line must never cost a dispatch. But
            # a silent swallow hides instrument bugs (a wrong-shaped field once
            # made this recorder never fire at all), so the failure leaves a
            # traceback at debug level instead of vanishing.
            try:
                self._record_fairness_inversions(results)
            except Exception:  # health: allow BLE001 -- an observer must never cost a dispatch; the traceback stays at debug so a broken instrument is still findable
                logger.debug("kanban dispatcher: fairness inversion check failed",
                             exc_info=True)
        return results

    def preflight_reclaim(self) -> list[tuple[str, Optional[object]]]:
        """Reclaim dead/stale workers on every board BEFORE the boards are ranked.

        Why: ``dispatch_once`` runs its reclaim phase first
        (``kanban_db_dispatch.py:2246``) and computes the spawn budget only
        after it (``:2257``). So a board whose own crash sweep frees capacity
        refills that capacity inside the same call, and the host-fair order from
        :meth:`ordered_board_slugs` — computed once, before the loop, from a
        running count that the sweep has just invalidated — never sees the slot.
        Measured 2026-12-09: 4 of 28 spawning ticks logged one board reporting
        ``spawned=1`` beside ``crashed=1..2``, including the 07:56:08 boot tick
        where a pri-3 card on ``default`` took a slot while a pri-4 card on
        ``oneup-erpnext-later-beta-prep`` waited. That is the exact inversion
        the board ranking exists to remove, re-opened through reclaim timing.

        Reclaiming every board up front puts freed capacity in front of the
        ranking, so the slot goes to the globally best-ranked card instead of to
        whichever board happened to own a dead worker. Cost is one reclaim-only
        tick per board per tick (a few indexed reads; no spawns, no claims) on
        the contended path only.

        Fails open by construction: every board goes through
        :meth:`tick_once_for_board`, which quarantines a corrupt board DB and
        logs-and-continues on anything else, so a board that faults here still
        dispatches normally later in the same tick.
        """
        reclaimed_any: list[tuple[str, Optional[object]]] = []
        for slug in self._board_slugs():
            res = self.tick_once_for_board(slug, reclaim_only=True)
            if res is None:
                continue
            reclaimed = getattr(res, "reclaimed", 0) or 0
            crashed = len(getattr(res, "crashed", ()) or ())
            timed_out = len(getattr(res, "timed_out", ()) or ())
            if reclaimed or crashed or timed_out:
                # The dispatch-phase line only logs when a board spawned, so
                # without this a capacity-freeing sweep would be invisible.
                logger.info(
                    "kanban dispatcher preflight [%s]: reclaimed=%d crashed=%d "
                    "timed_out=%d (capacity freed before ranking; this tick's "
                    "order sees it)",
                    slug, reclaimed, crashed, timed_out,
                )
            reclaimed_any.append((slug, res))
        return reclaimed_any

    def _record_fairness_inversions(self, results: list[tuple[str, Optional[object]]]) -> None:
        """Record, never prevent, a board-granularity inversion in this tick.

        The ranking key is a board's BEST card, while the lane loop applies the
        profile/respawn/per-profile gates and may therefore spawn a LOWER card
        from that same board (``_board_candidate`` deliberately does not re-run
        those gates, so a board whose top row is refused still ranks first). If
        a better card on another board went unserved in the same tick, the
        observable outcome is 'a lower-priority card won the slot' — true, and
        invisible without this line.

        Accepted as a limitation of board-granularity ranking on 2026-12-09:
        making the rank key spawnability-aware means duplicating the lane loop's
        whole gate set (including cross-board per-profile counts) in a read-only
        probe that must stay fail-open, and drift between the two copies is its
        own fairness bug. This recorder is what turns that limitation from an
        assumption into a measurement. Strictly observational: any error here
        is swallowed, because a fairness log line must never cost a dispatch.
        """
        served: dict[str, int] = {}
        for slug, res in results or []:
            # DispatchResult.spawned holds (task_id, assignee, workspace_path)
            # triples (``kanban_db_dispatch.py:81``), not ids.
            for entry in (getattr(res, "spawned", ()) or ()) if res is not None else ():
                tid = entry[0] if isinstance(entry, (tuple, list)) and entry else entry
                if not isinstance(tid, str):
                    continue
                conn = None
                try:
                    from hermes_cli import kanban_db as _kb
                    with _kb.pin_first_board_resolution():
                        conn = _kbc().connect(board=slug)
                    row = conn.execute(
                        "SELECT priority FROM tasks WHERE id = ?", (tid,)
                    ).fetchone()
                except Exception:  # health: allow BLE001 -- read-only priority peek feeding one log line; a failed read must never change a dispatch decision
                    logger.debug("kanban dispatcher: fairness priority read failed "
                                 "for %s/%s", slug, tid, exc_info=True)
                    row = None
                finally:
                    if conn is not None:
                        with contextlib.suppress(Exception):
                            conn.close()
                if row is not None:
                    pri = int(row["priority"] or 0)
                    prev = served.get(slug)
                    served[slug] = pri if prev is None else min(prev, pri)
        if not served:
            return  # nothing was served this tick, so nothing could have beaten anything
        unserved: list[tuple[int, str]] = []
        for slug, _res in results or []:
            if slug in served:
                continue
            best = self._board_candidate(slug)
            if best is not None:
                unserved.append((best[0], slug))
        if not unserved:
            return
        best_priority, best_slug = max(unserved)
        for slug, lowest_spawned in served.items():
            if best_priority > lowest_spawned:
                logger.info(
                    "kanban dispatcher fairness inversion: board %s spawned a "
                    "pri-%d card while board %s held an unserved pri-%d card this "
                    "tick (board-level ranking keys on best card; the lane loop "
                    "may refuse it and spawn lower — accepted limitation, recorded "
                    "not prevented)",
                    slug, lowest_spawned, best_slug, best_priority,
                )

    def ready_nonempty(self) -> bool:
        """Is there a ready+assigned+unclaimed task on ANY board the dispatcher would spawn for?

        Control-plane lanes (e.g. ``orion-cc``) are pulled by terminals via
        ``claim_task`` and never spawnable — a queue full of those is
        "correctly idle", not "stuck". The review column is probed only when
        review dispatch is on (same gate as the dispatcher): a task waiting
        for a human reviewer is idle, not stuck.
        """
        kbd = _kbd()
        _review_probe = kbd.review_dispatch_enabled()
        from hermes_cli import kanban_db as _kb
        with _kb.pin_first_board_resolution():
            for slug in self._board_slugs():
                conn = None
                try:
                    conn = _kbc().connect(board=slug)
                    if kbd.has_spawnable_ready(conn) or (_review_probe and kbd.has_spawnable_review(conn)):
                        return True
                except Exception:
                    continue
                finally:
                    if conn is not None:
                        with contextlib.suppress(Exception):
                            conn.close()
        return False

    def auto_decompose_tick(self, auto_decompose_per_tick: int) -> int:
        """Auto-decompose up to N triage tasks across all boards into ready workgraphs.

        Runs before dispatch fans out; the per-tick cap keeps a bulk triage
        load from burst-spending the aux LLM. Returns the number decomposed.
        """
        try:
            from hermes_cli import kanban_decompose as _decomp
            from hermes_cli.kanban_triage import retry as _retry
            from hermes_cli.kanban_db import scoped_current_board
        except Exception as exc:  # pragma: no cover
            logger.warning("kanban auto-decompose: import failed (%s); skipping", exc)
            return 0
        attempted = 0
        successes = 0
        from hermes_cli import kanban_db as _kb
        with _default_profile_secret_scope(), _kb.pin_first_board_resolution():
            for slug in self._board_slugs():
                if attempted >= auto_decompose_per_tick:
                    break
                # The decomposer connects with no board kwarg. Pin the board for this context only: an
                # env pin is process-wide, so for the whole aux-LLM call every gateway turn, kanban tool
                # and spawned subprocess that names no board would resolve this one instead.
                with scoped_current_board(slug):
                    try:
                        triage_ids = _retry.without_deferred(_decomp.list_triage_ids())
                    except Exception as exc:
                        logger.debug("kanban auto-decompose: list_triage_ids failed on board %s (%s)", slug, exc)
                        triage_ids = []
                    for tid in triage_ids:
                        if attempted >= auto_decompose_per_tick:
                            break
                        attempted += 1
                        successes += self._decompose_one(_decomp, slug, tid)
        return successes

    @staticmethod
    def _decompose_one(_decomp: Any, slug: str, tid: str) -> int:
        """Decompose one triage task; returns 1 on success, 0 otherwise. A failed card waits before a
        later tick may bill it again."""
        try:
            outcome = _decomp.decompose_task(tid, author="auto-decomposer")
        except Exception:
            logger.exception("kanban auto-decompose: decompose_task crashed on %s", tid)
            _defer_failed_card(slug, tid, "decomposer crashed")
            return 0
        if not outcome.ok:
            _defer_failed_card(slug, tid, outcome.reason, retry=not outcome.has_graph)
            return 0
        if outcome.fanout and outcome.child_ids:
            logger.info("kanban auto-decompose [%s]: %s → %d children", slug, tid, len(outcome.child_ids))
        else:
            logger.info("kanban auto-decompose [%s]: %s → single task (no fanout)", slug, tid)
        return 1


def _defer_failed_card(slug: str, tid: str, reason: str, *, retry: bool = True) -> None:
    """Record the failure on the card and say when it is tried again."""
    from hermes_cli.kanban_triage import retry as _retry
    try:
        failure = _retry.record_failure(tid, reason, retry=retry)
    except sqlite3.Error:
        logger.exception("kanban auto-decompose [%s]: could not record the failure of %s", slug, tid)
        return
    if failure is None:  # left triage meanwhile
        return
    wait = f"next try in {int(failure['retry_at'] - time.time())}s" if retry else "waiting for the card to change"
    logger.warning("kanban auto-decompose [%s]: %s failed (attempt %d): %s; %s",
                   slug, tid, failure["attempt"], reason, wait)


@contextlib.contextmanager
def _default_profile_secret_scope():
    """Install the gateway launch profile's secret scope while multiplexing is on.

    The tick runs via ``_to_thread_process_service`` in a fresh context, so no
    per-turn scope exists and ``get_secret`` fails closed. The decomposer's aux
    LLM reads ``auxiliary.*`` from ``get_hermes_home()``, so its credentials come
    from that same home. A single-profile tick binds nothing (process-env reads
    as always) but enters as a ``launch_body``: if a second profile switches the
    gateway to fail-closed mid-tick, its reads resolve the launch profile's keys
    instead of raising ``UnscopedSecretError``.
    """
    from agent.secret_scope import is_multiplex_active, reset_secret_scope, set_secret_scope
    from hermes_constants import get_hermes_home
    from tui_gateway.launch_profile_policy import launch_body, owner_secret_scope

    if not is_multiplex_active():
        with launch_body():
            yield
        return
    token = set_secret_scope(owner_secret_scope(Path(get_hermes_home())), profile_home=str(get_hermes_home()))
    try:
        yield
    finally:
        reset_secret_scope(token)


def _log_spawn_results(results: Optional[list]) -> bool:
    """Log per-board spawn summaries; returns whether any board spawned."""
    any_spawned = False
    for slug, res in (results or []):
        if res is not None and getattr(res, "spawned", None):
            any_spawned = True
            # Quiet by default: an idle gateway stays silent.
            logger.info(
                "kanban dispatcher [%s]: spawned=%d reclaimed=%d "
                "crashed=%d timed_out=%d promoted=%d auto_blocked=%d",
                slug, len(res.spawned), res.reclaimed,
                len(res.crashed) if hasattr(res.crashed, "__len__") else 0,
                len(res.timed_out) if hasattr(res.timed_out, "__len__") else 0,
                res.promoted,
                len(res.auto_blocked) if hasattr(res.auto_blocked, "__len__") else 0,
            )
    return any_spawned
