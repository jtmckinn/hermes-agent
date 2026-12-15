"""``cron/bot_chat_pending``: Bot Chat outputs whose target owner was not running yet.

``defer`` parks one (a cross-profile target whose gateway is down or still starting, or a live
target that refused for its own state — its inbound FIFO at the admission cap), and
the retired CLI lane left records of the same shape behind. Each still-``queued`` record is handed,
under its own id, to the target profile's live owner through the canonical
``bots.live_delivery.deliver_to_live_owner`` door (idempotent per id). Records are
never deleted: they keep their final status as evidence, exactly as the old drain did.
A ``claimed`` record was an uncertain CLI turn and is never resent.

The retry is BOUNDED: after ``PARK_MAX_AGE_S`` a record that never got its room is booked as
``expired`` (with its attempt count and last error) instead of queueing forever behind a target
that never clears, so an undeliverable alert becomes a visible piece of evidence rather than an
invisible infinite queue. ``cron/bot_chat_pending`` is read by the profile's drop-watch, which
pages PARKED (aging) and PARK-EXPIRED (this disposition).
"""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from hermes_dir_acl import make_user_dir

from hermes_constants import get_hermes_home
from utils import atomic_json_write

logger = logging.getLogger(__name__)
_warned: set[Path] = set()

# How long one output may park before it is booked as ``expired`` evidence instead of waiting for a
# target that never clears. Sized from the measured worst case of the defect this bounds: the pve
# Bot Chat's FIFO sat at the 32-row cap for ~3 h on 2026-12-11 while one long turn ran, and a
# park that outlives a full shift is stale information by then, not a pending delivery.
PARK_MAX_AGE_S = float(os.environ.get("BOT_CHAT_PARK_MAX_AGE_S", 6 * 3600))
# Nanosecond epoch floor (1973). Below it a stamp is a retired CLI lane's ordering counter, not a
# time, and must never be read as "parked before the universe".
_EPOCH_NS_FLOOR = 10 ** 17


def _stamp_parked_at(record: dict, path: Path) -> None:
    """Give a record this version did not create a durable park time, once.

    The file's own mtime is the only age evidence a retired CLI-era record carries, and it stops
    being usable the moment the first retry writes the record — so it is copied into the record
    before that happens and is never recomputed afterwards.
    """
    if record.get("parked_at"):
        return
    try:
        record["parked_at"] = int(path.stat().st_mtime * 1e9)
    except OSError:
        pass  # Undated: an unknown age never expires a delivery.


def parked_age_s(record: dict) -> float | None:
    """Seconds since the record was parked, or None when it carries no usable timestamp.

    ``parked_at`` is epoch nanoseconds, written by ``defer`` and back-filled once from the file's
    mtime. A record this function cannot date is never expired by age: a wrong age is worse than no
    bound, which is how the retired lane's small ``sequence`` counters must be treated.
    """
    try:
        stamp = int(record.get("parked_at") or 0)
    except (TypeError, ValueError):
        return None
    if stamp < _EPOCH_NS_FLOOR:
        return None
    return max(0.0, (time.time_ns() - stamp) / 1e9)


def defer(key: str, job: dict, content: str, home: Path, *, for_failure: bool,
          raw: bool = False, author: dict | None = None) -> None:
    """Park one never-admitted output under its delivery id; a later tick hands it to the owner."""
    import time
    root = get_hermes_home().resolve() / "cron" / "bot_chat_pending"
    make_user_dir(root, parents=True, exist_ok=True, mode=0o700)
    path = root / f"{key}.json"
    if not path.exists():  # an existing record (queued or already transferred) keeps its status
        atomic_json_write(path, dict(
            id=key, status="queued", job={k: job[k] for k in ("id", "name") if k in job}, content=content,
            home=str(home), for_failure=for_failure, sequence=time.time_ns(),
            parked_at=time.time_ns(),
            **({"raw": True} if raw else {}), **({"author": author} if author else {})),
            fsync_dir=True, mode=0o600)


def _queued(root: Path) -> list[tuple[Path, dict]]:
    found = []
    for path in root.glob("*.json"):
        try:
            record = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(record, dict):
                raise ValueError(f"expected a JSON object, got {type(record).__name__}")
        except (OSError, ValueError) as exc:
            if path not in _warned:
                _warned.add(path)
                logger.error("Unreadable legacy Bot Chat pending record %s kept as evidence: %s", path, exc)
            continue
        if record.get("status") == "queued":
            found.append((path, record))
    return sorted(found, key=lambda item: (item[1].get("sequence", 0), item[0].name))


def _malformed(record: dict) -> str:
    """Why *record* can never be handed off (empty when its required fields are usable)."""
    missing = [key for key in ("id", "home", "content")
               if not isinstance(record.get(key), str) or not record.get(key)]
    if missing:
        return f"malformed legacy bot-chat record (missing {', '.join(missing)}); not delivered"
    if not isinstance(record.get("job") or {}, dict):
        return "malformed legacy bot-chat record (job is not an object); not delivered"
    return ""


def _dispose(path: Path, record: dict) -> bool:
    """Decide one queued record in place; False leaves it queued for a later tick."""
    from cron.scheduler_delivery import BOT_CHAT_POLICY_PLATFORM, bot_chat_message
    from gateway.warning_notifications import warning_notifications_enabled
    from hermes_cli.config_effective import load_user_config_effective
    from bots.live_delivery import deliver_to_live_owner, find_canonical_live_owner

    if reason := _malformed(record):
        record.update(status="ambiguous", error=reason)
        return True
    _stamp_parked_at(record, path)
    age_s = parked_age_s(record)
    if age_s is not None and age_s > PARK_MAX_AGE_S:
        # Bounded retry. A park is a promise that the target will eventually have room; past the
        # bound it is stale information, and an unbounded queue behind a target that never clears
        # is the same silent loss with a file in it. Booked as evidence so the drop-watch can page
        # the disposition (PARK-EXPIRED) instead of it rotting unnoticed.
        attempts = int(record.get("attempts") or 0)
        last = str(record.get("last_error") or "").strip()
        record.update(status="expired", error=(
            f"not handed off within {PARK_MAX_AGE_S / 3600:.1f} h after {attempts} hand-off "
            f"attempt(s)" + (f": {last}" if last else "")
            + "; the target Bot Chat never had room for this alert"))
        return True
    home = Path(record["home"]).resolve()
    for_failure = bool(record.get("for_failure"))
    if not (home / "state.db").is_file():
        record.update(status="ambiguous", error=f"bot-chat delivery target no longer exists: {home}")
    elif for_failure and not warning_notifications_enabled(
            BOT_CHAT_POLICY_PLATFORM, load_user_config_effective(home / "config.yaml")):
        record.update(status="suppressed", error=None)
    else:
        try:
            owner = find_canonical_live_owner(home)
        except ValueError:
            return False  # Owner not ready: discovery uncertainty is not a disposition.
        if owner is None:
            return False
        try:
            if record.get("raw"):
                message = str(record["content"])  # A2A payload: verbatim, no cron header
            else:
                message = bot_chat_message(record.get("job") or {}, record["content"])
            receipt = deliver_to_live_owner(
                home, owner, message,
                delivery_id=record["id"],
                **({"author": record["author"]} if isinstance(record.get("author"), dict) else {}),
                notification_category="diagnostic" if for_failure else "result")
        except Exception as exc:
            # The door is idempotent per id (a replay returns the existing receipt), so the
            # record stays queued for the next tick; log loudly once, quietly after. The count and
            # the last error ride on the record so an aging park is legible without reading logs.
            logger.log(logging.DEBUG if path in _warned else logging.WARNING,
                       "Legacy Bot Chat pending record %s not handed off yet: %s", path, exc, exc_info=True)
            _warned.add(path)
            record["attempts"] = int(record.get("attempts") or 0) + 1
            record["last_error"] = f"{type(exc).__name__}: {exc}"[:300]
            return False
        receipt_status = receipt.get("status") if isinstance(receipt, dict) else None
        record.update(status="transferred", error=None, receipt_status=receipt_status)
    return True


# ---------------------------------------------------------------------------
# The quarantine lane: a payload the authority will not take under this id again.
#
# ``bot_chat_pending`` is a promise that the SAME delivery id admits later — true for the owner-state
# refusals (``queue_full``, a drain, a fenced epoch), false for an admission conflict. A conflict
# (``admission_conflict`` / ``admission_started``, or a delivery id already pinned to a different
# payload) means the id is spent or bound to another payload: re-offering it under the same id can
# never succeed, and booking it as a plain failure is exactly how 39-41 cron alert legs across five
# profiles were silently dropped on 2026-12-14 (llmops ``bd0d8cdc4fc2`` died on "delivery id already
# belongs to a different payload"). The golden rule: uncertainty gets an EXPLICIT durable state,
# never an inferred silent verdict. One payload, one replay attempt, under a fresh id, ever — a
# second attempt would risk the duplicate wake the parking lane is carefully built to avoid.
# ---------------------------------------------------------------------------

#: Conflicts that prove the ORIGINAL id carries no wake, so one fresh-id replay is safe.
QUARANTINE_REPLAY_REFUSALS = frozenset({"admission_conflict", "payload_conflict"})
#: Conflicts recorded as terminal evidence: the id was consumed by a real admission, so a replay
#: would be a second wake for the same alert.
QUARANTINE_TERMINAL_REFUSALS = frozenset({"admission_started"})
QUARANTINE_REFUSALS = QUARANTINE_REPLAY_REFUSALS | QUARANTINE_TERMINAL_REFUSALS


def quarantine_root() -> Path:
    return get_hermes_home().resolve() / "cron" / "bot_chat_quarantine"


def replay_id(key: str) -> str:
    """The single replay identity for a quarantined payload (never the spent id)."""
    import hashlib
    return hashlib.sha256(f"replay-1\0{key}".encode("utf-8")).hexdigest()


def quarantine(key: str, job: dict, content: str, home: Path, *, for_failure: bool,
               reason: str, replay: bool | None = None, raw: bool = False,
               author: dict | None = None) -> bool:
    """Park one payload the authority will not admit under *key* again. True when newly written.

    The record is durable evidence with an explicit ``quarantined`` state, the refusing reason, and
    whether its single replay is still unspent. Never overwrites an existing record. ``replay``
    defaults from *reason*; pass ``False`` when the outcome is unknown (``admitted: false``) — an
    unknown outcome must never be re-offered, because it may already be a wake.

    A2A senders (``bots.dm_delivery``) park non-job payloads: ``raw`` replays the content verbatim
    (no cron header — the text is already shaped for the target's A2A contract) and ``author``
    carries the original sender identity through the single replay.
    """
    root = quarantine_root()
    make_user_dir(root, parents=True, exist_ok=True, mode=0o700)
    path = root / f"{key}.json"
    if path.exists():
        return False
    atomic_json_write(path, dict(
        id=key, status="quarantined",
        job={k: job[k] for k in ("id", "name") if k in job}, content=content,
        home=str(home), for_failure=for_failure, reason=str(reason or "")[:120],
        replay=bool(reason in QUARANTINE_REPLAY_REFUSALS) if replay is None else bool(replay),
        replayed=False, sequence=time.time_ns(), parked_at=time.time_ns(),
        **({"raw": True} if raw else {}), **({"author": author} if author else {})),
        fsync_dir=True, mode=0o600)
    return True


def _quarantined(root: Path) -> list[tuple[Path, dict]]:
    found = []
    for path in root.glob("*.json"):
        try:
            record = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(record, dict):
                raise ValueError(f"expected a JSON object, got {type(record).__name__}")
        except (OSError, ValueError) as exc:
            if path not in _warned:
                _warned.add(path)
                logger.error("Unreadable quarantined Bot Chat record %s kept as evidence: %s",
                             path, exc)
            continue
        if record.get("status") == "quarantined" and record.get("replay") and not record.get("replayed"):
            found.append((path, record))
    return sorted(found, key=lambda item: (item[1].get("sequence", 0), item[0].name))


def _dispose_quarantine(path: Path, record: dict) -> bool:
    """Spend the record's single replay attempt; False leaves it unspent for a later tick.

    Only an actual hand-off call consumes the attempt. Owner-discovery uncertainty (the target's
    gateway is down or still starting) admits nothing, so it is not an attempt.
    """
    from cron.scheduler_delivery import BOT_CHAT_POLICY_PLATFORM, bot_chat_message
    from gateway.warning_notifications import warning_notifications_enabled
    from hermes_cli.config_effective import load_user_config_effective
    from bots.live_delivery import deliver_to_live_owner, find_canonical_live_owner
    from cron.scheduler_delivery import _wire_reason_code

    if reason := _malformed(record):
        record.update(replayed=True, error=reason)
        return True
    home = Path(record["home"]).resolve()
    for_failure = bool(record.get("for_failure"))
    if not (home / "state.db").is_file():
        record.update(replayed=True, error=f"bot-chat delivery target no longer exists: {home}")
    elif for_failure and not warning_notifications_enabled(
            BOT_CHAT_POLICY_PLATFORM, load_user_config_effective(home / "config.yaml")):
        record.update(replayed=True, status="suppressed", error=None)
    else:
        try:
            owner = find_canonical_live_owner(home)
        except ValueError:
            return False  # Discovery uncertainty spends nothing.
        if owner is None:
            return False
        # The attempt is spent BEFORE the call: a hand-off whose outcome is unknown must never be
        # replayed a second time.
        record.update(replayed=True, replayed_at=time.time_ns(), replay_id=replay_id(record["id"]))
        if record.get("raw"):
            # An A2A sender payload: the text is already shaped for the target's A2A contract;
            # the cron wrapper would attribute it to a job that does not exist.
            message = str(record["content"])
        else:
            message = bot_chat_message(record.get("job") or {}, record["content"])
        try:
            receipt = deliver_to_live_owner(
                home, owner, message,
                delivery_id=record["replay_id"],
                **({"author": record["author"]} if isinstance(record.get("author"), dict) else {}),
                notification_category="diagnostic" if for_failure else "result")
        except Exception as exc:
            record["attempts"] = int(record.get("attempts") or 0) + 1
            record["last_error"] = f"{type(exc).__name__}: {exc}"[:300]
            if _wire_reason_code(exc) in _owner_state_refusals_local():
                # The target is merely busy: the parking lane owns the bounded retry from here,
                # under the replay id, and this quarantine record is closed.
                defer(record["replay_id"], record.get("job") or {}, record["content"], home,
                      for_failure=for_failure, raw=bool(record.get("raw")),
                      author=record.get("author") if isinstance(record.get("author"), dict) else None)
                record.update(status="handed_off", error=(
                    f"replay refused for target state ({_wire_reason_code(exc)}); "
                    "parked for a bounded retry"))
            else:
                record["error"] = ("the target refused the single replay too; kept as evidence, "
                                   "never replayed again")
            return True
        record.update(status="transferred", error=None,
                      receipt_status=receipt.get("status") if isinstance(receipt, dict) else None)
    return True


def _owner_state_refusals_local() -> frozenset:
    """The retryable-refusal set, imported lazily to keep this module import-light."""
    try:
        from gateway.session_bot import OWNER_STATE_REFUSALS
        return OWNER_STATE_REFUSALS
    except Exception:  # noqa: BLE001 - a gateway-free harness still has the same fallback
        from cron.scheduler_delivery import _OWNER_STATE_REFUSALS_FALLBACK
        return _OWNER_STATE_REFUSALS_FALLBACK


def drain_quarantined() -> None:
    """Give each quarantined payload its ONE fresh-id replay; never delete evidence."""
    root = quarantine_root()
    if not root.is_dir():
        return
    for path, record in _quarantined(root):
        before = json.dumps(record, sort_keys=True)
        try:
            disposed = _dispose_quarantine(path, record)
            if disposed or json.dumps(record, sort_keys=True) != before:
                atomic_json_write(path, record, fsync_dir=True, mode=0o600)
            if not disposed:
                continue
        except Exception as exc:
            logger.log(logging.DEBUG if path in _warned else logging.WARNING,
                       "Quarantined Bot Chat record %s left quarantined: %s", path, exc, exc_info=True)
            _warned.add(path)
            continue
        logger.info("Quarantined Bot Chat record %s -> %s (replayed=%s)",
                    path.name, record["status"], record.get("replayed"))


def list_quarantined() -> list[dict]:
    """Every quarantine record (the drop-watch's page source); unreadable files are reported too."""
    root = quarantine_root()
    if not root.is_dir():
        return []
    out = []
    for path in sorted(root.glob("*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            record = {"id": path.stem, "status": "unreadable", "error": str(exc)[:200]}
        if isinstance(record, dict):
            record.setdefault("id", path.stem)
            out.append(record)
    return out


def drain_legacy_pending() -> None:
    """Admit queued legacy records to their live owner; an absent owner leaves them for a later tick.

    Each record is isolated: a malformed one is kept as ``ambiguous`` evidence and an
    unexpected failure leaves only that record queued, so one bad file never stops cron.
    """
    root = get_hermes_home().resolve() / "cron" / "bot_chat_pending"
    if not root.is_dir():
        return
    for path, record in _queued(root):
        before = json.dumps(record, sort_keys=True)
        try:
            disposed = _dispose(path, record)
            # Written on a disposition AND on a plain retry that changed the record: attempts and
            # last_error are what make an aging park legible to the next reader (and to the
            # drop-watch). An unchanged record (owner simply not running) is left untouched.
            if disposed or json.dumps(record, sort_keys=True) != before:
                atomic_json_write(path, record, fsync_dir=True, mode=0o600)
            if not disposed:
                continue
        except Exception as exc:
            logger.log(logging.DEBUG if path in _warned else logging.WARNING,
                       "Legacy Bot Chat pending record %s left queued: %s", path, exc, exc_info=True)
            _warned.add(path)
            continue
        logger.info("Legacy Bot Chat pending record %s -> %s", path.name, record["status"])
