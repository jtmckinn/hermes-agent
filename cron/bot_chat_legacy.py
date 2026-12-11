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


def defer(key: str, job: dict, content: str, home: Path, *, for_failure: bool) -> None:
    """Park one never-admitted output under its delivery id; a later tick hands it to the owner."""
    import time
    root = get_hermes_home().resolve() / "cron" / "bot_chat_pending"
    make_user_dir(root, parents=True, exist_ok=True, mode=0o700)
    path = root / f"{key}.json"
    if not path.exists():  # an existing record (queued or already transferred) keeps its status
        atomic_json_write(path, dict(
            id=key, status="queued", job={k: job[k] for k in ("id", "name") if k in job}, content=content,
            home=str(home), for_failure=for_failure, sequence=time.time_ns(),
            parked_at=time.time_ns()), fsync_dir=True, mode=0o600)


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
            receipt = deliver_to_live_owner(
                home, owner, bot_chat_message(record.get("job") or {}, record["content"]),
                delivery_id=record["id"], notification_category="diagnostic" if for_failure else "result")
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
