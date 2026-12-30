"""``cron/bot_chat_pending``: Bot Chat outputs whose target owner was not running yet.

``defer`` parks one (a target whose gateway is down or still starting, or that refused the send
for its own state: ``bots.failure_reasons.OWNER_STATE_REFUSALS``), and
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
from time import time as _now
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
          raw: bool = False, author: dict | None = None,
          redrive: dict | None = None, source_root: Path | None = None) -> None:
    """Park one never-admitted output under its delivery id; a later tick hands it to the owner.

    ``redrive`` is the quarantine-chain stamp (``{"key": <quarantine id>, "attempts": <n>}``):
    when a park created from a quarantine replay expires, the expiry re-arms the chain's root
    record on the redrive ladder instead of ending the payload's life at ``expired``.
    """
    import time
    root = source_root if source_root is not None else get_hermes_home().resolve() / "cron" / "bot_chat_pending"
    make_user_dir(root, parents=True, exist_ok=True, mode=0o700)
    path = root / f"{key}.json"
    if not path.exists():  # an existing record (queued or already transferred) keeps its status
        atomic_json_write(path, dict(
            id=key, status="queued", job={k: job[k] for k in ("id", "name", "execution_id", "_scheduled_instant", "_report_ran_at") if k in job}, content=content,
            home=str(home), for_failure=for_failure, sequence=time.time_ns(),
            parked_at=time.time_ns(),
            **({"raw": True} if raw else {}), **({"author": author} if author else {}),
            **({"redrive": redrive} if isinstance(redrive, dict) else {})),
            fsync_dir=True, mode=0o600)



def _records(root: Path, statuses: tuple[str, ...]) -> list[tuple[Path, dict]]:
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
        if record.get("status") in statuses:
            found.append((path, record))
    return sorted(found, key=lambda item: (item[1].get("sequence", 0), item[0].name))


def parked_outcome(execution_id: str) -> tuple[str, str | None] | None:
    """An accepted queue row is not a delivery while parked or after a final refusal."""
    root = get_hermes_home().resolve() / "cron" / "bot_chat_pending"
    failure = None
    for _, record in _records(root, ("queued", "failed", "ambiguous", "claimed")):
        job = record.get("job")
        if isinstance(job, dict) and job.get("execution_id") == execution_id:
            if record["status"] == "queued":
                return "queued", None
            # Like an unknown queue send, an uncertain legacy hand-off is
            # never replayed and cannot inherit the queue's delivery ACK.
            failure = ("failed", str(record.get("error") or "Bot Chat delivery failed"))
    return failure


def _retry(record: dict, exc: Exception) -> None:
    """Only a definite rejection spends budget. Persist backoff separately."""
    from hermes_cli.gateway_client import GatewayRPCError

    if isinstance(exc, GatewayRPCError) and exc.data.get("admitted") is not True:
        reason = str(exc)
        # A suspended route also returns not_found. Only the authority can
        # confirm the target row is gone or the pinned session was reset.
        if reason in ("admission_conflict", "not_found") and exc.data.get("field") == "session_id":
            reason = exc.data.get("detail")
        if reason in ("permission_denied", "invalid_params", "profile_mismatch",
                      "session_missing", "session_reset", "session_ended"):
            record["refusals"] = record.get("refusals", 0) + 1
            if record["refusals"] >= 3:
                record.update(status="failed", error=f"Bot Chat delivery refused: {reason}")
                return
    # Allow one retry on the next tick, then space repeated failures up to 15 minutes.
    record["delay"] = min(900, max(30, record.get("delay", 0) * 2))
    if record["delay"] > 30:
        record["retry_at"] = _now() + record["delay"]


def deferrable_failure(exc: Exception) -> str | None:
    """Why a failed ``bot_relay.deliver`` admitted nothing a same-id resend cannot finish, or None.

    An owner-state refusal (``OWNER_STATE_REFUSALS``: a drain for restart or update, a full FIFO,
    compression busy, a live CLI holding the chat, ...) leaves the id resendable on the authority,
    and a ``PreDialError`` never reached it. The door is idempotent per id, so the defer lane's
    later resend admits at most once (#141890). A failure after the dial and every other refusal
    keep the unverified outcome."""
    from hermes_cli.gateway_client import GatewayRPCError
    from bots.failure_reasons import OWNER_STATE_REFUSALS
    from bots.live_delivery import PreDialError
    if isinstance(exc, PreDialError):
        return "target authority unreachable before the send"
    if isinstance(exc, GatewayRPCError) and str(exc) in OWNER_STATE_REFUSALS:
        return f"target owner busy ({exc})"
    return None


def park(job: dict, key: str, content: str, home: Path, target: str, *, for_failure: bool, why: str) -> str:
    """Park a never-admitted output under its delivery id; a later tick admits it (``drain_legacy_pending``)."""
    defer(key, job, content, home, for_failure=for_failure)
    job.setdefault("_bot_chat_delivery_receipts", {})[target] = {"status": "queued", "delivery_id": key}
    return f"{target} queued (receipt {key}): {why}; admitted once it clears"


def _malformed(record: dict) -> str:
    """Why *record* can never be handed off (empty when its required fields are usable)."""
    missing = [key for key in ("id", "home", "content")
               if not isinstance(record.get(key), str) or not record.get(key)]
    if missing:
        return f"malformed legacy bot-chat record (missing {', '.join(missing)}); not delivered"
    if not isinstance(record.get("job") or {}, dict):
        return "malformed legacy bot-chat record (job is not an object); not delivered"
    return ""


def _sender_fields(record: dict) -> dict:
    """Cron output paints as a background notice. A parked A2A message is its sender's words, and
    the owner refuses a notice that names an author."""
    if isinstance(record.get("author"), dict):
        return {"author": record["author"]}
    return {} if record.get("raw") else {"presentation": "notice"}


def _admitted_message(home: Path, delivery_id: str) -> str | None:
    """The exact bytes the door already pinned under this delivery id, if any.

    The door's per-id idempotency compares message bytes, so replaying an id whose first
    admission went uncertain (transport error after the admit) must present what was ADMITTED —
    park-age note included — or the byte-identity check turns an idempotent replay into an
    ``admission_conflict``. A failed read is not a send failure: it falls back to building a fresh
    envelope and never spends a hand-off attempt.
    """
    from bots.live_delivery import read_delivery_result
    try:
        prior = read_delivery_result(home, delivery_id)
    except Exception:  # noqa: BLE001 - an unreadable receipt is only a missing echo
        return None
    if isinstance(prior, dict) and isinstance(prior.get("message"), str) and prior["message"]:
        return prior["message"]
    return None


def _handoff_message(record: dict, note_age_s: float | None, delivery_id: str) -> str:
    """The envelope to offer for one park/redrive hand-off, age-stamped outside the payload body.

    ``delivery_id`` is the id THIS hand-off offers (the park record's own id; a quarantine rung's
    fresh replay id). Fresh admissions under a never-seen id carry the park-age note in the header
    (card t_0a2a9f05: stale one-shot announces must not arrive wearing fresh-receipt freshness). A
    raw A2A payload stays verbatim — it has no cron envelope and its text is already shaped for the
    target's A2A contract. A prior receipt under this id wins over both: its bytes are the answer
    the idempotent door will match.
    """
    from cron.scheduler_delivery import bot_chat_message, park_age_note
    prior = _admitted_message(Path(record["home"]).resolve(), str(delivery_id))
    if prior is not None:
        return prior
    if record.get("raw"):
        return str(record["content"])  # A2A payload: verbatim, no cron header
    return bot_chat_message(record.get("job") or {}, record["content"],
                            park_note=park_age_note(note_age_s))


def _dispose(path: Path, record: dict) -> bool:
    """Decide one queued record in place; False leaves it queued for a later tick."""
    from cron.scheduler_delivery import BOT_CHAT_POLICY_PLATFORM
    from gateway.warning_notifications import warning_notifications_enabled
    from hermes_cli.config_effective import load_user_config_effective
    from bots.live_delivery import deliver_to_live_owner, find_canonical_live_owner

    if reason := _malformed(record):
        job = record.get("job")
        tracked = isinstance(job, dict) and job.get("execution_id")
        record.update(status="failed" if tracked else "ambiguous", error=reason)
        return True
    _stamp_parked_at(record, path)
    age_s = parked_age_s(record)
    if age_s is not None and age_s > PARK_MAX_AGE_S:
        # Bounded retry. A park is a promise that the target will eventually have room; past the
        # bound it is stale information, and an unbounded queue behind a target that never clears
        # is the same silent loss with a file in it. Booked as evidence so the drop-watch can page
        # the disposition (PARK-EXPIRED) instead of it rotting unnoticed. Expiry is NOT the end of
        # the payload's life: a park that never got admitted provably woke nobody, so it re-enters
        # the quarantine lane under a FRESH id (the redrive ladder). Never the same id again, and
        # never a silent drop (card t_ca7eba4f: no waiting for the schedule's next occurrence).
        attempts = int(record.get("attempts") or 0)
        last = str(record.get("last_error") or "").strip()
        # A transport error may have followed admission. Never turn expiry
        # into permission for a fresh wake, including pre-upgrade records.
        last_code = last.split(": ", 1)[-1]
        uncertain = record.get("outcome_unconfirmed") or (
            attempts and last and last_code not in _owner_state_refusals_local())
        if not uncertain:
            # Persist continuation first; a failed write leaves this park queued.
            _redrive_expired_park(path, record)
        record.update(status="expired", error=(
            f"not handed off within {PARK_MAX_AGE_S / 3600:.1f} h after {attempts} hand-off "
            f"attempt(s)" + (f": {last}" if last else "")
            + ("; admission outcome unconfirmed; held without a fresh wake" if uncertain else
               "; the target Bot Chat never had room for this alert")))
        return True
    home = Path(record["home"]).resolve()
    for_failure = bool(record.get("for_failure"))
    if not (home / "state.db").is_file():
        # No send attempted: an inaccessible store is not evidence of a
        # missing session. Retry discovery next tick without spending budget.
        return False
    if for_failure and not warning_notifications_enabled(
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
            message = _handoff_message(record, age_s, record["id"])
            receipt = deliver_to_live_owner(
                home, owner, message,
                delivery_id=record["id"],
                **_sender_fields(record),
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
            from cron.scheduler_delivery import _wire_reason_code
            if not _wire_reason_code(exc) or getattr(exc, "admitted", True) is False:
                record["outcome_unconfirmed"] = True
            _retry(record, exc)
            return True
        receipt_status = receipt.get("status") if isinstance(receipt, dict) else None
        record["receipt_status"] = receipt_status
        legacy_ack = not (record.get("job") or {}).get("execution_id") and receipt_status == "queued"
        if receipt.get("admission_id") or legacy_ack:
            record.update(status="transferred", error=None, admission_id=receipt.get("admission_id"))
        else:
            reason = receipt.get("reason") or receipt.get("error") or "no admission"
            record.update(status="failed", error=f"Bot Chat delivery refused: {reason}")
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
# never an inferred silent verdict.
#
# Recovery is a BOUNDED REDRIVE LADDER (card t_ca7eba4f, 2026-12-15), not the old single replay:
# one payload gets at most ``MAX_REDRIVE_ATTEMPTS`` fresh-id hand-offs — the first replay now,
# then rungs spaced 5/15/30 min (the same Cowork pacing as ``cron.unreachable_retry``, applied to
# delivering a persisted payload rather than re-running a job). A new rung is taken ONLY when the
# previous attempt provably woke nobody (a replay-eligible conflict, or the parking lane's
# bounded wait expiring without admission). A discarded reply is not proof that
# its admitted turn had no side effects. An unconfirmed
# outcome is NEVER re-offered — it may already be a wake. When the ladder is exhausted the record
# is marked terminal with its evidence, and the payload stops: explicit evidence, never silence,
# and never a silently widened cutoff.
# ---------------------------------------------------------------------------

#: Only a definite no-admission refusal can use a fresh identity. An unbound
#: response is not such proof: its turn may already have acted.
QUARANTINE_REPLAY_REFUSALS = frozenset({"admission_conflict", "payload_conflict"})
#: Conflicts recorded as terminal evidence: the id was consumed by a real admission, so a replay
#: would be a second wake for the same alert.
QUARANTINE_TERMINAL_REFUSALS = frozenset({"admission_started"})
QUARANTINE_REFUSALS = QUARANTINE_REPLAY_REFUSALS | QUARANTINE_TERMINAL_REFUSALS

#: Redrive pacing after the first replay is spent without landing: 5, 15, 30 minutes (Cowork's
#: ladder lineage — cron.unreachable_retry.RETRY_DELAYS_SECONDS — reused for payload redelivery).
REDRIVE_LADDER_SECONDS: tuple[int, ...] = (300, 900, 1800)
#: Total hand-off attempts per payload: the first replay plus one redrive per ladder rung.
MAX_REDRIVE_ATTEMPTS = 1 + len(REDRIVE_LADDER_SECONDS)
#: How long a settled-chain record keeps watching its superseded originals for closure.
TWIN_CLOSE_MAX_AGE_S = 7 * 24 * 3600


def _attempt_limit(record: dict) -> int:
    # The sibling A2A contract promises exactly one replay. This card expands
    # cron report recovery only, never the number of bot-to-bot wake attempts.
    return 1 if record.get("raw") else MAX_REDRIVE_ATTEMPTS


def quarantine_root() -> Path:
    return get_hermes_home().resolve() / "cron" / "bot_chat_quarantine"


def quarantine_roots() -> list[Path]:
    """Every cron home that can hold a quarantine record.

    A job's delivery leg runs with ``HERMES_HOME`` set to the OWNING profile's home (the
    per-fire scope), so a refused payload lands in that profile's quarantine dir — while
    the drain ticks in the root gateway. Draining only the root home would leave every
    profile-held payload stuck exactly where it fell, which is the same silent loss this
    lane exists to remove. Records stay where they were written; the drain visits each
    home, and the idempotent door absorbs any cross-home double claim.
    """
    root = get_hermes_home().resolve()
    dirs = [root / "cron" / "bot_chat_quarantine"]
    profiles = root / "profiles"
    if profiles.is_dir():
        dirs.extend(path for path in sorted(
            profile_home / "cron" / "bot_chat_quarantine"
            for profile_home in profiles.iterdir()) if path.is_dir())
    return dirs


def replay_id(key: str, rung: int = 1) -> str:
    """The fresh-id redrive identity for attempt *rung* of a quarantined payload.

    Rung 1 is byte-identical to the pre-ladder single-replay identity, so an in-flight payload
    from before this version keeps its promise (and its idempotency) across the upgrade.
    """
    import hashlib
    return hashlib.sha256(f"replay-{int(rung)}\0{key}".encode("utf-8")).hexdigest()


def quarantine(key: str, job: dict, content: str, home: Path, *, for_failure: bool,
               reason: str, replay: bool | None = None, raw: bool = False,
               author: dict | None = None, supersedes: list[str] | None = None,
               attempts: int = 0, source_root: Path | None = None) -> bool:
    """Park one payload the authority will not admit under *key* again. True when newly written.

    The record is durable evidence with an explicit ``quarantined`` state, the refusing reason, and
    whether its redrive attempt is still unspent. Never overwrites an existing record. ``replay``
    defaults from *reason*; pass ``False`` when the outcome is unknown (``admitted: false``) — an
    unknown outcome must never be re-offered, because it may already be a wake.

    ``attempts`` counts hand-offs already spent on this payload's chain.
    ``supersedes`` lists the chain's earlier ids
    whose receipts a settled redelivery should close (identity-bound; only ids whose receipt is
    PROVABLY this payload's may be listed, so ``payload_conflict`` passes none — the pinned
    receipt belongs to another payload).

    A2A senders (``bots.dm_delivery``) park non-job payloads: ``raw`` replays the content verbatim
    (no cron header — the text is already shaped for the target's A2A contract) and ``author``
    carries the original sender identity through the redrive attempts.
    """
    root = source_root if source_root is not None else quarantine_root()
    make_user_dir(root, parents=True, exist_ok=True, mode=0o700)
    path = root / f"{key}.json"
    if path.exists():
        return False
    atomic_json_write(path, dict(
        id=key, status="quarantined",
        job={k: job[k] for k in ("id", "name", "execution_id", "_scheduled_instant", "_report_ran_at") if k in job}, content=content,
        home=str(home), for_failure=for_failure, reason=str(reason or "")[:120],
        replay=bool(reason in QUARANTINE_REPLAY_REFUSALS) if replay is None else bool(replay),
        replayed=False, sequence=time.time_ns(), parked_at=time.time_ns(),
        attempts=int(attempts or 0), supersedes=[str(s) for s in (supersedes or [])],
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


def _arm_next_attempt(record: dict, delay_s: int, outcome: str) -> None:
    """Put a spent attempt to rest and arm the next redrive rung *delay_s* from now.

    History is appended, never overwritten: the disposition trail (which ids were spent, with
    what outcome) is the record's evidence and stays legible across the whole ladder.
    """
    hist = record.setdefault("history", [])
    hist.append({"at": time.time_ns(), "spent": record.get("replay_id"),
                 "outcome": str(outcome or "")[:300]})
    del hist[:-8]  # bounded trail; the full text of the last refusal also rides in last_error
    record.update(status="quarantined", replayed=False, error=None,
                  redrive_not_before=time.time_ns() + int(delay_s) * 10 ** 9)


def _spent_ids(record: dict) -> list[str]:
    spent = [str(s) for s in (record.get("supersedes") or [])]
    rid = record.get("replay_id")
    if isinstance(rid, str) and rid and rid not in spent:
        spent.append(rid)
    return spent


def _rearm_parent_quarantine(key: str, attempts: int, park_id: str, root: Path) -> bool:
    """Re-arm a chain's root record after its parking-lane attempt expired unadmitted.

    The park never got admission, so it provably woke nobody: the payload's life continues on
    the redrive ladder under a FRESH id (never the parked one). False when the root record is
    gone or no longer a replay-eligible quarantine (it was manually dispositioned).
    """
    path = root / f"{key}.json"
    try:
        record = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return False
    # Idempotent completion of the two-file transition: a crash may leave
    # the parent advanced while the park still says queued. This exact park
    # identity in the parent's committed predecessor set proves that advance.
    if (isinstance(record, dict) and park_id in (record.get("supersedes") or [])
            and int(record.get("attempts") or 0) >= attempts):
        return True
    if (not isinstance(record, dict) or record.get("status") != "handed_off"
            or not record.get("replay") or record.get("replay_id") != park_id):
        raise ValueError("expired park no longer matches its quarantine chain")
    if park_id and park_id not in (record.get("supersedes") or []):
        record["supersedes"] = [*(record.get("supersedes") or []), park_id]
    record["attempts"] = max(int(record.get("attempts") or 0), int(attempts or 0))
    if int(record["attempts"]) >= _attempt_limit(record):
        record.update(status="quarantined", replayed=True, replay_exhausted=True, error=(
            f"the redrive ladder was spent ({record['attempts']} attempt(s)); kept as evidence"))
        # Loud, not silent: this is the moment the payload's life ends, so its owner hears it now
        # rather than at the 72 h retirement pass (Justin 2026-12-29, expiry must be loud).
        if not record.get("lost_announced"):
            record["lost_announced"] = _announce_lost(record, str(record["error"]))
    else:
        _arm_next_attempt(record, 0, f"parked hand-off {park_id[:12]} expired unadmitted")
    atomic_json_write(path, record, fsync_dir=True, mode=0o600)
    return True


def _redrive_expired_park(path: Path, record: dict) -> None:
    """Persist one continuation before expiring a never-admitted park."""
    redrive = record.get("redrive") if isinstance(record.get("redrive"), dict) else None
    root = path.parent.parent / "bot_chat_quarantine"
    if redrive and redrive.get("key"):
        if _rearm_parent_quarantine(str(redrive["key"]), int(redrive.get("attempts") or 0),
                                    str(record.get("id") or ""), root):
            return
        # A missing root must not reset the lifetime attempt budget.
        raise ValueError("expired park quarantine chain is missing")
    quarantine(str(record.get("id") or ""), record.get("job") or {}, record["content"],
               Path(record["home"]), for_failure=bool(record.get("for_failure")),
               reason="park_expired", replay=True, supersedes=[str(record.get("id") or "")],
               raw=bool(record.get("raw")), source_root=root,
               author=record.get("author") if isinstance(record.get("author"), dict) else None)


def _dispose_quarantine(path: Path, record: dict) -> bool:
    """Spend one redrive attempt on the record; False leaves it for a later tick.

    Only an actual hand-off call consumes an attempt. Owner-discovery uncertainty (the target's
    gateway is down or still starting) admits nothing, so it is not an attempt, and a re-armed
    record still inside its ladder delay is not due yet.
    """
    from cron.scheduler_delivery import BOT_CHAT_POLICY_PLATFORM
    from gateway.warning_notifications import warning_notifications_enabled
    from hermes_cli.config_effective import load_user_config_effective
    from bots.live_delivery import deliver_to_live_owner, find_canonical_live_owner
    from cron.scheduler_delivery import _wire_reason_code

    try:
        due = int(record.get("redrive_not_before") or 0)
    except (TypeError, ValueError):
        due = 0
    if due and time.time_ns() < due:
        return False  # Ladder pacing: this rung is not due yet.
    if int(record.get("attempts") or 0) >= _attempt_limit(record):
        record.update(replayed=True, replay_exhausted=True,
                      error="redrive lifetime attempt budget already spent; held as evidence")
        return True
    if reason := _malformed(record):
        record.update(replayed=True, replay_exhausted=True, error=reason)
        return True
    home = Path(record["home"]).resolve()
    for_failure = bool(record.get("for_failure"))
    if not (home / "state.db").is_file():
        record.update(replayed=True, replay_exhausted=True,
                      error=f"bot-chat delivery target no longer exists: {home}")
    elif for_failure and not warning_notifications_enabled(
            BOT_CHAT_POLICY_PLATFORM, load_user_config_effective(home / "config.yaml")):
        record.update(replayed=True, replay_exhausted=True, status="suppressed", error=None)
    else:
        try:
            owner = find_canonical_live_owner(home)
        except ValueError:
            return False  # Discovery uncertainty spends nothing.
        if owner is None:
            return False
        attempts = int(record.get("attempts") or 0)
        rung = attempts + 1
        rid = replay_id(record["id"], rung)
        # The attempt is spent BEFORE the call: a hand-off whose outcome is unknown must never be
        # replayed a second time.
        record.update(replayed=True, replayed_at=time.time_ns(), replay_id=rid, attempts=rung)
        if not record.get("raw"):
            from cron.bot_chat_occurrences import note_redrive_claim
            note_redrive_claim(path.parent.parent.parent, record["id"], rung, rid)
        atomic_json_write(path, record, fsync_dir=True, mode=0o600)
        message = _handoff_message(record, parked_age_s(record), rid)
        try:
            receipt = deliver_to_live_owner(
                home, owner, message,
                delivery_id=rid,
                **_sender_fields(record),
                notification_category="diagnostic" if for_failure else "result")
        except Exception as exc:
            record["last_error"] = f"{type(exc).__name__}: {exc}"[:300]
            # The quarantine lane classifies codes the parking set deliberately omits, so the
            # replay stage must resolve refusals against the widened vocabulary. With the
            # default set an ``admission_conflict`` at replay time collapsed to an unclassified
            # dead end — the lane meant to recover busy-target losses became a slower silent
            # drop (card t_ca7eba4f; found by the ladder test, not by production).
            code = _wire_reason_code(
                exc, _owner_state_refusals_local() | QUARANTINE_REFUSALS)
            if getattr(exc, "admitted", True) is False:
                record.update(replay_exhausted=True,
                              error="outcome unconfirmed; held as evidence without another wake")
            elif code in _owner_state_refusals_local():
                # The target is merely busy: the parking lane owns the bounded retry from here,
                # under the replay id, carrying the chain stamp so an expiry re-arms the ladder
                # instead of ending the payload. This quarantine record is closed meanwhile.
                defer(rid, record.get("job") or {}, record["content"], home,
                      for_failure=for_failure, raw=bool(record.get("raw")),
                      author=record.get("author") if isinstance(record.get("author"), dict) else None,
                      redrive={"key": record["id"], "attempts": rung},
                      source_root=path.parent.parent / "bot_chat_pending")
                record.update(status="handed_off", error=(
                    f"redrive attempt {rung} refused for target state ({code}); "
                    "parked for a bounded retry"))
            elif code in QUARANTINE_REPLAY_REFUSALS and rung < _attempt_limit(record):
                # A payload conflict may pin another payload: never close its receipt.
                if code != "payload_conflict":
                    record["supersedes"] = _spent_ids(record)
                _arm_next_attempt(record, REDRIVE_LADDER_SECONDS[rung - 1],
                                  f"attempt {rung} refused ({code}); redrive scheduled")
            elif (code in QUARANTINE_TERMINAL_REFUSALS
                  or getattr(exc, "admitted", True) is False
                  or code in QUARANTINE_REPLAY_REFUSALS):
                record["replay_exhausted"] = True
                record["error"] = (
                    f"the redrive ladder ended at attempt {rung} "
                    f"({'the id was consumed by a real admission' if code in QUARANTINE_TERMINAL_REFUSALS else 'the ladder budget is spent'}); "
                    "kept as evidence, never replayed again")
            else:
                record["replay_exhausted"] = True
                record["error"] = (f"redrive attempt {rung} refused ({code or type(exc).__name__}); "
                                   "outcome unconfirmed — held as evidence, never replayed again")
            return True
        if not isinstance(receipt, dict) or receipt.get("status") not in {"queued", "claimed", "settled"}:
            # A failed reply (including output-binding quarantine) does not prove
            # the admitted turn never acted. Never re-execute it automatically.
            record.update(replay_exhausted=True, receipt_status=(
                receipt.get("status") if isinstance(receipt, dict) else None),
                error="redrive outcome failed or unconfirmed; held without another wake")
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


def reconcile_superseded() -> None:
    """Close superseded original receipts once a chain's redelivery has SETTLED.

    Identity only: the chain ids recorded at quarantine/park time — never content matching,
    never timing. A predecessor is closed exclusively through ``cancel_queued_delivery``, which
    touches a receipt only while it is ``queued`` AND was never admitted, so a claimed or
    admitted turn is left alone (the golden rule: never infer away uncertainty). Failed
    predecessors (class C's discarded originals) are terminal evidence and stay as they are.
    """
    from bots.live_delivery import read_delivery_result, cancel_queued_delivery
    now = time.time_ns()
    for record in list_quarantined():
        preds = [str(s) for s in (record.get("supersedes") or [])]
        if (not preds or record.get("superseded_closed") is not None
                or record.get("status") not in ("transferred", "handed_off")):
            continue
        try:
            home = Path(str(record.get("home") or "")).resolve()
        except (OSError, ValueError):
            continue
        if not str(record.get("home") or "") or not home.is_dir():
            continue
        winner = str(record.get("replay_id") or record.get("id") or "")
        try:
            aged = record.get("replayed_at") and (now - int(record["replayed_at"])) > TWIN_CLOSE_MAX_AGE_S * 10 ** 9
        except (TypeError, ValueError):
            aged = False
        if aged:
            record["superseded_closed"] = []
            record["superseded_check"] = "aged-out"
        else:
            try:
                result = read_delivery_result(home, winner)
            except Exception:  # noqa: BLE001 - next tick retries; never break the drain
                continue
            if not result or result.get("status") != "settled":
                continue
            closed, retry = [], False
            for pred in preds:
                try:
                    r = cancel_queued_delivery(home, pred,
                                               error=f"superseded by redelivery {winner}",
                                               reason="superseded")
                except Exception:  # noqa: BLE001 - a target-side lockout is retried next tick
                    retry = True
                    continue
                if isinstance(r, dict) and r.get("status") == "cancelled":
                    closed.append(pred)
            if not retry:
                record["superseded_closed"] = closed
        try:
            where = record.pop("path", None)
            atomic_json_write(Path(where) if where else quarantine_root() / f"{record['id']}.json",
                              record, fsync_dir=True, mode=0o600)
        except OSError as exc:
            logger.warning("Bot Chat chain %s twin-close state not written: %s", record.get("id"), exc)


def drain_quarantined() -> None:
    """Advance every quarantined payload on its bounded redrive ladder; never delete evidence.

    Visits every cron home (root + profiles): a job's delivery leg runs with HERMES_HOME
    set to the owning profile, so a refused payload waits in that profile's dir; draining
    only the root home would leave exactly the lost-week payload where it fell.
    """
    for root in quarantine_roots():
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
            logger.info("Quarantined Bot Chat record %s -> %s (replayed=%s, attempts=%s)",
                        path.name, record["status"], record.get("replayed"), record.get("attempts"))
    try:
        reconcile_superseded()
    except Exception as exc:  # noqa: BLE001 - twin closure never breaks the delivery drain
        logger.warning("Bot Chat superseded-receipt reconciliation failed this tick: %s", exc)


def list_quarantined() -> list[dict]:
    """Metadata census API for quarantine records in every cron home.

    Each row carries its ``path`` so callers (and twin closure) write back to the home
    that holds the record, not to wherever the listing process happens to run.
    """
    out = []
    for root in quarantine_roots():
        for path in sorted(root.glob("*.json")):
            try:
                record = json.loads(path.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError) as exc:
                record = {"id": path.stem, "status": "unreadable", "error": str(exc)[:200]}
            if isinstance(record, dict):
                record.setdefault("id", path.stem)
                record["path"] = str(path)
                out.append(record)
    return out


def legacy_pending_roots() -> list[Path]:
    """Root + every profile cron home holding the legacy pending dir (same reasoning as
    :func:`quarantine_roots`: the delivery leg runs in the owning profile's home)."""
    root = get_hermes_home().resolve()
    dirs = [root / "cron" / "bot_chat_pending"]
    profiles = root / "profiles"
    if profiles.is_dir():
        dirs.extend(path for path in sorted(
            profile_home / "cron" / "bot_chat_pending"
            for profile_home in profiles.iterdir()) if path.is_dir())
    return dirs
def _settle_parked(record: dict, job: dict) -> None:
    from cron.delivery_outcome import record_delivery_result, settle_quietly
    from cron.jobs import get_job

    execution_id = job["execution_id"]
    settle_quietly(job.get("id"), execution_id)
    if record.get("for_failure") or record["status"] == "suppressed" or not job.get("id"):
        return
    # The parked record only keeps identity, not notification routing.
    try:
        full_job = get_job(job["id"])
        if full_job is not None:
            record_delivery_result(full_job, execution_id, record.get("error"))
    except Exception:
        logger.warning("Cron delivery %s: incident update failed", execution_id, exc_info=True)


def drain_legacy_pending() -> None:
    """Admit queued legacy records to their live owner; an absent owner leaves them for a later tick.

    Each record is isolated: a malformed one is kept as ``ambiguous`` evidence and an
    unexpected failure leaves only that record queued, so one bad file never stops cron.
    Every cron home is visited (root + profiles) for the same reason as the quarantine
    drain: the producing leg runs in the owning profile's home.
    """
    for root in legacy_pending_roots():
        for path, record in _records(root, ("queued",)):
            if record.get("retry_at", 0) > _now():
                continue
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
            job = record.get("job") or {}
            if record["status"] in ("transferred", "suppressed", "failed") and job.get("execution_id"):
                _settle_parked(record, job)
    # Housekeeping leg of the same tick: yesterday's evidence must not be retried forever, and a
    # payload that is ending its life has to say so before it stops existing in the live store.
    try:
        retired = retire_stale()
    except Exception:  # noqa: BLE001 - retirement never blocks a delivery
        logger.warning("Bot Chat retirement pass failed", exc_info=True)
        retired = []
    for line in retired:
        logger.info("Bot Chat retirement: %s", line)


# ---------------------------------------------------------------------------
# Retirement: a store that only ever grows is where a dead alert hides.
#
# Justin's ruling 2026-12-29 (permission-audit round 2, canonical 23a29d29): a park older than
# 72 h whose state is superseded retires with a receipt line instead of being retried hundreds of
# times, and an alert that is about to vanish escalates to its owner chat as LOST instead of
# disappearing. Records are still never deleted -- they move to ``cron/bot_chat_archive`` carrying
# a receipt, so the drain leaves the audit trail intact (measured the same day: 479 pending + 40
# quarantined records across profile stores, 111 of them ``expired``, owner alerts no human saw).
# ---------------------------------------------------------------------------
PARK_ARCHIVE_AFTER_S = float(os.environ.get("BOT_CHAT_PARK_ARCHIVE_AFTER_S", 72 * 3600))
_ANY_STATUS = ("queued", "transferred", "handed_off", "settled", "suppressed", "expired",
               "failed", "ambiguous", "claimed", "quarantined", "closed", "delivered")
# Terminal dispositions that provably never reached an admission: the payload was lost.
_LOST_STATUSES = ("expired", "failed", "ambiguous", "claimed")


def _age_of(record: dict, path: Path) -> float | None:
    """Age in seconds, from the record's own stamp and falling back to the file's mtime.

    Terminal records written before ``parked_at`` existed carry no stamp, and the retirement pass
    has to date them; their file mtime has not been rewritten, because nothing retries a record
    that is no longer ``queued``.
    """
    age_s = parked_age_s(record)
    if age_s is not None:
        return age_s
    try:
        return max(0.0, time.time() - path.stat().st_mtime)
    except OSError:
        return None


def _lost_reason(record: dict) -> str:
    """Why this record counts as a lost alert, or '' when it was delivered or is still owed."""
    status = str(record.get("status") or "")
    if status in _LOST_STATUSES:
        return f"booked {status!r} without admission: {str(record.get('error') or '')[:160]}"
    if status == "quarantined" and record.get("replay_exhausted"):
        return "the redrive ladder was spent without an admission"
    return ""


def _announce_lost(record: dict, reason: str) -> str:
    """Page the owner chat that a payload is being lost, so expiry is loud instead of silent.

    Sent under a fresh id: the payload's own id may already be burned on the authority, and a
    replay of a terminal id returns the old receipt instead of waking anyone. The outcome is
    written back onto the record, so a notice that could not be delivered is evidence rather than
    a second silent loss.
    """
    from bots.live_delivery import deliver_to_live_owner, find_canonical_live_owner

    try:
        home = Path(str(record.get("home"))).resolve()
    except (OSError, TypeError, ValueError):
        return "no usable home"
    if not (home / "state.db").is_file():
        return "owner store unreadable"
    job = record.get("job") or {}
    age_s = _age_of(record, Path(str(record.get("id") or "")))
    text = ("ALERT LOST — a Bot Chat alert was never delivered and is being retired; no human or "
            f"owner bot ever saw it.\nreason: {reason}\nage: "
            f"{f'{age_s / 3600:.1f} h' if age_s is not None else 'undated'}\n"
            f"job: {job.get('name') or job.get('id') or '-'}\n"
            f"attempts: {record.get('attempts') or record.get('refusals') or 0}\n"
            f"original follows:\n{str(record.get('content') or '')[:1500]}")
    try:
        owner = find_canonical_live_owner(home)
        if owner is None:
            return "no live owner"
        receipt = deliver_to_live_owner(
            home, owner, text, delivery_id=f"{record.get('id')}:lost",
            notification_category="diagnostic", presentation="notice")
    except Exception as exc:  # noqa: BLE001 - a loud notice must never break the drain
        return f"failed: {type(exc).__name__}: {exc}"
    if receipt.get("admission_id") or receipt.get("status") == "queued":
        return "announced"
    return f"refused: {receipt.get('reason') or receipt.get('error') or 'no admission'}"


def _superseded_reason(root: Path, record: dict, delivered: list[dict]) -> str:
    """Why a still-``queued`` park can never be news again, or '' while it is still owed."""
    job = record.get("job") or {}
    job_id = job.get("id")
    if job_id:
        from cron.jobs import get_job

        try:
            if get_job(job_id) is None:
                return f"the job {job_id} it came from no longer exists"
        except Exception:  # noqa: BLE001 - unknown job state is not proof of supersession
            pass
    content = str(record.get("content") or "")
    stamp = int(record.get("parked_at") or record.get("sequence") or 0)
    for other in delivered:
        other_job = other.get("job") or {}
        if (other_job.get("id") == job_id and str(other.get("content") or "") == content
                and int(other.get("parked_at") or other.get("sequence") or 0) > stamp):
            return "the same alert was delivered later"
    return ""


def _archive(path: Path, record: dict, reason: str, receipt: str, notice: str = "") -> None:
    dest_root = path.parent.parent / "bot_chat_archive"
    make_user_dir(dest_root, parents=True, exist_ok=True, mode=0o700)
    record["retirement"] = {"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "reason": reason,
                            "receipt": receipt, "lost_notice": notice}
    atomic_json_write(dest_root / path.name, record, fsync_dir=True, mode=0o600)
    path.unlink(missing_ok=True)
    with (dest_root / "retirements.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(receipt + "\n")


def retire_stale(roots: list[Path] | None = None, *, announce: bool = True) -> list[str]:
    """Move superseded and terminal parks past 72 h into the archive; announce real losses.

    Returns the receipt lines. Never raises for one bad record: the caller runs on the cron tick,
    and a retirement failure must leave the record where it is, not stop deliveries.
    """
    receipts: list[str] = []
    for root in (roots if roots is not None else
                 [*quarantine_roots(), get_hermes_home().resolve() / "cron" / "bot_chat_pending"]):
        if not root.is_dir():
            continue
        try:
            records = _records(root, _ANY_STATUS)
        except Exception:  # noqa: BLE001
            logger.warning("Bot Chat retirement could not read %s", root, exc_info=True)
            continue
        delivered = [record for _p, record in records
                     if record.get("status") in ("transferred", "handed_off", "settled", "delivered")]
        for path, record in records:
            try:
                age_s = _age_of(record, path)
                if age_s is None or age_s < PARK_ARCHIVE_AFTER_S:
                    continue
                reason = _lost_reason(record)
                if not reason and record.get("status") == "queued":
                    reason = _superseded_reason(root, record, delivered)
                    if not reason:
                        continue  # still owed: the retry ladder, not the archive, owns it
                    receipt_kind = "superseded"
                elif reason:
                    receipt_kind = "lost"
                else:
                    receipt_kind = "terminal"
                lost = announce and receipt_kind != "terminal" and not record.get("lost_announced")
                notice = _announce_lost(record, reason or f"retired at {age_s / 3600:.0f} h") if lost else "skipped"
                if lost:
                    record["lost_announced"] = notice
                job = record.get("job") or {}
                line = (f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} archived {path.name} "
                        f"kind={receipt_kind} status={record.get('status')} "
                        f"job={job.get('id') or '-'} age={age_s / 3600:.1f}h "
                        f"reason={reason or 'terminal evidence'} lost_notice={notice}")
                _archive(path, record, reason or f"terminal evidence past {PARK_ARCHIVE_AFTER_S / 3600:.0f} h", line, notice)
                receipts.append(line)
            except Exception as exc:  # noqa: BLE001 - one bad record never stops the pass
                logger.log(logging.DEBUG if path in _warned else logging.WARNING,
                           "Bot Chat retirement left %s in place: %s", path, exc, exc_info=True)
                _warned.add(path)
    return receipts
