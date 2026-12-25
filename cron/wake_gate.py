"""Opt-in wake gate for cron output delivered to a Bot Chat (BC wake-tier card t_7e89faf3).

A ``no_agent`` script delivered to ``deliver: bot-chat:*`` is wrapped by
:func:`cron.scheduler_delivery.bot_chat_message` into a full THINK wake of the receiving
agent for EVERY printed line. An opted-in job may carry a ``wake_gate`` block::

    wake_gate: {"mode": "ledger", "state_key": false}

``mode: ledger`` is exact-repeat dedupe: a normalized line (or, with ``state_key: true``,
the whole normalized output) never seen before wakes; every exact repeat is appended to a
per-job suppressed digest and does NOT wake.

Golden rule (Justin 2026-12-12; card scope update 2026-12-23 18:40): the gate may only
suppress on facts it fully sees. A job without a valid ``wake_gate`` block, an empty
output, any ledger read or write failure, and any evaluation error all return WAKE with a
loud reason. Suppression is returned only after a successful ledger read that proves every
line was already seen, and a suppressed tick still records its lines to the digest, so
nothing is ever lost — only not woken.

The classify (JUDGE) leg is deliberately NOT shipped: per the card scope update it is
optional and a JUDGE gate on a job counts as qualified only after a DECISION_LANE=off
control on that job's real lines; no job has run that control yet, so every classifier
verdict would be an unqualified suppression. The block shape reserves ``mode`` values for
it; an unrecognized mode falls through to WAKE (loud), never to a silent drop.

Ledger state lives under ``<profile home>/cron/wake_gate/<job_id>.ledger`` (digest lines)
with suppressed lines in ``<job_id>.suppressed.log``. A ledger is capped; eviction is
FIFO, which can only re-wake an old repeat (safe direction), never suppress a new line.
"""

from __future__ import annotations

import hashlib
import logging
import time
from pathlib import Path
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

LEDGER_CAP = 5000        # digests kept per job; FIFO eviction wakes, never suppresses
SUPPRESSED_LOG_CAP = 200_000  # bytes; rotation drops the OLDEST suppressed lines only

_VALID_MODES = frozenset({"ledger"})


def gate_dir(home) -> Path:
    return Path(home) / "cron" / "wake_gate"


def parse_gate(job: dict) -> Optional[dict]:
    """The validated wake_gate block, or None when the job has not opted in.

    None is the WAKE path: no block, non-dict, unknown mode, or unusable shape all mean the
    job keeps the pre-gate default behavior (every output wakes)."""
    gate = job.get("wake_gate")
    if not isinstance(gate, dict):
        return None
    if gate.get("mode") not in _VALID_MODES:
        return None
    return gate


def normalize(content: str) -> list[str]:
    """The exact lines the ledger compares: whitespace-stripped, non-empty lines."""
    return [ln.strip() for ln in (content or "").splitlines() if ln.strip()]


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read_ledger(path: Path) -> Optional[list[str]]:
    """The seen-digest list in insertion order; None on ANY read failure (missing file = empty).

    UnicodeDecodeError is a ValueError, not an OSError: a corrupt ledger must land here too,
    because here None means the loud wake, and a silently mis-parsed ledger means silence."""
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8") as fh:
            return [line.strip() for line in fh if line.strip()]
    except (OSError, UnicodeDecodeError):
        return None


def _append(path: Path, text: str) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(text)
        return True
    except OSError:
        logger.warning("wake-gate: ledger write failed for %s (waking loud)", path)
        return False


def _rotate_suppressed(path: Path) -> None:
    try:
        if path.exists() and path.stat().st_size > SUPPRESSED_LOG_CAP:
            data = path.read_bytes()[-SUPPRESSED_LOG_CAP // 2:]
            path.write_bytes(data)
    except OSError:
        pass  # digest bookkeeping can never cost the wake decision


def evaluate(job: dict, content: str, home) -> Tuple[bool, str]:
    """(wake, reason) for one bot-chat delivery of ``content`` under the job's gate.

    Read-only against the ledger; the caller records digests only AFTER the owner
    positively admits the payload, so a parked-and-redriven delivery of a line that was
    never admitted still wakes on replay."""
    gate = parse_gate(job)
    if gate is None:
        return True, "wake_gate not configured"
    lines = normalize(content)
    if not lines:
        return True, "empty output"
    key = str(job.get("id", "?"))
    ledger_path = gate_dir(home) / f"{key}.ledger"
    seen = _read_ledger(ledger_path)
    if seen is None:
        return True, "ledger unreadable (loud wake)"
    digests = [_digest("\n".join(lines))] if gate.get("state_key") else [_digest(ln) for ln in lines]
    seen_set = set(seen)
    new = [d for d in digests if d not in seen_set]
    if new:
        return True, f"{len(new)} new line(s)"
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    if not _append(gate_dir(home) / f"{key}.suppressed.log",
                   f"{stamp} {job.get('name', key)} :: " + "\n".join(lines) + "\n"):
        return True, "suppressed-log write failed (loud wake)"
    _rotate_suppressed(gate_dir(home) / f"{key}.suppressed.log")
    return False, f"exact repeat of {len(digests)} seen line(s)"


def record(job: dict, content: str, home) -> None:
    """Mark this output's lines as seen, after the owner admitted the payload.

    A write failure here is logged and non-fatal: its only effect is that the SAME line may
    wake again next tick (wake, not silence) — the safe direction."""
    gate = parse_gate(job)
    if gate is None:
        return
    lines = normalize(content)
    if not lines:
        return
    key = str(job.get("id", "?"))
    digests = [_digest("\n".join(lines))] if gate.get("state_key") else [_digest(ln) for ln in lines]
    ledger_path = gate_dir(home) / f"{key}.ledger"
    seen = _read_ledger(ledger_path)
    if seen is None:
        seen = []  # unreadable: rebuild by rewrite below
    to_add = [d for d in digests if d not in set(seen)]
    if not to_add:
        return
    try:
        merged = list(dict.fromkeys(seen + to_add))  # insertion order preserved for FIFO eviction
        body = "\n".join(merged[-LEDGER_CAP:]) + "\n"
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = ledger_path.with_suffix(".tmp")
        tmp.write_text(body, encoding="utf-8")
        tmp.replace(ledger_path)
    except OSError:
        logger.warning("wake-gate: ledger update failed for job %s (repeats may re-wake)", key)
