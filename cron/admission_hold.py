"""Agent fires the gateway cannot admit are held, never booked as failed runs.

While ``hermes update`` owns the install, ``ensure_gateway_runtime`` answers every client
``draining/update_paused``, although the gateway may serve its live chats for hours before it
restarts. The gateway's own ticker does not see that fence (``can_dispatch`` covers only its own
drain), so it kept handing agent jobs to restart-safe workers that could not reach the owner: each
one was recorded as a failed run with a failure notice, and a ``monitor_script`` job never looked at
its source (t_8b6bccb2).

Two seams:

* :func:`tick_hold`: the tick leaves due agent jobs alone while the fence stands. Their due instant
  does not move, so the first tick after release runs each once under the ordinary late/catch-up
  policy (``cron/missed_runs.py``). Script-only jobs never need the owner and keep firing.
* :func:`park_held_fire`: a fire refused after it left the tick (the fence rose in between, or the
  owner began draining) gives its occurrence back and closes its row as ``missed``, which is what it
  is: nothing ran. Bounded by ``MAX_HELD_FIRES`` refusals in a row; past that it is an ordinary
  failed run with a notice, so an owner stuck in ``draining`` cannot silence a job for good.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Optional

logger = logging.getLogger("cron.scheduler")

FLAG = "_admission_held"  # on the in-memory fire: why the owner refused it (nothing was admitted)
STATE_KEY = "admission_hold"  # persisted: {"since", "count", "reason"}; any completed run clears it
MAX_HELD_FIRES = 10
_REMIND_SECONDS = 3600.0

# This process's ongoing tick holds: cron dir -> {"since", "logged", "ids"}.
_holds: dict[str, dict] = {}


def _fires_reach_owner_directly(home) -> bool:
    """True when a tick here submits to the owner in this very process, which no fence refuses."""
    from gateway import systemd_scope
    from gateway.session_cron import owner_for_home

    if owner_for_home(home) is None:
        return False
    # A managed systemd gateway owns the profile but fires through external workers.
    return not (systemd_scope._IS_LINUX and os.environ.get("INVOCATION_ID")
                and systemd_scope._is_supervised_gateway_process())


def tick_hold() -> Optional[str]:
    """Why this tick must hold its agent jobs, or None. The same fence ``ensure_gateway_runtime``
    judges. Fails open: a broken probe must not stop cron (a refused fire is still parked)."""
    try:
        from hermes_cli.gateway_runtime import _update_fenced
        from hermes_constants import get_default_hermes_root, get_hermes_home, get_process_hermes_home

        if os.environ.get("HERMES_TUI_GATEWAY_URL", "").strip():
            return None  # explicit remote gateway: this install's update does not fence it
        home = get_hermes_home().resolve()
        if not _update_fenced({home, get_process_hermes_home(), get_default_hermes_root()}):
            return None
        return None if _fires_reach_owner_directly(home) else "update_paused"
    except Exception:
        logger.warning("Cron admission-hold probe failed; dispatching normally", exc_info=True)
        return None


def note_tick_held(reason: str, held: list) -> None:
    """Record one held tick: keep one-shots inside their grace, show the reason on each newly held
    job, and log when the set grows (and hourly while the hold lasts)."""
    from cron.dispatch_hold import note_held
    from cron.jobs import _current_cron_store, _hermes_now, _jobs_lock, load_jobs, save_jobs

    note_held()
    now = time.monotonic()
    hold = _holds.setdefault(
        str(_current_cron_store().cron_dir), {"since": now, "logged": None, "ids": set()})
    fresh = {str(job["id"]) for job in held} - hold["ids"]
    if fresh:
        with _jobs_lock():
            jobs = load_jobs()
            for job in jobs:
                if str(job.get("id")) in fresh:
                    job["last_fire_error"] = {"at": _hermes_now().isoformat(), "detail": _held_detail(reason)}
            save_jobs(jobs)
        hold["ids"] |= fresh
    if fresh or (hold["ids"] and now - hold["logged"] >= _REMIND_SECONDS):
        hold["logged"] = now
        logger.warning(
            "Cron tick is holding %d due agent job(s) for %.0f min (gateway admission: %s); each runs "
            "once when it reopens: %s", len(hold["ids"]), (now - hold["since"]) / 60, reason,
            ", ".join(sorted(hold["ids"])))


def note_tick_open() -> None:
    """The fence is gone: this process's hold on the active store has ended."""
    if not _holds:
        return
    from cron.jobs import _current_cron_store

    hold = _holds.pop(str(_current_cron_store().cron_dir), None)
    if hold and hold["ids"]:
        logger.info("Cron admission reopened after %.0f min; running %d held agent job(s): %s",
                    (time.monotonic() - hold["since"]) / 60, len(hold["ids"]), ", ".join(sorted(hold["ids"])))


def _held_detail(reason: str) -> str:
    return f"Held, not failed: the gateway admits no new work ({reason}); this runs once it does."


def refusal_reason(exc: BaseException) -> Optional[str]:
    """The reason when *exc* is a restarting owner's own refusal (nothing admitted), else None."""
    from hermes_cli.gateway_client import GatewayUnavailableError
    from hermes_cli.gateway_owner_restart import OWNER_RESTART_REASONS

    if isinstance(exc, GatewayUnavailableError):
        # ``starting``: the successor did not come up inside this fire's wait.
        return (exc.reason_code or exc.state) if exc.state in {"draining", "starting"} else None
    reason = str(getattr(exc, "reason", None) or exc)
    return reason if reason in OWNER_RESTART_REASONS else None


def _held_slot(job: dict[str, Any], stored: dict[str, Any], instant: str) -> str:
    """The occurrence as the schedule stored it. The exact string matters: an off-lattice retry or
    recovery instant is recognised by it, and a UTC rewrite would read as a timezone migration."""
    from cron.jobs import _parse_aware
    from cron.jobs_time import zone_for_job
    from cron.occurrences import scheduled_instant

    raw = (job.get("last_dispatch") or {}).get("scheduled_at")
    if scheduled_instant(raw) == instant:
        return raw
    parsed = _parse_aware(instant, zone_for_job(stored))
    return parsed.isoformat() if parsed is not None else instant


def _give_back(job: dict[str, Any], stored: dict[str, Any], extra_prompt: Optional[str], now: str) -> None:
    """Undo what claiming this fire took from *stored*, so the next open tick fires it again."""
    from cron import extra_fire
    from cron.jobs import is_job_runnable

    kind = (stored.get("schedule") or {}).get("kind")
    repeat = stored.get("repeat") or {}
    if (kind == "once" and not extra_fire.is_extra(job) and (repeat.get("times") or 0) > 0
            and (repeat.get("completed") or 0) > 0):
        repeat["completed"] -= 1  # claim_dispatch counted a dispatch that never started
    if not is_job_runnable(stored) or stored.get("schedule") != job.get("schedule"):
        return  # paused or rescheduled while the fire was out: that decision stands
    instant = job.get("_scheduled_instant")
    if instant is None:  # a run-now
        if not extra_fire.queued(stored):
            stored[extra_fire.RESTORE_KEY] = stored.get("next_run_at")
            stored["next_run_at"] = stored["manual_run_at"] = now
        if extra_prompt:
            stored["manual_run_prompt"] = extra_prompt
    elif extra_fire.queued(stored):  # a run-now arrived meanwhile: it now covers this occurrence
        stored[extra_fire.RESTORE_KEY] = _held_slot(job, stored, instant)
    else:
        stored["next_run_at"] = _held_slot(job, stored, instant)


def park_held_fire(job: dict[str, Any], execution_id: str, *, extra_prompt: Optional[str] = None) -> bool:
    """Give a refused fire's occurrence back and close its row as ``missed``. False when it must be
    booked as an ordinary failure: too many refusals in a row, or the fire claim is not ours."""
    from cron import extra_fire
    from cron.dispatch_hold import note_held
    from cron.executions import finish_execution
    from cron.jobs import _hermes_now, _under_fire_fence, _with_job, save_jobs

    reason = str(job.get(FLAG) or "")
    claim = job.get("fire_claim")
    owner = claim.get("by") if isinstance(claim, dict) else None
    if not reason or not owner:
        return False

    def apply(jobs, _i, stored):
        live = stored.get("fire_claim")
        if not isinstance(live, dict) or live.get("by") != owner:
            return False
        state = stored.get(STATE_KEY) or {}
        count = int(state.get("count") or 0) + 1
        if count > MAX_HELD_FIRES:
            return False
        now = _hermes_now().isoformat()
        _give_back(job, stored, extra_prompt, now)
        stored["fire_claim"] = None
        stored.pop("pending_slot", None)
        if stored.get("run_claim") is not None:
            stored["run_claim"] = None
        stored[STATE_KEY] = {"since": state.get("since") or now, "count": count, "reason": reason}
        stored["last_fire_error"] = {"at": now, "detail": _held_detail(reason)}
        save_jobs(jobs)
        return True

    if not _under_fire_fence(job["id"], lambda: _with_job(job["id"], apply, False)):
        return False
    note_held()  # a one-shot's grace counts from the end of the hold
    logger.warning("Job '%s': gateway admission is closed (%s); fire %s held, it runs again once open",
                   job.get("name", job["id"]), reason, execution_id)
    what = "manual run" if job.get("_scheduled_instant") is None or extra_fire.is_extra(job) else "slot"
    finish_execution(
        execution_id, success=False, missed=True,
        error=f"missed \u00d71 (gateway admission closed: {reason}; held {what}, collapsed into one catch-up run)")
    return True
