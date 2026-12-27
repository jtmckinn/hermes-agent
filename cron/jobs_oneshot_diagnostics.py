"""Operator-visible traces left when the due scan or the dispatch-limit guard removes a
one-shot that never completed (``cron/jobs.py`` late-imports these): a diagnostic file in the
job's output dir, and for a past-grace retire also ONE owner-lane notice through the durable
delivery queue (file traces alone reach no one)."""
import logging
from typing import Any

logger = logging.getLogger("cron.jobs")


def _write(job: dict[str, Any], text: str, what: str) -> bool:
    """Best-effort operator-visible trace in the job's output dir; never breaks the caller."""
    from cron.jobs import save_job_output

    try:
        save_job_output(job.get("id", ""), text)
        return True
    except Exception:
        logger.debug("Failed to write %s diagnostic for job %r", what, job.get("id"), exc_info=True)
        return False


def write_wedged(job: dict[str, Any]) -> None:
    """Trace for a wedged one-shot removal: dispatch was claimed but mark_job_run never ran
    (interrupted mid-run); removing it silently would leave no output, error, or record.

    A finite one-shot whose dispatch was claimed (``repeat.completed`` >= ``repeat.times``) but which never
    reached ``mark_job_run`` (``last_run_at`` is null) was interrupted mid-run — scheduler restart, gateway
    kill, or a non-Exception escape (#73973). The recovery guards remove such jobs so they stop appearing
    due, but a silent removal leaves the user with no output, no error, and no job record. Write a small
    diagnostic file into the job's output directory so the removal is observable and debuggable.
    """
    from cron.jobs import _hermes_now

    if job.get("last_run_at") is not None:
        return  # a prior run was recorded — normal completion race, not a wedge
    repeat = job.get("repeat") or {}
    claim = job.get("run_claim") or {}
    written = _write(
        job,
        "# Cron job removed without producing output\n\n"
        f"- job id: {job.get('id')}\n"
        f"- name: {job.get('name')}\n"
        f"- dispatch claimed: {repeat.get('completed', '?')}/{repeat.get('times', '?')}\n"
        f"- run claimed at: {claim.get('at', 'unknown')} by {claim.get('by', 'unknown')}\n"
        f"- removed at: {_hermes_now().isoformat()}\n\n"
        "This one-shot job's dispatch was claimed, but the run never "
        "completed (`last_run_at` was never written) — the scheduler "
        "process was most likely killed or restarted mid-execution. The "
        "job has been removed to stop it re-firing; recreate it to run "
        "again.\n",
        "wedged-oneshot")
    if written:
        logger.warning(
            "Job '%s': removed without a completed run — diagnostic written to "
            "its output directory",
            job.get("name", job.get("id", "?")))


def write_missed(job: dict[str, Any], next_run: str) -> None:
    """Trace for a never-ran one-shot retired outside the grace window (else it would just vanish).
    """
    from cron.jobs import ONESHOT_GRACE_SECONDS, _hermes_now

    _write(
        job,
        "# Cron job removed before firing (run time outside grace window)\n\n"
        f"- job id: {job.get('id')}\n"
        f"- name: {job.get('name')}\n"
        f"- scheduled run time: {next_run}\n"
        f"- grace window: {ONESHOT_GRACE_SECONDS}s\n"
        f"- removed at: {_hermes_now().isoformat()}\n\n"
        "This one-shot's run time is more than the grace window in the "
        "past (scheduler down past the window, host asleep, or jobs.json "
        "edited), which is outside the 'will never fire' contract "
        "enforced at create/update/resume time. The job was removed "
        "without running; recreate it (or use the Run button) to "
        "schedule it again.\n",
        "missed-oneshot")


def notify_retired_oneshot(job: dict[str, Any], next_run: str) -> None:
    """Queue ONE owner-lane notice when a past-grace one-shot is retired (t_9e7ba361).

    The output-dir diagnostic and the ``missed ×1`` ledger row are invisible to the job's
    owner: nothing on the retire path delivers, so a self-rescheduling one-shot chain stopped
    silently whenever the scheduler was down past the grace window (agentops 2026-12-20: three
    days unnoticed). Queue the notice through the durable delivery queue keyed by the job id
    (``<job_id>:oneshot-retired``): the queue's INSERT-OR-IGNORE + tombstones make it exactly
    one per job id even across persist retries or a recreated id. ``for_failure=True`` routes
    it the failure lane — ``failure_deliver`` when the job carries one, else ``deliver`` — and
    keeps it out of the run-outcome bookkeeping a retired job no longer has. A ``local`` job
    has no lane: the gateway drain settles the row silently. Best-effort: a queue failure must
    never break the due scan (the file trace and ledger row already recorded the retire).
    """
    from cron.delivery_queue import enqueue

    job_id = str(job.get("id") or "")
    if not job_id:
        return
    content = (
        "One-shot cron job retired without running\n\n"
        f"- job: {job.get('name') or job_id}\n"
        f"- job id: {job_id}\n"
        f"- scheduled run time: {next_run}\n"
        "- reason: the run time passed more than the grace window while the scheduler was\n"
        "  down, and catch-up is off for this job.\n\n"
        "If this job was the next link of a checkpoint chain, the chain has stopped. To keep\n"
        "downtime from ending a chain: recreate the follow-up now, and create future links\n"
        "with `--catch-up on`, or use a recurring job for open-ended checks.\n"
    )
    try:
        enqueue(f"{job_id}:oneshot-retired", dict(job), content, for_failure=True)
    except Exception:
        logger.warning("Job '%s': could not queue the retired-oneshot notice",
                       job_id, exc_info=True)
