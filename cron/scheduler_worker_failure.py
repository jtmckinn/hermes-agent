"""Job-level visibility for a recovered, acknowledged worker death."""


def record_unknown_worker_outcome(
    job: dict, *, error=None, adapters=None, loop=None
) -> bool:
    """Project only this fire's uncertain outcome, without retrying its side effects.

    A terminal ledger row alone does not retire the job claim or notify its owner.
    Fence the notice and bookkeeping together so recovery cannot overwrite a newer
    fire or duplicate a failure the worker already recorded.
    """
    from cron import scheduler
    from cron.unreachable_retry import is_retry_run

    execution = scheduler.get_execution(str(job["execution_id"]))
    if not execution or execution.get("status") != "unknown":
        return False
    claim = job.get("fire_claim")
    owner = str(claim.get("by") or "") if isinstance(claim, dict) else ""
    if not owner:
        return False
    with scheduler.fire_claim_fence(job["id"], expected_owner=owner) as owns_claim:
        if not owns_claim:
            return True
        error = error or execution["error"]
        scheduler.logger.error("Job '%s': %s", job["id"], error)
        scope_tokens = scheduler._install_fire_secret_scope()
        delivery_error = None
        try:
            delivery_error, _ = scheduler._deliver_crash_failure(
                job, error, adapters=adapters, loop=loop
            )
        finally:
            scheduler._reset_fire_secret_scope(scope_tokens)
            _stamp_admission_notified(job["id"], str(job["execution_id"]))
            scheduler.mark_job_run(
                job["id"],
                False,
                error,
                delivery_error=delivery_error,
                expected_fire_owner=owner,
                # A ladder re-run's occurrence already counted toward repeat.
                **({"ladder_rung": True} if is_retry_run(job) else {}),
            )
    return True


def _stamp_admission_notified(job_id: str, execution_id: str) -> None:
    """Record on this fire's gateway admission that its failure notice already went out.

    The admission survives the worker; after a gateway restart ``reconcile_pending`` books its
    receipt. A failed receipt (``interrupted``) is the same failure this notice announced, so
    the stamp lets it settle without a second notice or a second streak count. Best-effort:
    a lost stamp costs only the duplicate notice it exists to prevent.
    """
    import json
    import logging

    try:
        from cron.scheduler_authority import journal_path
        from utils import atomic_json_write

        path = journal_path(job_id, execution_id)
        if not path.exists():
            return
        record = json.loads(path.read_text(encoding="utf-8-sig"))
        record["failure_notified"] = True
        atomic_json_write(path, record, mode=0o600, fsync_dir=True)
    except Exception:
        logging.getLogger(__name__).warning(
            "Cron %s: could not stamp admission %s as notified", job_id, execution_id,
            exc_info=True)


def external_worker_exited_reason(returncode: int | None) -> str:
    """Cause for an attempt whose restart-safe worker this process watched exit.

    The generic dead-owner sweep can only say the owner vanished, so it names a
    scheduler restart — but this waiter never lost its scheduler: it handed the
    attempt to the external worker and then saw that worker exit with this status.
    The run is still ``unknown`` rather than ``failed`` (whether side effects ran is
    still unknown); only the cause becomes truthful (#128509).
    """
    return (
        f"Restart-safe cron worker exited with status {returncode} after adopting this "
        "execution, without writing a durable terminal state; whether side effects ran "
        "is unknown."
    )
