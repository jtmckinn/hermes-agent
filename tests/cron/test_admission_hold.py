"""An agent fire the gateway cannot admit is held and redriven, never booked as a failed run.

``hermes update`` fences the install while the gateway still serves live chats (6 h on 2026-12-20).
Every agent job due in that window was handed to a worker, refused with ``GatewayUnavailableError:
Gateway draining: update_paused`` and recorded as a failure with a notice, and a ``monitor_script``
job never read its source. The fence here is the real marker judged by the real
``ensure_gateway_runtime``; only the reopened gateway is a stand-in peer.
"""
from contextlib import asynccontextmanager
from datetime import timedelta
import os

import pytest

import cron.jobs as J
import cron.scheduler as S
from cron import executions, scheduler_authority
from hermes_cli import gateway_client, update_lock


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    for sub in ("cron", "scripts"):
        (home / sub).mkdir(parents=True)
    home.chmod(0o700)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("INVOCATION_ID", raising=False)
    monkeypatch.delenv("HERMES_TUI_GATEWAY_URL", raising=False)
    monkeypatch.setattr(executions, "EXECUTIONS_FILE", home / "cron" / "executions.db")
    monkeypatch.setattr(S, "_hermes_home", home)
    monkeypatch.setattr(S, "_sweep_mcp_orphans", lambda: None)
    S._running_job_ids.clear()
    with J.use_cron_store(home):
        yield home
    S._shutdown_parallel_pool()


@pytest.fixture
def notices(monkeypatch):
    """Every notice a run would send: agent runs queue theirs, crashes send directly."""
    sent = []
    from cron import delivery_queue
    monkeypatch.setattr(delivery_queue, "enqueue",
                        lambda eid, job, text, **k: sent.append(text) or {"status": "queued"})
    monkeypatch.setattr(S, "_deliver_result", lambda job, text, **k: sent.append(text))
    return sent


def _fence(home, up=True):
    marker = home / ".hermes-update-in-progress"
    # A live updater's claim (this process stands in for it): ensure answers draining/update_paused.
    if up:
        assert update_lock.claim_marker_for(os.getpid(), path=marker)
    else:
        marker.unlink()


def _reopened(monkeypatch, answer=(True, "doc", "agent answer", None), submit=None):
    """A gateway that admits again, with the owner's side of the forwarded-gate handshake."""
    calls = []

    class Peer:
        async def rpc(self, method, **params):
            op = method.removeprefix("cron.")
            calls.append(op)
            if op == "recover":
                path = scheduler_authority.journal_path(params["job_id"], params["request_id"])
                nonce = path.with_suffix(".pregate")
                return {"status": "missing", "result": None,
                        **({"consumes_prepared": nonce.read_text()} if nonce.exists() else {})}
            if op == "submit":
                if submit is not None:
                    raise submit
                return {"session_id": "s", "admission_id": "a"}
            return {"status": "terminal", "result": list(answer)}

    @asynccontextmanager
    async def connected():
        yield Peer()

    monkeypatch.setattr(gateway_client, "connect_gateway", connected)
    return calls


def _due(job_id, ago=60, **fields):
    stored = J.load_jobs()
    slot = (J._hermes_now() - timedelta(seconds=ago)).isoformat()
    row = next(r for r in stored if r["id"] == job_id)
    row.update({"next_run_at": slot, **fields})
    if row["schedule"]["kind"] == "once":
        row["schedule"]["run_at"] = slot
    J.save_jobs(stored)
    return slot


def _job(**kw):
    return J.create_job(**{"prompt": "report", "schedule": "every 1h", "name": "agent",
                           "deliver": "telegram:1", "model": "m", **kw})


def _rows(job_id):
    return [(r["status"], r["error"]) for r in executions.list_executions(job_id=job_id, limit=50)]


def _blind_tick_gate(monkeypatch):
    """The fence rises between the tick's check and the worker's connect."""
    from cron import admission_hold
    monkeypatch.setattr(admission_hold, "tick_hold", lambda: None)


def test_monitor_job_due_inside_an_update_fence_is_held_then_runs_its_monitor(home, notices, monkeypatch, caplog):
    counter = home / "ran"
    (home / "scripts" / "watch.py").write_text(
        f"from pathlib import Path\np = Path({str(counter)!r})\n"
        "p.write_text(str(int(p.read_text()) + 1) if p.exists() else '1')\nprint('changed')\n")
    job = _job(monitor_script="watch.py")
    slot = _due(job["id"])
    _fence(home)
    with caplog.at_level("WARNING", logger="cron.scheduler"):
        for _ in range(3):
            assert S.tick(verbose=False) == 0
    held = J.get_job(job["id"])
    assert (held["next_run_at"], held["last_status"], held.get("failure_streak") or 0) == (slot, None, 0)
    assert "Held, not failed" in held["last_fire_error"]["detail"]
    assert _rows(job["id"]) == [] and notices == [] and not counter.exists()
    assert len([r for r in caplog.records if "is holding" in r.getMessage()]) == 1, "one line, not one per tick"

    _fence(home, up=False)
    _reopened(monkeypatch)
    assert S.tick(verbose=False) == 1
    done = J.get_job(job["id"])
    assert counter.read_text() == "1", "the monitor leg runs once after release"
    assert done["last_status"] in {"ok", "delivery_queued"} and "last_fire_error" not in done
    assert notices == ["agent answer"] and [s for s, _ in _rows(job["id"])] == ["completed"]


def test_script_only_job_keeps_firing_through_the_fence(home, notices):
    (home / "scripts" / "dog.py").write_text("print('bark')\n")
    dog = _job(prompt=None, script="dog.py", no_agent=True, name="dog")
    agent = _job()
    _due(dog["id"]), _due(agent["id"])
    _fence(home)
    assert S.tick(verbose=False) == 1
    assert notices == ["bark"] and _rows(agent["id"]) == []


def test_long_fence_costs_one_catch_up_run_not_a_replay_or_a_loss(home, notices, monkeypatch):
    job = _job()
    _due(job["id"], ago=6 * 3600)
    _fence(home)
    S.tick(verbose=False)
    _fence(home, up=False)
    calls = _reopened(monkeypatch)
    S.tick(verbose=False), S.tick(verbose=False)
    assert calls.count("submit") == 1 and notices == ["agent answer"]


@pytest.mark.parametrize("schedule", ["every 1h", "0 */6 * * *"])
def test_fire_refused_after_dispatch_goes_back_to_its_slot_and_runs(home, notices, monkeypatch, schedule):
    job = _job(schedule=schedule)
    slot = _due(job["id"])
    if schedule[0] == "0":  # a legal cron instant, or the stale-expression guard re-anchors it
        slot = (J._hermes_now().replace(minute=0, second=0, microsecond=0)
                - timedelta(hours=J._hermes_now().hour % 6)).isoformat()
        _due(job["id"], next_run_at=slot)
    _blind_tick_gate(monkeypatch)
    _fence(home)
    S.tick(verbose=False)
    held = J.get_job(job["id"])
    assert held["next_run_at"] == slot and held["fire_claim"] is None and held["last_status"] is None
    (status, error), = _rows(job["id"])
    assert status == "missed" and "update_paused" in error and notices == []

    _fence(home, up=False)
    _reopened(monkeypatch)
    S.tick(verbose=False)
    assert notices == ["agent answer"] and "admission_hold" not in J.get_job(job["id"])
    assert [s for s, _ in _rows(job["id"])][0] == "completed"


def test_draining_owner_refusing_the_submit_is_held_too(home, notices, monkeypatch):
    job = _job()
    slot = _due(job["id"])
    _reopened(monkeypatch, submit=gateway_client.GatewayRPCError("runtime_draining", None, {}))
    S.tick(verbose=False)
    assert J.get_job(job["id"])["next_run_at"] == slot and notices == []
    assert not list((home / "cron" / "admissions").glob("*.json")), "no refusal left for recovery to book"
    scheduler_authority.reconcile_pending()
    assert notices == [] and J.get_job(job["id"])["last_status"] is None


def test_pre_run_script_that_already_ran_still_fails_loudly(home, notices, monkeypatch):
    (home / "scripts" / "pre.py").write_text("print('data')\n")
    job = _job(script="pre.py")
    _due(job["id"])
    _reopened(monkeypatch, submit=gateway_client.GatewayRPCError("runtime_draining", None, {}))
    S.tick(verbose=False)
    assert J.get_job(job["id"])["last_status"] == "error" and len(notices) == 1


@pytest.mark.parametrize("failure", [
    gateway_client.GatewayUnavailableError("Gateway inaccessible: x", "inaccessible", "x"),
    gateway_client.GatewayRPCError("not_found", None, {})])
def test_genuine_refusals_still_fail_and_notify(home, notices, monkeypatch, failure):
    job = _job()
    _due(job["id"])
    _reopened(monkeypatch, submit=failure)
    if isinstance(failure, gateway_client.GatewayUnavailableError):
        @asynccontextmanager
        async def down():
            raise failure
            yield
        monkeypatch.setattr(gateway_client, "connect_gateway", down)
    S.tick(verbose=False)
    assert J.get_job(job["id"])["last_status"] == "error" and len(notices) == 1
    assert _rows(job["id"])[0][0] == "failed"


def test_a_failed_agent_run_still_notifies(home, notices, monkeypatch):
    job = _job()
    _due(job["id"])
    _reopened(monkeypatch, answer=(False, "doc", "", "RuntimeError: boom"))
    S.tick(verbose=False)
    assert J.get_job(job["id"])["failure_streak"] == 1 and len(notices) == 1


def test_an_owner_stuck_draining_ends_in_a_failure_notice(home, notices, monkeypatch):
    from cron.admission_hold import MAX_HELD_FIRES
    job = _job()
    _due(job["id"])
    _blind_tick_gate(monkeypatch)
    _fence(home)
    for _ in range(MAX_HELD_FIRES):
        S.tick(verbose=False)
    assert notices == []
    S.tick(verbose=False)
    assert len(notices) == 1 and J.get_job(job["id"])["last_status"] == "error"


@pytest.mark.parametrize("raced", [False, True])
def test_one_shot_due_inside_the_fence_fires_once_after_it(home, notices, monkeypatch, raced):
    at = (J._hermes_now() + timedelta(minutes=5)).isoformat()
    job = _job(schedule=at, name="reminder")
    _due(job["id"], ago=30)
    if raced:
        with monkeypatch.context() as m:
            _blind_tick_gate(m)
            _fence(home)
            S.tick(verbose=False)
        assert (J.get_job(job["id"])["repeat"] or {}).get("completed") == 0
    else:
        _fence(home)
        S.tick(verbose=False)
    _fence(home, up=False)
    _reopened(monkeypatch)
    later = J._hermes_now() + timedelta(seconds=150)  # past the 120 s grace from its due time
    monkeypatch.setattr(J, "_hermes_now", lambda: later)
    S.tick(verbose=False), S.tick(verbose=False)
    assert notices == ["agent answer"]


def test_run_now_refused_by_the_fence_keeps_its_prompt_and_the_scheduled_slot(home, notices, monkeypatch):
    job = _job()
    scheduled = J.get_job(job["id"])["next_run_at"]
    J.trigger_job(job["id"], extra_prompt="only today")
    _blind_tick_gate(monkeypatch)
    _fence(home)
    S.tick(verbose=False)
    held = J.get_job(job["id"])
    assert held["manual_run_prompt"] == "only today" and held["manual_run_restore_at"] == scheduled
    _fence(home, up=False)
    _reopened(monkeypatch)
    S.tick(verbose=False)
    after = J.get_job(job["id"])
    assert notices == ["agent answer"] and after["next_run_at"] == scheduled
    assert "manual_run_prompt" not in after


def test_in_process_owner_is_not_held_by_its_own_install_fence(home, monkeypatch):
    from cron import admission_hold
    from gateway import session_cron
    _fence(home)
    assert admission_hold.tick_hold() == "update_paused"
    monkeypatch.setattr(session_cron, "owner_for_home", lambda h: (object(), object()))
    assert admission_hold.tick_hold() is None
    monkeypatch.setenv("INVOCATION_ID", "x")
    monkeypatch.setattr("gateway.systemd_scope._IS_LINUX", True)
    monkeypatch.setattr("gateway.systemd_scope._is_supervised_gateway_process", lambda: True)
    assert admission_hold.tick_hold() == "update_paused", "a managed gateway fires through external workers"


def test_broken_probe_dispatches_normally(home, monkeypatch):
    from cron import admission_hold
    monkeypatch.setattr("hermes_cli.gateway_runtime._update_fenced",
                        lambda homes: (_ for _ in ()).throw(OSError("probe")))
    assert admission_hold.tick_hold() is None
