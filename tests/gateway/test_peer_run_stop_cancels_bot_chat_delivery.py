"""``POST /v1/runs/{id}/stop`` for a run delivered into a live Bot Chat withdraws the chat's
own queue entry (``session_bot_cancel``), not just the local waiting task.

The fault (seen on the HTPC 2026-12-23): stopping a run whose turn the chat's FIFO held settled
the run ``cancelled`` while the message stayed ``queued`` (it ran once the chat was free) or kept
``started`` and wrote its reply anyway. The fix stops the admission itself: a queued entry
settles cancelled and never runs, a started one is stopped at its exact generation, the run
reads ``cancelled`` only once the admission has settled, and a neighbour's queued message in the
same chat is untouched.
"""
import asyncio
import json
from types import SimpleNamespace

import pytest
import pytest_asyncio
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from gateway.session_contract import SessionActor
from persistence import AuthorityRefusal
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_session
from tests.waiting import async_wait_until

AUTHOR = {"id": "bot:cto", "name": "cto", "is_bot": True}
NEIGHBOUR = {"id": "bot:cfo", "name": "cfo", "is_bot": True}


@pytest_asyncio.fixture
async def peer(tmp_path, monkeypatch, api_store):
    """A served Bot Chat whose fake turns park on per-text gates (``peer.gates[text]``), so a
    second delivery is provably ``queued`` behind a ``started`` one until the gate is set."""
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_local import create_local_session
    from gateway.session_local_title import title_new_session

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(run, '_load_gateway_config', lambda: {'platform_toolsets': {'cli': []}})
    monkeypatch.setattr('bots.dm_delivery._LIVE_WAIT_SECONDS', 2.0)
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    runner = SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False,
                             _evict_cached_agent=lambda route: None, _cached_agent_for=lambda route: None,
                             persistence=api_store(store.persistence))
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='fixture')
    owner = SessionActor('uid:1000', 'default',
                         frozenset({'session:create', 'session:read', 'session:submit'}), 'native')
    chat = create_local_session(authority, owner, {'request_id': 'bot', 'source': 'gui', 'cwd': str(tmp_path),
                                                   'model': 'fixture', 'toolsets': []})
    title_new_session(authority, chat, 'Bot Chat')
    seed_session(authority.persistence, 'scratch', 'api_server')
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    adapter.gateway_runner = runner
    adapter._home_stores[str(tmp_path)] = authority.persistence
    from gateway.config import Platform
    runner.adapters[Platform.API_SERVER] = adapter
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    executed, gates = [], {}

    async def execute(authority, ref, row):
        text = row['payload']['text']
        executed.append(text)
        gate = gates.get(text)
        if gate is not None:
            await asyncio.wait_for(gate.wait(), 30)
        return 'pong'

    monkeypatch.setattr('gateway.session_finite.execute_finite_admission', execute)
    app = web.Application()
    app.router.add_post("/v1/runs", adapter._handle_runs)
    app.router.add_get("/v1/runs/{run_id}", adapter._handle_get_run)
    app.router.add_post("/v1/runs/{run_id}/stop", adapter._handle_stop_run)
    try:
        async with TestClient(TestServer(app)) as cli:
            yield SimpleNamespace(
                cli=cli, authority=authority, adapter=adapter, chat=chat.session_id, home=tmp_path,
                executed=executed, gates=gates,
                rows=lambda: raw_holder(authority.persistence)._read_all(
                    "SELECT admission_id, status, outcome, generation,"
                    " json_extract(payload_json, '$.text') AS text"
                    " FROM session_admissions ORDER BY seq"))
    finally:
        adapter._response_store.close()
        adapter._run_idempotency_store.close()
        store.close_all_db_handles()


async def _run(peer, text, author=AUTHOR):
    resp = await peer.cli.post("/v1/runs", json={"input": text, "session_id": peer.chat, "author": author})
    assert resp.status in (200, 202), await resp.text()
    return (await resp.json())["run_id"]


async def _status(peer, run_id):
    resp = await peer.cli.get(f"/v1/runs/{run_id}")
    assert resp.status == 200, await resp.text()
    return await resp.json()


async def _delivered(peer, run_id):
    """The run's recorded delivery id once its task has admitted it into the chat."""
    status = {}
    for _ in range(400):
        status = await _status(peer, run_id)
        if status.get("delivery_id"):
            return status["delivery_id"]
        await asyncio.sleep(0.05)
    raise AssertionError(f"run {run_id} never recorded a Bot Chat delivery: {status}")


async def _final(peer, run_id, expected, *, timeout=15):
    status = {}
    for _ in range(int(timeout / 0.05)):
        status = await _status(peer, run_id)
        if status["status"] == expected:
            return status
        if status["status"] in ("cancelled", "completed", "failed"):
            raise AssertionError(f"run {run_id} settled {status['status']}, expected {expected}")
        await asyncio.sleep(0.05)
    raise AssertionError(f"run {run_id} never reached {expected}: last {status}")


def _row(peer, text):
    return next(row for row in peer.rows() if row["text"] == text)


@pytest.mark.asyncio
async def test_stopping_a_queued_delivered_run_cancels_its_admission_and_it_never_runs(peer):
    # DONE WHEN 1 + the neighbour clause of 4: the chat runs 'busy first'; 'stop me' and the
    # neighbour's 'next up' are both queued behind it. Stopping 'stop me' must hole-punch its
    # own queue entry, leave the neighbour's intact and runnable, and never let the stopped
    # message run when the chat frees up.
    peer.gates["busy first"] = asyncio.Event()
    run_busy = await _run(peer, "busy first")
    await async_wait_until(lambda: peer.executed == ["busy first"], timeout=15, interval=.05,
                           what='the gated first turn to start')
    run_stop = await _run(peer, "stop me")
    await _delivered(peer, run_stop)
    run_neighbour = await _run(peer, "next up", NEIGHBOUR)
    await _delivered(peer, run_neighbour)
    assert _row(peer, "stop me")["status"] == "queued"

    resp = await peer.cli.post(f"/v1/runs/{run_stop}/stop")
    assert resp.status == 200, await resp.text()
    body = await resp.json()
    assert body["status"] == "stopping", body  # the stop only starts here; the receipt ends the run

    row = _row(peer, "stop me")
    assert (row["status"], row["outcome"]) == ("terminal", "cancelled"), \
        "a stopped queued run left its admission live — the message would still run"
    neighbour = _row(peer, "next up")
    assert neighbour["status"] == "queued", "the neighbour's queued message lost its place"

    peer.gates["busy first"].set()
    assert await _final(peer, run_stop, "cancelled")
    assert await _final(peer, run_neighbour, "completed")
    assert await _final(peer, run_busy, "completed")
    assert peer.executed == ["busy first", "next up"], "the stopped message ran anyway"
    # Durable: the receipt itself says cancelled, not just this process's belief.
    status = await _status(peer, run_stop)
    record = json.loads((peer.home / "runtime" / "bot_live_delivery"
                         / f"{status['delivery_id']}.json").read_text())
    assert record["status"] == "cancelled"


@pytest.mark.asyncio
async def test_stopping_a_started_delivered_run_stops_that_exact_turn_and_never_says_cancelled_early(
        peer, monkeypatch):
    # DONE WHEN 2 + 3: the Stop must land on the started claim's exact generation, and while the
    # admission is still live the run reads ``stopping`` — never a premature ``cancelled``.
    stopped = []
    real_interrupt = peer.authority.interrupt

    async def spy(actor, ref, generation, **kwargs):
        stopped.append(generation)
        return await real_interrupt(actor, ref, generation, **kwargs)

    monkeypatch.setattr(peer.authority, "interrupt", spy)
    peer.gates["busy running"] = asyncio.Event()
    run_id = await _run(peer, "busy running")
    delivery_id = await _delivered(peer, run_id)
    await async_wait_until(lambda: _row(peer, "busy running")["status"] == "started",
                           timeout=15, interval=.05, what='the delivered turn to start')

    resp = await peer.cli.post(f"/v1/runs/{run_id}/stop")
    assert resp.status == 200, await resp.text()
    assert (await resp.json())["status"] == "stopping"
    generation = _row(peer, "busy running")["generation"]
    assert stopped == [generation], f"the Stop did not reach the started claim at its generation: {stopped}"
    assert (await _status(peer, run_id))["status"] == "stopping", \
        "the run read cancelled while its admission was still running"

    peer.gates["busy running"].set()  # the fake answers despite the Stop; the end still comes
    # from the settled admission, never from the flag: the run reads whatever the receipt says.
    assert await _final(peer, run_id, "completed")
    row = _row(peer, "busy running")
    assert (row["status"], row["outcome"]) == ("terminal", "completed")
    record = json.loads((peer.home / "runtime" / "bot_live_delivery"
                         / f"{delivery_id}.json").read_text())
    assert record["status"] == "settled"


@pytest.mark.asyncio
async def test_stop_landing_as_the_drain_claims_the_queued_entry_stops_the_claim_not_a_lie(peer, monkeypatch):
    # The race the card names: the entry starts just as the stop arrives. The queued cancel
    # comes back stale (the drain claimed it); the lane must stop that exact claim instead of
    # settling the run over a live turn — the message must never run to completion while the
    # run says cancelled.
    peer.gates["busy first"], peer.gates["busy racy"] = asyncio.Event(), asyncio.Event()
    run_busy = await _run(peer, "busy first")
    await async_wait_until(lambda: peer.executed == ["busy first"], timeout=15, interval=.05,
                           what='the gated first turn to start')
    run_racy = await _run(peer, "busy racy")
    await _delivered(peer, run_racy)
    assert _row(peer, "busy racy")["status"] == "queued"

    real = peer.authority.cancel_or_claimed
    fired = []

    async def claim_on_stop(actor, ref, admission_id):
        # The drain promotes this very entry between the stop's read and its commit.
        if admission_id == _row(peer, "busy racy")["admission_id"] and not fired:
            fired.append(admission_id)
            peer.gates["busy first"].set()
            await async_wait_until(lambda: _row(peer, "busy racy")["status"] == "started",
                                   timeout=15, interval=.02, what='the drain to claim the queued entry')
        return await real(actor, ref, admission_id)

    monkeypatch.setattr(peer.authority, "cancel_or_claimed", claim_on_stop)
    resp = await peer.cli.post(f"/v1/runs/{run_racy}/stop")
    assert resp.status == 200, await resp.text()
    assert (await resp.json())["status"] == "stopping", "a claimed stop was reported as settled"
    assert fired, "the stop never met the claim race it must handle"

    peer.gates["busy racy"].set()
    assert await _final(peer, run_racy, "completed")
    row = _row(peer, "busy racy")
    assert (row["status"], row["outcome"]) == ("terminal", "completed"), \
        "the claimed stop must not settle the run over a live turn (the old cancelled lie)"
    assert peer.executed == ["busy first", "busy racy"]  # it started; the run ended only with it
    assert await _final(peer, run_busy, "completed")


@pytest.mark.asyncio
async def test_stop_arriving_before_the_task_records_its_delivery_still_withdraws_the_entry(peer):
    # The run is still 'queued' (no delivery_id on its status yet) when the stop lands: the old
    # lane cancelled the waiter, the flag cancelled the run — and the admitted message ran.
    peer.gates["busy first"] = asyncio.Event()
    run_busy = await _run(peer, "busy first")
    await async_wait_until(lambda: peer.executed == ["busy first"], timeout=15, interval=.05,
                           what='the gated first turn to start')
    run_id = await _run(peer, "stop me")  # no gate: if it ever runs, it completes — the failure this catches

    resp = await peer.cli.post(f"/v1/runs/{run_id}/stop")
    assert resp.status == 200, await resp.text()
    assert (await resp.json())["status"] == "stopping"

    peer.gates["busy first"].set()
    assert await _final(peer, run_id, "cancelled")
    assert await _final(peer, run_busy, "completed")
    # Give the chat time to spend the freed slot: on the old lane the queued entry survived the
    # stop and ran here — after the run had already been reported cancelled.
    row = {}
    for _ in range(60):
        row = _row(peer, "stop me")
        if row["status"] == "terminal":
            break
        await asyncio.sleep(0.05)
    assert (row["status"], row["outcome"]) == ("terminal", "cancelled"), \
        f"the early-flag stop left the admission live: {row}"
    assert "stop me" not in peer.executed, "the early-flag run's message ran after its stop"


@pytest.mark.asyncio
async def test_legacy_mailbox_delivery_without_an_admission_keeps_the_old_cancel(peer, monkeypatch):
    # The lane defers (None) for a receipt no FIFO admitted: the waiter's own cancel ends the
    # run as before — no new refusal is invented for the legacy mailbox shape.
    peer.gates["busy first"] = asyncio.Event()
    run_id = await _run(peer, "busy first")
    assert await _delivered(peer, run_id)

    from gateway.platforms import api_server_authority_runs as lane

    async def no_lane(*_args, **_kwargs):
        return None

    monkeypatch.setattr(lane, "stop_run_delivery", no_lane)
    resp = await peer.cli.post(f"/v1/runs/{run_id}/stop")
    assert resp.status == 200, await resp.text()
    assert (await resp.json())["status"] == "stopping"
    # Old behavior: the waiter's cancel ends the run; the chat's turn is its own business.
    assert await _final(peer, run_id, "cancelled")
    peer.gates["busy first"].set()  # let the abandoned turn finish so teardown sees no parked fake


@pytest.mark.asyncio
async def test_store_refusal_on_the_withdraw_surfaces_as_the_documented_error(peer, monkeypatch):
    from gateway.platforms import api_server_authority_runs as lane

    async def draining(adapter, run_id, delivery_id):
        # The lane ran and the store refused the withdraw: the caller must answer the refusal,
        # not silently fall through to a stop that would lie.
        raise AuthorityRefusal('runtime_draining')

    monkeypatch.setattr(lane, "stop_run_delivery", draining)
    peer.gates["busy first"] = asyncio.Event()
    run_id = await _run(peer, "busy first")
    await _delivered(peer, run_id)
    resp = await peer.cli.post(f"/v1/runs/{run_id}/stop")
    assert resp.status == 503, await resp.text()
    peer.gates["busy first"].set()
    assert await _final(peer, run_id, "completed")
