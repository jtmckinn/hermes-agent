"""A kanban run on its fallback goes back to its own route inside the same turn (``agent/primary_return.py``).

Real loopback servers stand in for the primary and for a fallback behind a queue. The clock only moves
when a test moves it, so "still limited" and "reset passed" are exact.
"""

from __future__ import annotations

import json
import select
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import hermes_time
import run_agent
from agent import primary_return
from agent.error_classifier import FailoverReason

_RESET_S = 5000


def _sse(delta: dict, finish: str) -> bytes:
    chunks = [{"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m",
               "choices": [{"index": 0, "delta": d, "finish_reason": f}]} for d, f in ((delta, None), ({}, finish))]
    return b"".join(f"data: {json.dumps(c)}\n\n".encode() for c in chunks) + b"data: [DONE]\n\n"


def _text(text: str) -> bytes:
    return _sse({"role": "assistant", "content": text}, "stop")


def _todo(call_id: str) -> bytes:
    call = {"index": 0, "id": call_id, "type": "function", "function": {"name": "todo_list", "arguments": "{}"}}
    return _sse({"role": "assistant", "content": None, "tool_calls": [call]}, "tool_calls")


class _Server:
    """``answer(n, handler)`` returns the SSE body of the n-th chat request, or None once it replied itself."""

    def __init__(self, answer):
        self.requests: list[dict] = []
        self.left_waiting = threading.Event()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def do_GET(self):
                self.send_error(404)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))) or b"{}")
                if not self.path.endswith("/chat/completions"):
                    return self.send_error(404)
                outer.requests.append(body)
                reply = answer(len(outer.requests), self)
                if reply is not None:
                    self.send_response(200)
                    self.send_header("content-type", "text/event-stream")
                    self.end_headers()
                    self.wfile.write(reply)

            def refuse(self):
                body = json.dumps({"error": {"message": "usage limit reached", "type": "rate_limit_error",
                                             "resets_at": time.time() + _RESET_S}}).encode()
                self.send_response(429)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def hold(self, seconds: float) -> bool:
                """Queue the request like the gate: no headers. True when the client hung up meanwhile."""
                if not select.select([self.connection], [], [], seconds)[0]:
                    return False
                outer.left_waiting.set()
                self.close_connection = True
                return True

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()


@pytest.fixture
def serve():
    servers = []

    def start(answer) -> _Server:
        servers.append(_Server(answer))
        return servers[-1]
    yield start
    for server in servers:
        server.httpd.shutdown()
        server.httpd.server_close()


@pytest.fixture
def clock(monkeypatch):
    skew, real = [0.0], hermes_time.deadline_clock
    monkeypatch.setattr(hermes_time, "deadline_clock", lambda: real() + skew[0])
    return skew


@pytest.fixture(autouse=True)
def _kanban_run(monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_test")
    monkeypatch.setenv("HERMES_KANBAN_STOP_NUDGE", "0")


def _agent(primary: _Server, fallback: _Server | None):
    chain = [{"provider": "custom", "model": "local-qfn", "base_url": fallback.url, "api_key": "k"}] if fallback else None
    return run_agent.AIAgent(
        api_key="test-key", base_url=primary.url, model="own-model", provider="custom", quiet_mode=True,
        skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"], max_iterations=8, fallback_model=chain)


def _tool_rows(result) -> list[str]:
    return [m["tool_call_id"] for m in result["messages"] if m.get("role") == "tool"]


def test_limit_mid_run_returns_to_own_route_from_a_waiting_call(serve, clock):
    """The incident: the limit lands mid-run, the fallback call sits in the queue, the limit clears."""
    def own(n, handler):
        if n == 2:
            return handler.refuse()
        return _todo("call_1") if n == 1 else _text("done on own route")

    probes = []

    def queue(_n, handler):
        assert not handler.hold(1.5), "dropped while the primary was still limited"
        probes.append(len(primary.requests))
        clock[0] = _RESET_S + 60
        handler.hold(30)

    primary, fallback = serve(own), serve(queue)
    agent = _agent(primary, fallback)
    session_id = agent.session_id

    result = agent.run_conversation("work the card")

    assert (result["completed"], result["final_response"]) == (True, "done on own route")
    assert fallback.left_waiting.is_set() and len(fallback.requests) == 1
    assert probes == [2], "the limited primary was probed before its reset"
    assert [r["model"] for r in primary.requests] == ["own-model"] * 3
    assert (agent.model, agent._fallback_activated, agent.session_id) == ("own-model", False, session_id)
    # Nothing lost or repeated: the re-sent request is the refused one, and the tool ran once.
    assert primary.requests[2]["messages"] == primary.requests[1]["messages"]
    assert _tool_rows(result) == ["call_1"]


def test_limit_mid_run_returns_to_own_route_between_calls(serve, clock):
    """The fallback answers: its work is kept, and the first call after the reset is on the own route."""
    def local(n, _handler):
        if n == 2:
            clock[0] = _RESET_S + 60
        return _todo(f"local_{n}")

    primary = serve(lambda n, h: h.refuse() if n == 1 else _text("done on own route"))
    fallback = serve(local)

    result = _agent(primary, fallback).run_conversation("work the card")

    assert result["final_response"] == "done on own route"
    assert (len(primary.requests), len(fallback.requests)) == (2, 2)
    assert _tool_rows(result) == ["local_1", "local_2"]


def test_card_pinned_to_the_local_route_keeps_its_place_in_the_queue(serve, clock):
    """Pinned local card (own route = local): the wait is never dropped, whatever the clock says."""
    def queue(_n, handler):
        clock[0] = 10 * _RESET_S
        assert not handler.hold(2.0), "a pinned card lost its place in the queue"
        return _text("done locally")

    local, other = serve(queue), serve(lambda _n, _h: _text("wrong route"))

    result = _agent(local, other).run_conversation("work the card")

    assert result["final_response"] == "done locally"
    assert (len(local.requests), len(other.requests)) == (1, 0)


def test_other_sessions_keep_the_turn_scoped_fallback(serve, clock, monkeypatch):
    monkeypatch.delenv("HERMES_KANBAN_TASK")

    def queue(_n, handler):
        clock[0] = _RESET_S + 60
        assert not handler.hold(1.5)
        return _text("done on fallback")

    primary = serve(lambda _n, h: h.refuse())

    assert _agent(primary, serve(queue)).run_conversation("hello")["final_response"] == "done on fallback"
    assert len(primary.requests) == 1


def test_a_content_refusal_keeps_the_run_on_its_fallback(serve, clock):
    """The own route declined the conversation itself. No reset cures that, so going back would only be
    refused again and cost the run its place in the queue: it neither leaves a wait nor returns between calls."""
    def queue(n, handler):
        clock[0] += _RESET_S
        assert not handler.hold(1.5), "left the queue for a route that refuses this conversation"
        return _todo("local_1") if n == 1 else _text("done on fallback")

    primary = serve(lambda _n, _h: _sse({"role": "assistant", "content": "I can't help with that."}, "content_filter"))
    fallback = serve(queue)

    result = _agent(primary, fallback).run_conversation("work the card")

    assert result["final_response"] == "done on fallback"
    assert (len(primary.requests), len(fallback.requests)) == (1, 2)


def test_a_primary_that_keeps_refusing_is_retried_on_a_growing_interval(serve, clock):
    """More refused returns than ``max_retries`` never end the run, and each waits longer than the last."""
    waits: list[int] = []

    def queue(n, handler):
        if n == 7:
            return _text("done on fallback")
        if n > 1:  # minutes until the next return, set when the primary was left just now
            waits.append(round((agent._primary_return_at - hermes_time.deadline_clock()) / 60))
        while not handler.hold(0.7):
            clock[0] += _RESET_S if n == 1 else 290
        return None

    def own(n, handler):
        # Without a declared reset from the second call on: an ordinary server failure.
        return handler.refuse() if n == 1 else handler.send_error(500)

    agent = _agent(serve(own), serve(queue))
    agent._api_max_retries = 1

    assert agent.run_conversation("work the card")["final_response"] == "done on fallback"
    assert waits == [10, 20, 30, 30, 30]


def test_known_reset_gates_the_return_and_a_repeat_refusal_adds_the_ladder(serve, clock):
    primary, fallback = serve(lambda _n, h: h.refuse()), serve(lambda _n, _h: _text("x"))
    agent = _agent(primary, fallback)
    assert agent._try_activate_fallback(reason=FailoverReason.rate_limit, reset_at=time.time() + 100)
    assert not primary_return.primary_return_due(agent)
    clock[0] = 101
    assert primary_return.primary_return_due(agent)

    assert primary_return._return_to_primary(agent)
    assert agent._try_activate_fallback(reason=FailoverReason.rate_limit, reset_at=time.time() + 1)
    clock[0] += 200
    assert not primary_return.primary_return_due(agent), "a refused return must wait out the ladder"
    clock[0] += 500
    assert primary_return.primary_return_due(agent)
