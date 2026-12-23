"""A compression pin the window screen rejects summarizes on the session's own route.

The screen keeps a summary off a route that is not proven to hold it. It raised instead of rerouting,
so a small pin dropped the compacted turns for a deterministic placeholder while a 429 on the same pin
fell back to the main model. Real ``ContextCompressor`` -> real ``call_llm`` -> loopback server.
"""

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent import conversation_compression as cc
from agent.context_compressor import ContextCompressor

TURNS = [{"role": "user", "content": "please refactor module foo " * 5},
         {"role": "assistant", "content": "done refactoring foo " * 5}]
WINDOW = 1_000_000


@pytest.fixture
def wire():
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("content-length") or 0)) or b"{}")
            if self.path.endswith("/chat/completions"):  # not the window probes
                seen.append(body.get("model"))
            text = "## Goal\nrefactor foo " + "x " * 40
            if body.get("stream"):
                chunk = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": body.get("model")}
                raw = "".join(f"data: {json.dumps(c)}\n\n" for c in (
                    dict(chunk, choices=[{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}]),
                    dict(chunk, choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}]))).encode() + b"data: [DONE]\n\n"
                ctype = "text/event-stream"
            else:
                raw = json.dumps({
                    "id": "c", "object": "chat.completion", "created": 0, "model": body.get("model"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10}}).encode()
                ctype = "application/json"
            self.send_response(200)
            self.send_header("content-type", ctype)
            self.send_header("content-length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield SimpleNamespace(url=f"http://127.0.0.1:{server.server_port}/v1", seen=seen)
    server.shutdown()
    server.server_close()


def _compressor(url, pin_window):
    pin = {"provider": "custom", "base_url": url, "api_key": "aux-test-key", "model": "pinned-aux"}
    if pin_window:
        pin["context_length"] = pin_window
    Path(os.environ["HERMES_HOME"], "config.yaml").write_text(
        json.dumps({"auxiliary": {"compression": pin}}), encoding="utf-8")
    compressor = ContextCompressor(model="main-model", provider="custom", base_url=url, api_key="main-test-key",
                                   quiet_mode=True)
    compressor.context_length = WINDOW
    return compressor


@pytest.mark.parametrize("pin_window, served_by", [
    (262_144, "main-model"),  # too small: the 2026-12-23 llmops loss
    (None, "main-model"),     # unproven window
    (WINDOW, "pinned-aux"),   # large enough: the pin is honoured
])
def test_rejected_pin_summarizes_on_the_main_route(wire, caplog, pin_window, served_by):
    summary = _compressor(wire.url, pin_window)._generate_summary(TURNS)

    assert summary and "refactor foo" in summary
    assert wire.seen == [served_by]
    assert ("session's main route instead" in caplog.text) is (served_by == "main-model")


@pytest.mark.parametrize("entry_window, offered", [(WINDOW, True), (262_144, False), (None, False)])
def test_stall_retry_offers_only_a_chain_entry_proven_to_hold_the_session(monkeypatch, entry_window, offered):
    """The turn's runtime snapshot carries no window, so the agent's own has to reach the screen.
    The capacity screen applies to local mains only."""
    monkeypatch.setattr("agent.auxiliary_client._compression_capacity_equivalence_applies", lambda: True)
    entry = {"provider": "custom", "model": "backup", "base_url": "http://backup/v1"}
    if entry_window:
        entry["context_length"] = entry_window
    monkeypatch.setattr("agent.auxiliary_client._get_auxiliary_task_config",
                        lambda task: {"fallback_chain": [entry]} if task == "compression" else {})
    tried = []
    monkeypatch.setattr(cc, "_run_pinned_compression_retry", lambda route, **kw: tried.append(route["model"]))

    cc._retry_compression_on_fallback_chain(
        worker=lambda fence: ([], ""), messages=[], system_prompt_fallback=None, idle_timeout_seconds=1,
        total_ceiling_seconds=1, precommit_deadline_monotonic=0,
        telemetry_agent=SimpleNamespace(context_compressor=SimpleNamespace(context_length=WINDOW)))

    assert tried == (["backup"] if offered else [])
