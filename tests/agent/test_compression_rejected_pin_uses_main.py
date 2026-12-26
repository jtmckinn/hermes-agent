"""A compression pin PROVEN too small summarizes on the session's own route; any other pin is used.

The screen keeps a summary off a route known not to hold it. It raised instead of rerouting,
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
    state = SimpleNamespace(served_window=None, overflow_model=None)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):  # /v1/models, as vLLM answers it; no window unless the test serves one
            if state.served_window is None or not self.path.endswith("/v1/models"):
                self.send_error(404)
                return
            raw = json.dumps({"object": "list", "data": [
                {"id": name, "object": "model", "max_model_len": state.served_window}
                for name in ("pinned-aux", "main-model")]}).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("content-length") or 0)) or b"{}")
            if self.path.endswith("/chat/completions"):  # not the window probes
                seen.append(body.get("model"))
                if body.get("model") == state.overflow_model:
                    raw = json.dumps({"error": {
                        "message": "This model's maximum context length is 8192 tokens.",
                        "type": "invalid_request_error", "code": "context_length_exceeded"}}).encode()
                    self.send_response(400)
                    self.send_header("content-type", "application/json")
                    self.send_header("content-length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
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
    state.url, state.seen = f"http://127.0.0.1:{server.server_port}/v1", seen
    yield state
    server.shutdown()
    server.server_close()


def _compressor(url, pin_window, provider_window=None):
    pin = {"provider": "custom", "base_url": url, "api_key": "aux-test-key", "model": "pinned-aux"}
    if pin_window:
        pin["context_length"] = pin_window
    config = {"auxiliary": {"compression": pin}}
    if provider_window:
        config["providers"] = {"relay": {"base_url": url, "api_key": "aux-test-key",
                                         "models": {"pinned-aux": {"context_length": provider_window}}}}
    Path(os.environ["HERMES_HOME"], "config.yaml").write_text(json.dumps(config), encoding="utf-8")
    compressor = ContextCompressor(model="main-model", provider="custom", base_url=url, api_key="main-test-key",
                                   quiet_mode=True)
    compressor.context_length = WINDOW
    return compressor


@pytest.mark.parametrize("pin_window, served_by", [
    (262_144, "main-model"),  # too small: the 2026-12-23 llmops loss
    (None, "pinned-aux"),     # unmeasurable: the operator named this model, so it is used
    (WINDOW, "pinned-aux"),   # large enough: the pin is honoured
])
def test_rejected_pin_summarizes_on_the_main_route(wire, caplog, pin_window, served_by):
    summary = _compressor(wire.url, pin_window)._generate_summary(TURNS)

    assert summary and "refactor foo" in summary
    assert wire.seen == [served_by]
    assert ("session's main route instead" in caplog.text) is (served_by == "main-model")


def test_an_unmeasurable_pin_is_used_with_a_warning_naming_the_key(wire, caplog, monkeypatch):
    monkeypatch.setattr("agent.auxiliary_client._UNPROVEN_SUMMARY_PINS", set())  # said once per process
    assert _compressor(wire.url, None)._generate_summary(TURNS)

    assert wire.seen == ["pinned-aux"]
    assert "auxiliary.compression.context_length" in caplog.text


@pytest.mark.parametrize("served, provider_entry, served_by", [
    (262_144, None, "main-model"),  # the endpoint itself says the pin is too small
    (WINDOW, None, "pinned-aux"),
    (None, 262_144, "main-model"),  # declared on the provider entry instead of the pin
    (None, WINDOW, "pinned-aux"),
])
def test_an_undeclared_pin_is_measured_before_it_is_trusted(wire, caplog, served, provider_entry, served_by):
    wire.served_window = served
    summary = _compressor(wire.url, None, provider_entry)._generate_summary(TURNS)

    assert summary and "refactor foo" in summary
    assert wire.seen == [served_by]
    assert "context window is unknown" not in caplog.text


def test_a_trusted_pin_that_overflows_still_gets_a_real_summary_from_the_main_model(wire):
    """The cost of trusting an unmeasurable pin is one failed call, never the dropped turns."""
    wire.overflow_model = "pinned-aux"
    summary = _compressor(wire.url, None)._generate_summary(TURNS)

    assert summary and "refactor foo" in summary
    assert wire.seen[0] == "pinned-aux" and wire.seen[-1] == "main-model"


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
