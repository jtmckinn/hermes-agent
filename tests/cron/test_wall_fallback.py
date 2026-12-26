"""Cron agent legs continue once on the profile's local lane behind a provider usage wall
(t_a41f11dc defect 2; doctrine Justin 2026-12-07: a cloud wall means keep running on the local
route, never wait for the reset; pins run, wall, report).

Production shape reproduced (operator job 077c1c5aed85, 2026-12-10 07:30): the agent leg died
mid-run on ``RuntimeError: HTTP 429: Incomplete upstream response ... You've hit your weekly
limit ...`` and the whole cron leg was recorded failed — the card it existed to close rotted
18 h. The seam: ``cron/wall_fallback.wall_fallback_kwargs`` decides (shared classifier verdict,
loopback-local primary excluded, unambiguous loopback lane only, ``cron.local_wall_fallback``
kill switch, cancel-aware); ``cron.scheduler.run_job`` retries the leg ONCE on the resolved
lane and delivers the switch notice with the job output. The configured pin is never mutated.
"""

from unittest.mock import patch

import pytest

from cron import scheduler
from cron.wall_fallback import (
    is_loopback_base_url, resolve_local_lane, wall_fallback_kwargs,
)
from tests.cron.test_cron_pinned_job_fallback import _run_owned_job

WALL_TEXT = (
    "HTTP 429: Incomplete upstream response (first upstream attempt: status 429, capture "
    "incomplete, native retries denied: 0, upstream said: This request would exceed your "
    "account's rate limit. Please try again later.): You've hit your weekly limit · resets "
    "Dec 14, 11am (America/Detroit) (request_id=req_011Cht3pEpkTRY73nKy4j9Gu)"
)

_CONFIG = (
    "model:\n"
    "  default: claude-sonnet-5\n"
    "  provider: anthropic\n"
    "cron:\n"
    "  preflight: false\n"
    "providers:\n"
    "  anthropic:\n"
    "    api_key: k\n"
    "  custom:served-local-orca:\n"
    "    base_url: http://127.0.0.1:8091/v1\n"
    "    model: orca-qfn-electro\n"
    "    api_mode: chat_completions\n"
    "    api_key: local\n"
)


def _cloud_runtime():
    return {"api_key": "k", "base_url": "https://api.anthropic.invalid/v1",
            "provider": "anthropic", "requested_provider": "anthropic",
            "api_mode": "chat_completions"}


def _lane_runtime():
    return {"api_key": "local", "base_url": "http://127.0.0.1:8091/v1",
            "provider": "custom", "requested_provider": "custom:served-local-orca",
            "api_mode": "chat_completions"}


def _resolve(**kwargs):
    if kwargs.get("requested") == "custom:served-local-orca":
        return _lane_runtime()
    return _cloud_runtime()


# ---------------------------------------------------------------- pure decision fixtures

def test_production_wall_text_continues_on_the_loopback_lane(tmp_path):
    """The 2026-12-10 failure verbatim, an operator-shaped config, a non-local primary."""
    cfg = {"providers": {"custom:served-local-orca": {
        "base_url": "http://127.0.0.1:8091/v1", "model": "orca-qfn-electro"}}}
    with patch("hermes_cli.runtime_provider.resolve_runtime_provider", side_effect=_resolve):
        fb = wall_fallback_kwargs(RuntimeError(WALL_TEXT), job={}, cfg=cfg,
                                  runtime=_cloud_runtime(), model="claude-sonnet-5")
    assert fb is not None
    assert fb["model"] == "orca-qfn-electro"
    assert fb["runtime"]["base_url"] == "http://127.0.0.1:8091/v1"
    assert "Cron wall-fallback" in fb["notice"]
    assert "orca-qfn-electro" in fb["notice"]
    assert "anthropic/claude-sonnet-5 -> " in fb["audit"]


def test_non_wall_failure_never_swaps_the_route():
    cfg = {"providers": {"custom:served-local-orca": {
        "base_url": "http://127.0.0.1:8091/v1", "model": "orca-qfn-electro"}}}
    for exc in (ValueError("boom"), RuntimeError("HTTP 401: bad key"),
                RuntimeError("Traceback...NameError")):
        assert wall_fallback_kwargs(exc, job={}, cfg=cfg, runtime=_cloud_runtime(),
                                    model="claude-sonnet-5") is None, exc


def test_wall_on_the_local_engine_is_an_engine_incident_not_a_wall_fallback():
    """A loopback primary (fleet default orca-qfn-electro homes) must not re-run onto itself."""
    cfg = {"providers": {"custom:served-local-orca": {
        "base_url": "http://127.0.0.1:8091/v1", "model": "orca-qfn-electro"}}}
    local = _lane_runtime() | {"provider": "custom:served-local-orca"}
    assert wall_fallback_kwargs(RuntimeError(WALL_TEXT), job={}, cfg=cfg,
                                runtime=local, model="orca-qfn-electro") is None


def test_kill_switch_disables_the_seam():
    cfg = {"cron": {"local_wall_fallback": False},
           "providers": {"custom:served-local-orca": {
               "base_url": "http://127.0.0.1:8091/v1", "model": "orca-qfn-electro"}}}
    with patch("hermes_cli.runtime_provider.resolve_runtime_provider", side_effect=_resolve):
        assert wall_fallback_kwargs(RuntimeError(WALL_TEXT), job={}, cfg=cfg,
                                    runtime=_cloud_runtime(), model="m") is None


def test_cancelled_fire_does_not_start_a_retry_leg():
    cfg = {"providers": {"custom:served-local-orca": {
        "base_url": "http://127.0.0.1:8091/v1", "model": "orca-qfn-electro"}}}

    class _Cancelled:
        @staticmethod
        def is_set():
            return True

    with patch("hermes_cli.runtime_provider.resolve_runtime_provider", side_effect=_resolve):
        assert wall_fallback_kwargs(RuntimeError(WALL_TEXT), job={}, cfg=cfg,
                                    runtime=_cloud_runtime(), model="m",
                                    cancel_event=_Cancelled()) is None


def test_ambiguous_loopback_lanes_disable_the_guess():
    cfg = {"providers": {
        "custom:engine-a": {"base_url": "http://127.0.0.1:8081/v1", "model": "a"},
        "custom:engine-b": {"base_url": "http://127.0.0.1:8082/v1", "model": "b"}}}
    assert resolve_local_lane(cfg) is None
    # a single loopback lane needs no name marker
    assert resolve_local_lane({"providers": {"custom:only": {
        "base_url": "http://127.0.0.1:8081/v1", "model": "a"}}})["model"] == "a"
    # two marker lanes are still ambiguous
    assert resolve_local_lane({"providers": {
        "custom:served-local-a": {"base_url": "http://127.0.0.1:8081/v1", "model": "a"},
        "custom:served-local-b": {"base_url": "http://127.0.0.1:8082/v1", "model": "b"}}}) is None


def test_unresolvable_lane_records_the_wall_instead_of_inventing_a_route():
    cfg = {"providers": {"custom:served-local-orca": {
        "base_url": "http://127.0.0.1:8091/v1", "model": "orca-qfn-electro"}}}
    with patch("hermes_cli.runtime_provider.resolve_runtime_provider",
               side_effect=RuntimeError("lane credentials missing")):
        assert wall_fallback_kwargs(RuntimeError(WALL_TEXT), job={}, cfg=cfg,
                                    runtime=_cloud_runtime(), model="m") is None


def test_loopback_detection_bounds():
    assert is_loopback_base_url("http://127.0.0.1:8091/v1")
    assert is_loopback_base_url("http://localhost:8080/v1")
    assert is_loopback_base_url("http://127.5.6.7/v1")
    assert not is_loopback_base_url("https://api.anthropic.com/v1")
    assert not is_loopback_base_url("http://100.64.0.10:3153/mcp")  # tailscale is not loopback
    assert not is_loopback_base_url("")


# ---------------------------------------------------------------- real run_job seam

def _drive(tmp_path, results):
    """Drive run_job where the FIRST agent turn fails with results[0] and the second (if built)
    returns results[1]. Returns (success, final, error, [AIAgent kwargs per construction])."""
    (tmp_path / "config.yaml").write_text(_CONFIG, encoding="utf-8")
    from unittest.mock import MagicMock
    agents = []
    for outcome in results:
        agent = MagicMock(name=f"cron-agent-{len(agents)}")
        agent.run_conversation.return_value = dict(outcome)
        agents.append(agent)

    built = []

    def agent_cls(*args, **kwargs):
        built.append(kwargs)
        return agents[len(built) - 1]

    with patch("cron.scheduler._hermes_home", tmp_path), \
         patch("cron.scheduler._get_hermes_home", return_value=tmp_path), \
         patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
         patch("hermes_cli.env_loader.load_hermes_dotenv"), \
         patch("hermes_cli.env_loader.reset_secret_source_cache"), \
         patch("hermes_cli.runtime_provider.resolve_runtime_provider", side_effect=_resolve), \
         patch("tools.mcp.manager.discover_mcp_tools", return_value=[]), \
         patch("run_agent.AIAgent", side_effect=agent_cls):
        success, _output, final, error = _run_owned_job(
            {"id": "wall-job", "name": "wall job", "prompt": "hi", "model": None,
             "provider": None, "base_url": None}, tmp_path)
    return success, final, error, built


def test_wall_midrun_continues_once_on_the_local_lane_and_books_ok(tmp_path):
    success, final, error, built = _drive(tmp_path, [
        {"failed": True, "completed": False, "error": WALL_TEXT},
        {"final_response": "verdict from the local lane"},
    ])
    assert (success, error) == (True, None)
    assert len(built) == 2
    assert built[0]["base_url"] == "https://api.anthropic.invalid/v1"  # the pin got its attempt
    assert built[1]["base_url"] == "http://127.0.0.1:8091/v1"
    assert built[1]["model"] == "orca-qfn-electro"
    assert "Cron wall-fallback" in final
    assert final.rstrip().endswith("verdict from the local lane")


def test_non_wall_agent_failure_does_not_build_a_second_agent(tmp_path):
    success, _final, error, built = _drive(tmp_path, [
        {"failed": True, "completed": False, "error": "HTTP 401: key rejected"},
    ])
    assert success is False
    assert "401" in error
    assert len(built) == 1


def test_wall_on_the_lane_itself_fails_the_fire_without_looping(tmp_path):
    """The retry leg walls too: exactly one retry, the job records the failure, no 3rd agent."""
    success, _final, error, built = _drive(tmp_path, [
        {"failed": True, "completed": False, "error": WALL_TEXT},
        {"failed": True, "completed": False, "error": WALL_TEXT + " (again on the lane)"},
    ])
    assert success is False
    assert len(built) == 2
    assert "again on the lane" in error


def test_silence_and_failure_marker_keep_their_contract(tmp_path):
    """A [SILENT] verdict after the retry must not gain a notice prefix (#74349 contract)."""
    success, final, _error, built = _drive(tmp_path, [
        {"failed": True, "completed": False, "error": WALL_TEXT},
        {"final_response": "[SILENT]"},
    ])
    assert success is True and len(built) == 2
    assert final.strip() == "[SILENT]"
