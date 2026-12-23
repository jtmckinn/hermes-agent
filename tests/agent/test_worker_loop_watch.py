"""Tests for the kanban worker identical-target loop watch (t_6529b244 Gap 2).

The watch is the cross-turn complement to the per-turn guardrail: heartbeats prove a
worker is busy, `loop_suspect` names the repeated target when busy work is not
progress (run1754's four-hour receipt re-scan while every liveness check passed).
"""

from __future__ import annotations

import pytest

import tools.kanban_tools as kt
from agent import worker_loop_watch as wlw


@pytest.fixture(autouse=True)
def _clean_state():
    wlw.reset_state()
    yield
    wlw.reset_state()


@pytest.fixture
def worker_env(monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_watch")
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", "7")


@pytest.fixture
def notes(monkeypatch):
    captured: list[tuple] = []
    monkeypatch.setattr(
        kt, "note_worker_loop_suspect_from_env",
        lambda tool, preview, streak, digest: captured.append((tool, preview, streak, digest)) or True,
    )
    return captured


def test_non_kanban_session_is_inert(worker_env, notes, monkeypatch):
    monkeypatch.delenv("HERMES_KANBAN_TASK")
    for _ in range(50):
        wlw.observe_worker_tool_call("terminal", {"command": "ls"})
    assert notes == []


def test_fires_once_at_threshold_and_not_before_or_just_after(worker_env, notes):
    for _ in range(wlw.LOOP_SUSPECT_STREAK_THRESHOLD - 1):
        wlw.observe_worker_tool_call("terminal", {"command": "grep -r announce output/"})
    assert notes == []
    wlw.observe_worker_tool_call("terminal", {"command": "grep -r announce output/"})
    assert len(notes) == 1
    tool, preview, streak, digest = notes[0]
    assert tool == "terminal"
    assert streak == wlw.LOOP_SUSPECT_STREAK_THRESHOLD
    assert "grep" in preview
    for _ in range(3):
        wlw.observe_worker_tool_call("terminal", {"command": "grep -r announce output/"})
    assert len(notes) == 1  # below the re-fire cadence: no spam


def test_refires_on_the_ladder_for_a_long_loop(worker_env, notes):
    total = wlw.LOOP_SUSPECT_STREAK_THRESHOLD + wlw.LOOP_SUSPECT_REFIRE_EVERY
    for _ in range(total):
        wlw.observe_worker_tool_call("read_file", {"path": "/x/receipt.json"})
    assert [n[2] for n in notes] == [
        wlw.LOOP_SUSPECT_STREAK_THRESHOLD,
        wlw.LOOP_SUSPECT_STREAK_THRESHOLD + wlw.LOOP_SUSPECT_REFIRE_EVERY,
    ]


def test_different_target_resets_the_streak(worker_env, notes):
    for _ in range(wlw.LOOP_SUSPECT_STREAK_THRESHOLD - 1):
        wlw.observe_worker_tool_call("read_file", {"path": "/a"})
    wlw.observe_worker_tool_call("read_file", {"path": "/b"})  # real work: different file
    assert notes == []
    for _ in range(wlw.LOOP_SUSPECT_STREAK_THRESHOLD - 1):
        wlw.observe_worker_tool_call("read_file", {"path": "/a"})
    assert notes == []  # 7 + 7 split by a different target never reaches 8 consecutive
    wlw.observe_worker_tool_call("read_file", {"path": "/a"})
    assert len(notes) == 1


def test_arg_insensitivity_of_canonical_form(worker_env, notes):
    # Key order must not mask the same target (canonicalization is the whole identity).
    for _ in range(4):
        wlw.observe_worker_tool_call("search_files", {"pattern": "x", "path": "."})
        wlw.observe_worker_tool_call("search_files", {"path": ".", "pattern": "x"})
    assert len(notes) == 1
    assert notes[0][2] >= wlw.LOOP_SUSPECT_STREAK_THRESHOLD


def test_pollers_are_exempt(worker_env, notes):
    # An unchanged poll IS progress (same exemption as the stall guard).
    for _ in range(40):
        wlw.observe_worker_tool_call("process_manage", {"action": "poll", "session_id": "p1"})
        wlw.observe_worker_tool_call("some_mcp_get_result", {"id": "1"})
    assert notes == []


def test_note_failure_never_raises(worker_env, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("board is locked")

    monkeypatch.setattr(kt, "note_worker_loop_suspect_from_env", boom)
    for _ in range(wlw.LOOP_SUSPECT_STREAK_THRESHOLD + 2):
        wlw.observe_worker_tool_call("terminal", {"command": "ls"})  # must not raise
