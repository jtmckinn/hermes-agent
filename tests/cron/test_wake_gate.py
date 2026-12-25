"""Wake-gate fixture tests (t_7e89faf3): every failure direction must WAKE, never silence."""
import json

import pytest

from cron import wake_gate


@pytest.fixture
def home(tmp_path):
    return tmp_path


JOB = {"id": "job1", "name": "watch", "wake_gate": {"mode": "ledger"}}


def test_no_block_wakes(home):
    wake, reason = wake_gate.evaluate({"id": "x"}, "same line\n", home)
    assert wake and "not configured" in reason


def test_unknown_mode_wakes(home):
    wake, _ = wake_gate.evaluate({"id": "x", "wake_gate": {"mode": "classify"}}, "l\n", home)
    assert wake


def test_empty_output_wakes(home):
    wake, _ = wake_gate.evaluate(dict(JOB), "   \n\n", home)
    assert wake


def test_new_line_wakes_then_repeat_suppresses(home):
    wake, reason = wake_gate.evaluate(dict(JOB), "DISK 91%\n", home)
    assert wake and "new" in reason
    wake_gate.record(dict(JOB), "DISK 91%\n", home)
    wake, reason = wake_gate.evaluate(dict(JOB), "DISK 91%\n", home)
    assert not wake and "repeat" in reason
    # suppressed lines are kept in the digest, not lost
    supp = wake_gate.gate_dir(home) / "job1.suppressed.log"
    assert "DISK 91%" in supp.read_text()


def test_one_new_line_in_batch_wakes_whole_tick(home):
    wake_gate.record(dict(JOB), "A\nB\n", home)
    wake, reason = wake_gate.evaluate(dict(JOB), "A\nB\nC\n", home)
    assert wake and "1 new" in reason
    # a waking tick records ALL its lines
    wake_gate.record(dict(JOB), "A\nB\nC\n", home)
    assert not wake_gate.evaluate(dict(JOB), "A\nB\nC\n", home)[0]


def test_corrupt_unreadable_ledger_wakes_loud(home):
    d = wake_gate.gate_dir(home)
    d.mkdir(parents=True)
    (d / "job1.ledger").write_bytes(b"\xff\xfe not utf8")
    wake, reason = wake_gate.evaluate(dict(JOB), "A\n", home)
    assert wake and "unreadable" in reason


def test_ledger_directory_unwritable_wakes(home, monkeypatch):
    # simulate a suppressed-log write failure on the would-be-suppress path
    wake_gate.record(dict(JOB), "A\n", home)
    real_append = wake_gate._append
    monkeypatch.setattr(wake_gate, "_append", lambda *a, **k: False)
    wake, reason = wake_gate.evaluate(dict(JOB), "A\n", home)
    assert wake and "write failed" in reason
    monkeypatch.setattr(wake_gate, "_append", real_append)


def test_state_key_mode(home):
    job = {"id": "sk", "name": "sk", "wake_gate": {"mode": "ledger", "state_key": True}}
    assert wake_gate.evaluate(job, "A\nB\n", home)[0]
    wake_gate.record(job, "A\nB\n", home)
    assert not wake_gate.evaluate(job, "A\nB\n", home)[0]
    # same lines, different whole-state arrangement is a new state -> wakes
    assert wake_gate.evaluate(job, "B\nA\n", home)[0]


def test_unsettled_delivery_never_recorded(home):
    # evaluate is read-only: without record(), a repeat still wakes
    assert wake_gate.evaluate(dict(JOB), "A\n", home)[0]
    assert wake_gate.evaluate(dict(JOB), "A\n", home)[0]


def test_ledger_cap_evicts_oldest_only(home, monkeypatch):
    monkeypatch.setattr(wake_gate, "LEDGER_CAP", 4)
    for i in range(6):
        wake_gate.record(dict(JOB), f"line{i}\n", home)
    lines = (wake_gate.gate_dir(home) / "job1.ledger").read_text().split()
    assert len(lines) <= 4
    # evicted old lines re-wake (safe direction), newest stays suppressed
    assert wake_gate.evaluate(dict(JOB), "line0\n", home)[0]
    assert not wake_gate.evaluate(dict(JOB), "line5\n", home)[0]
