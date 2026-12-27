"""Job-membership self-report (t_5a7c7277): a refusal to join our own kill-on-close job must be
visible without debug logging, on every Windows boot, in the file an operator greps.

Windows lets a process belong to ONE job object. A gateway launched inside a launcher's
kill-on-close job (the Desktop autostart task, a ``.cmd`` recover chain) is REFUSED the
self-attach, keeps living in the launcher's job, and is killed by the kernel when that job's
handle closes — no exit path, no WER event, indistinguishable from SIGKILL in the ledger.
The refusal was logged at ``debug``, a level off on the peer host, so the one line that would
prove or disprove the mechanism was invisible (4 unclean peer-gateway deaths in 14 h).

Owner ruling (platform engineer, 2026-12-27): the boot keeps running inside the foreign job
(log-and-continue) and the refusal logs ONE WARNING line, abnormal-case-only, naming the
launcher context; the gateway boot additionally logs one WARNING to gateway.log — the file
operators actually read there — because ``hermes_cli.*`` records are filtered out of it.

These tests fake the Windows internals so the contract is provable on any platform; the live
Windows suites (test_breakaway_denied_spawn_windows_live, test_owned_child_job_windows_live)
cover the real job objects.
"""

from __future__ import annotations

import ctypes
import logging
import os
import sys
import types

import pytest

from hermes_cli import process_identity


@pytest.fixture()
def windows_process(monkeypatch):
    """Pretend to be a fresh Windows boot: module globals rebound, no job attached yet."""
    monkeypatch.setattr(process_identity, "_IS_WINDOWS", True)
    monkeypatch.setattr(process_identity, "_JOB_HANDLE", None)
    yield


def _fake_kernel32(monkeypatch, *, assign_ok: bool):
    """Replace ctypes.WinDLL so ``kernel32`` is a stub with declared-attribute plumbing."""
    # Instance-attribute plain functions: attach_self_* sets .restype/.argtypes on each,
    # which a bound method (no __dict__) would reject.
    kernel32 = types.SimpleNamespace()
    kernel32.GetCurrentProcess = lambda: -1  # pseudo-handle
    kernel32.CloseHandle = lambda handle: 1

    def assign(job, process):
        if not assign_ok:
            return 0
        return 1

    kernel32.AssignProcessToJobObject = assign
    if not assign_ok:
        # set_last_error/get_last_error are Windows-only; stub the reader the refusal
        # branch prints so the winerror is deterministic on any platform.
        monkeypatch.setattr(ctypes, "get_last_error", lambda: 5, raising=False)

    def fake_windll(name, use_last_error=False):
        assert name == "kernel32"
        return kernel32

    # WinDLL only exists on Windows; raising=False lets these tests run on any platform.
    monkeypatch.setattr(ctypes, "WinDLL", fake_windll, raising=False)
    monkeypatch.setattr("hermes_cli.update_lock.new_kill_on_close_job",
                        lambda limit_flags: 1234)
    return kernel32


def _warnings(caplog):
    return [r for r in caplog.records if r.levelno >= logging.WARNING]


class TestSelfAttachRefusalIsVisible:
    def test_refusal_logs_warning_naming_parent_context(self, windows_process, monkeypatch, caplog):
        _fake_kernel32(monkeypatch, assign_ok=False)
        with caplog.at_level(logging.DEBUG, logger="hermes_cli.process_identity"):
            assert process_identity.attach_self_to_kill_on_close_job() is False
        warn = _warnings(caplog)
        assert len(warn) == 1, f"expected exactly one WARNING, got {warn}"
        msg = warn[0].getMessage()
        assert "self-attach refused" in msg
        # winerror is printed so the refusal reason is on the record...
        assert "winerror 5" in msg
        # ...and the launcher context names WHO holds the job (task/parent discovery, best effort).
        assert f"parent pid={os.getppid()}" in msg
        # The consequence must be stated, not just the API failure.
        assert "launcher" in msg and "kill" in msg.lower()

    def test_success_stays_quiet_above_debug(self, windows_process, monkeypatch, caplog):
        _fake_kernel32(monkeypatch, assign_ok=True)
        with caplog.at_level(logging.DEBUG, logger="hermes_cli.process_identity"):
            assert process_identity.attach_self_to_kill_on_close_job() is True
        assert process_identity._JOB_HANDLE == 1234
        # Abnormal-case-only ruling: a normal boot emits no INFO-or-louder line.
        loud = [r for r in caplog.records if r.levelno >= logging.INFO
                and r.name == "hermes_cli.process_identity"]
        assert loud == []

    def test_unexpected_attach_failure_is_not_silent(self, windows_process, monkeypatch, caplog):
        def boom(*args, **kwargs):
            raise OSError("kernel32 unavailable")

        monkeypatch.setattr(ctypes, "WinDLL", boom, raising=False)
        with caplog.at_level(logging.DEBUG, logger="hermes_cli.process_identity"):
            assert process_identity.attach_self_to_kill_on_close_job() is False
        assert _warnings(caplog), "exception-path attach failure must not stay at debug"


class TestOwnedChildBindRefusalIsVisible:
    def test_unbound_owned_child_warns(self, monkeypatch, caplog):
        def refuse(job, proc):
            raise OSError(5, "Access is denied")

        monkeypatch.setattr("hermes_cli.update_lock.assign_to_job", refuse)
        monkeypatch.setattr("hermes_cli.update_lock.resume_suspended_child", lambda proc: None)
        monkeypatch.setattr("hermes_cli.update_lock.new_kill_on_close_job",
                            lambda limit_flags: 1234)
        proc = types.SimpleNamespace(pid=4321)
        with caplog.at_level(logging.DEBUG, logger="hermes_cli.process_identity"):
            process_identity._bind_owned_child(proc)
        warn = _warnings(caplog)
        assert warn, "a refused owned-child bind (child may outlive its owner) must not stay at debug"
        assert "4321" in warn[0].getMessage()


class TestGatewayBootSelfReportsInGatewayLog:
    """gateway.log carries only ``gateway``-component record names, so the gateway boot logs
    its OWN refusal line there; hermes_cli's warning alone would never appear in it."""

    def _call(self, monkeypatch, *, attached: bool, platform: str):
        import gateway.run as gateway_run

        monkeypatch.setattr("hermes_cli.process_identity.attach_self_to_kill_on_close_job",
                            lambda: attached)
        monkeypatch.setattr(sys, "platform", platform, raising=False)
        with caplog_at("gateway.run"):
            gateway_run._attach_kill_on_close_job_or_warn()

    def test_refusal_on_windows_logs_one_gateway_warning(self, monkeypatch, caplog):
        caplog.set_level(logging.WARNING)
        self._call(monkeypatch, attached=False, platform="win32")
        warn = [r for r in caplog.records
                if r.levelno >= logging.WARNING and r.name == "gateway.run"]
        assert len(warn) == 1, f"boot must emit exactly one line naming the branch, got {warn}"
        assert "job object" in warn[0].getMessage()

    def test_attached_boot_stays_quiet(self, monkeypatch, caplog):
        caplog.set_level(logging.WARNING)
        self._call(monkeypatch, attached=True, platform="win32")
        assert [r for r in caplog.records if r.name == "gateway.run"] == []

    def test_posix_early_return_does_not_warn(self, monkeypatch, caplog):
        caplog.set_level(logging.WARNING)
        # attach_self_to_kill_on_close_job() also returns False on POSIX (no job objects);
        # that is the normal branch there, not a refusal.
        self._call(monkeypatch, attached=False, platform="linux")
        assert [r for r in caplog.records if r.name == "gateway.run"] == []


class _caplog_at:
    """caplog is a fixture; keep the level pinned for the duration of the helper call."""

    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self._logger = logging.getLogger(self.name)
        self._saved = self._logger.level
        self._logger.setLevel(logging.DEBUG)
        return self

    def __exit__(self, *exc):
        self._logger.setLevel(self._saved)
        return False


caplog_at = _caplog_at
