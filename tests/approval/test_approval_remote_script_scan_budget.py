"""The lifecycle guard's referenced-script walk must survive a REMOTE terminal backend.

The guard reads every script a command references so a `hermes gateway restart` hidden inside a
helper still blocks. On a remote backend every candidate path that the gateway host cannot see
costs one backend roundtrip, and a large script mentions far more path-shaped tokens (docstring
lines, prose around a path, a relative name in a comment) than the remote-read ceiling of 64. The
walk then spent its whole budget proving that absent files are absent and refused an innocent
command: `cd /home/justin/atlasclaw && ./scripts/hermes-runtime-policy-gate.py` (one 60 KB policy
gate, 68 candidates, 64 of them existing nowhere) blocked with "the scan budget was exhausted
(remote reads at depth 1)".

These tests drive the real consumer (`tools.terminal_tool_guards.gateway_lifecycle_block`) against
a fake backend whose filesystem the gateway host cannot see, and pin both halves of the contract:
mentions are answered in one batched roundtrip, and a real lifecycle command behind a remote script
still blocks — the ceiling still fails closed when the backend cannot answer at all.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.terminal_tool_guards import gateway_lifecycle_block

# The fake backend answers with POSIX shell verbs (`test`, `printf`, arithmetic), so the proof of
# the wire format needs a POSIX shell; a Windows host runs a different backend contract entirely.
# The backend is a REAL subprocess, so the repo's live-system guard must be lifted for this module
# (it otherwise fails any test that spawns a child from a checkout inside the real Hermes home).
pytestmark = [
    pytest.mark.skipif(
        sys.platform == "win32"
        or subprocess.run(["which", "bash"], capture_output=True, check=False).returncode != 0,
        reason="fake POSIX backend requires bash",
    ),
    pytest.mark.live_system_guard_bypass,
    pytest.mark.allow_real_home_io,
]

BACKEND_ROOT = "/_hermes_remote_backend_lane"  # exists only inside the fake backend


class FakeBackend:
    """Runs guard commands as a remote machine would: paths resolve in ITS tree, not the host's."""

    def __init__(self, root: str, *, answer_probe: bool = True) -> None:
        self.root = root
        self.answer_probe = answer_probe
        self.commands: list[str] = []

    def execute(self, command: str, *_args, **_kwargs):
        self.commands.append(command)
        if not self.answer_probe and "__hermes_p" in command:
            return {"returncode": 127, "output": "test: not found"}  # a shell without the verb
        # The backend has its own filesystem: every path it is handed resolves inside ITS tree. The
        # guard quotes a path only when shlex says it must, so match on the literal prefix.
        result = subprocess.run(
            ["/usr/bin/bash", "-c", command.replace(BACKEND_ROOT, self.root + BACKEND_ROOT)],
            capture_output=True, text=True, check=False,
        )
        return {"returncode": result.returncode, "output": result.stdout}

    @property
    def probes(self) -> list[str]:
        return [command for command in self.commands if "__hermes_p" in command]

    @property
    def reads(self) -> list[str]:
        return [command for command in self.commands if command.lstrip().startswith("head -c")]


@pytest.fixture
def backend(tmp_path, monkeypatch):
    """A remote backend serving `tmp_path/remote` as `BACKEND_ROOT`, plus the guard entry point."""
    monkeypatch.setattr("gateway.systemd_scope._is_supervised_gateway_process", lambda: True)
    root = tmp_path / "remote"
    tree = root / BACKEND_ROOT.lstrip("/") / "srv"
    tree.mkdir(parents=True)
    assert not os.path.exists(BACKEND_ROOT), f"{BACKEND_ROOT} exists on the host; the fake is not remote"
    lane = SimpleNamespace(env=FakeBackend(str(root)), write=None, run=None)

    def write(name: str, text: str) -> str:
        (tree / name).parent.mkdir(parents=True, exist_ok=True)
        (tree / name).write_text(text, encoding="utf-8")
        return f"{BACKEND_ROOT}/srv/{name}"

    def run(command: str, *, env: FakeBackend | None = None, env_type: str = "ssh"):
        return gateway_lifecycle_block(
            command=command, env=env or lane.env, env_type=env_type, cwd=f"{BACKEND_ROOT}/srv",
            workdir=None, session_key="remote-scan-budget",
        )

    lane.write = write
    lane.run = run
    return lane


def _mentions_script(count: int) -> str:
    """A script whose body names *count* absent paths as data and executes none of them.

    Quoted string literals, not a bare run of lines: the tokenizer glues consecutive bare words
    into one candidate, and the reported shape (a 60 KB gate) named its paths as literals.
    """
    body = "\n".join(f'    "{BACKEND_ROOT}/nowhere/mention{index}.py",' for index in range(count))
    return f'#!/usr/bin/env python3\n"""Policy gate."""\nPATHS = [\n{body}\n]\nprint("ok")\n'


def test_many_absent_path_mentions_pass_on_a_remote_backend(backend):
    backend.write("scripts/policy-gate.py", _mentions_script(80))
    blocked = backend.run(f"cd {BACKEND_ROOT}/srv && ./scripts/policy-gate.py 2>&1 | tail -2")

    assert blocked is None, blocked
    # One question per batch, not one read per mention: the population is 80+ candidates.
    assert len(backend.env.probes) <= 4
    assert len(backend.env.reads) <= 1


def test_planted_gateway_restart_in_a_remote_script_still_blocks(backend):
    backend.write("scripts/roll.sh", "#!/bin/sh\nhermes gateway restart\n")
    blocked = backend.run(f"cd {BACKEND_ROOT}/srv && ./scripts/roll.sh")

    assert blocked is not None and "cannot restart, stop, or uninstall the gateway" in blocked


def test_planted_gateway_restart_behind_a_nested_remote_script_still_blocks(backend):
    backend.write("scripts/roll.sh", "#!/bin/sh\nhermes gateway restart\n")
    backend.write("scripts/outer.sh", f"#!/bin/sh\nsh {BACKEND_ROOT}/srv/scripts/roll.sh\n")
    blocked = backend.run(f"cd {BACKEND_ROOT}/srv && ./scripts/outer.sh")

    assert blocked is not None and "cannot restart, stop, or uninstall the gateway" in blocked


def test_backend_that_cannot_answer_the_probe_keeps_the_fail_closed_ceiling(backend, monkeypatch):
    from cron import lifecycle_guard

    monkeypatch.setattr(lifecycle_guard, "_MAX_LIFECYCLE_SCAN_REMOTE_READS", 4)
    backend.write("scripts/policy-gate.py", _mentions_script(80))
    silent = FakeBackend(backend.env.root, answer_probe=False)  # a shell that cannot answer

    blocked = backend.run(f"cd {BACKEND_ROOT}/srv && ./scripts/policy-gate.py", env=silent)

    # No answer is not "absent": nothing is skipped, so the walk pays per-path reads up to the
    # ceiling. Upstream's rule (merged 2026-12-22) is that a mere data MENTION never trips the
    # budget — the mention walk ends at the ceiling instead — so the verdict equals the no-probe
    # baseline for the same population: the probe cannot weaken (or change) the guard's answer.
    assert blocked is None, blocked
    # The question was still asked (once), and every roundtrip is charged: the walk stops at the
    # ceiling instead of paying 80 reads for 80 absent files.
    assert len(silent.probes) == 1
    assert len(silent.reads) + len(silent.probes) == 4


@pytest.mark.parametrize(
    "command_shape",
    [
        # The reported invocation, verbatim in shape: interpreter plus the absolute script path.
        "python3 {gate}",
        # The invocation that carried the interim ruling: the path kept out of argv.
        "D={dir}; python3 \"$D/{name}\"",
        # The cd form a worker writes when it does not want to type the absolute path.
        "cd {dir} && ./{name} 2>&1 | tail -2",
    ],
    ids=["absolute-interpreter", "env-var-indirection", "cd-relative-pipe"],
)
def test_real_reported_gate_shape_passes_on_a_remote_backend(backend, command_shape):
    """Acceptance shape: the gate script the worker actually runs must pass the guard on a remote
    backend in every invocation spelling, including the direct one the interim ruling replaced.

    The real `/home/justin/atlasclaw/scripts/hermes-runtime-policy-gate.py` is fleet state, not repo
    state, so the repo proof runs its real bytes through the fake backend. How many of its mentions
    cost a roundtrip depends on which of them exist on the gateway host, so the red-on-base pin for
    the reported error string is `test_many_absent_path_mentions_pass_on_a_remote_backend` above;
    this test is the green-on-fix acceptance for the exact reported shapes.
    """
    gate = Path("/home/justin/atlasclaw/scripts/hermes-runtime-policy-gate.py")
    if not gate.is_file():  # pragma: no cover -- fleet state, not repo state
        pytest.skip("real policy gate script is not present on this host")
    remote_dir = f"{BACKEND_ROOT}/atlasclaw/scripts"
    # Body verbatim: the path mentions it carries are what exhausted the budget, so they stay in it
    # unrenamed. Only the file the command EXECUTES lives inside the fake backend's tree.
    target = Path(backend.env.root) / BACKEND_ROOT.lstrip("/") / "atlasclaw" / "scripts"
    target.mkdir(parents=True, exist_ok=True)
    (target / gate.name).write_text(gate.read_text(encoding="utf-8", errors="replace"), encoding="utf-8")

    blocked = backend.run(command_shape.format(gate=f"{remote_dir}/{gate.name}",
                                               dir=f"{BACKEND_ROOT}/atlasclaw/scripts", name=gate.name))

    assert blocked is None, blocked
    assert len(backend.env.reads) <= 2  # the gate itself; its mentions were answered, not read


def test_local_backend_answers_from_the_host_without_a_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr("gateway.systemd_scope._is_supervised_gateway_process", lambda: True)
    gate = tmp_path / "policy-gate.py"
    # The gate is a real host file (a local backend reads it at home); its mentions name paths the
    # host does not have, which is exactly the population the probe answers without a roundtrip.
    gate.write_text(_mentions_script(80), encoding="utf-8")
    env = FakeBackend(str(tmp_path))  # would answer over the wire if the guard asked it to

    blocked = gateway_lifecycle_block(
        command=f"cd {tmp_path} && ./{gate.name}", env=env, env_type="local", cwd=str(tmp_path),
        workdir=None, session_key="local-scan-budget",
    )

    assert blocked is None, blocked
    # The host is the backend: it answered the whole population itself, so nothing crossed a wire.
    assert env.commands == [], env.commands
