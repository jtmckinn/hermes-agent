"""A kanban worker spawned for profile B must not inherit the DISPATCHER's credentials.

``_default_spawn`` gated the credential scrub on ``is_multiplex_active()``, so on a single-profile
host — the common Kanban deployment — B's worker env was byte-identical to the dispatcher's: its
``OPENAI_API_KEY`` and anything systemd injected crossed straight into another profile's worker.
The authority test is "does this worker act for a ROUTED home", exactly as ``served_profile_child_env``
decides it. The secret scope bound around the env build is what supplies B's OWN values for the
dispatcher's declared ``terminal.env_passthrough`` names.
"""
import os
from pathlib import Path

import pytest

from hermes_cli import kanban_db_dispatch
from hermes_cli.kanban_db import Task
from terminal_backends.terminal_scope import get_terminal_scope


class _StopSpawn(Exception):
    """Abort ``_default_spawn`` after the env is built so no worker process is created."""


def _isolate_spawn(monkeypatch) -> None:
    """Keep the spawn-env builder off host facts these credential-scoping assertions don't own.

    Two ambient host details reach ``_default_spawn`` and decide nothing about whose credentials
    a worker gets:

    * The install-bin resolver first asks whether the checkout is a sealed payload by probing
      ``manifest.json`` BESIDE the checkout. On a default install (``install.sh`` puts the repo
      at ``$HERMES_HOME/hermes-agent``) that probe reads inside the REAL home, which the suite's
      HomeIOGuard refuses by design. Stubbing the resolver to ``None`` is "no managed install
      found" — the same isolation tests/tools/test_persist_on_release.py and
      tests/tools/test_worker_terminal_fence.py apply for the same documented reason.
    * The secret scrub's PYTHONPATH pass asks the same question a second time, one layer down:
      ``_get_hermes_site_packages`` → ``_validated_runtime_venv`` → ``pm.environments.payload_venv``
      reads ``<repo>/../manifest.json`` to decide whether the tree ships its own venv. Same probe,
      same refusal (its ``except`` covers ``RuntimeError``/``OSError``, not the guard's
      ``AssertionError``). ``None`` is that function's honest answer for a plain checkout — no PM
      runtime facts, no payload manifest, and a ``.venv`` that is not the legacy ``<repo>/venv``
      layout — so pinning it removes the read, never the behaviour under test.
    * ``INVOCATION_ID`` is what tells a spawn it is a child of a managed systemd gateway. A
      fixture worker is not one, so without it the restart-safe wrap resolves to the
      ``in_process`` no-op instead of whatever scope the dispatching host happens to run in.
    """
    from terminal_backends import local as local_env, local_pythonpath

    monkeypatch.setattr(local_env, "_resolve_hermes_bin_dir", lambda: None)
    monkeypatch.setattr(local_pythonpath, "_validated_runtime_venv", lambda env: None)
    monkeypatch.delenv("INVOCATION_ID", raising=False)


def _claimed_task(task_id: str = "t1", assignee: str = "b") -> "Task":
    """A task exactly as ``claim_task`` leaves it, which is the only shape a spawn ever sees.

    ``current_run_id`` is not decoration: the claim mints the run row and pins it on the task
    before any spawn, and the run guard in ``_restart_safe_worker_argv`` refuses to scope a
    worker it cannot attribute to a run whenever the host is under systemd. A fixture Task that
    omits it is not a claimed task, and the guard rightly refuses it.
    """
    from hermes_cli.kanban_db import Task

    return Task(
        id=task_id, title="t", body=None, assignee=assignee, status="claimed", priority=0,
        created_by=None, created_at=0, started_at=None, completed_at=None,
        workspace_kind="dir", workspace_path=None, claim_lock="dispatcher-1:1",
        claim_expires=None, tenant=None, current_run_id=1)


@pytest.fixture
def profile_b(tmp_path, monkeypatch):
    """A fake HOME so ``profiles/`` never resolves to the live install (see hermes-agent-dev)."""
    _isolate_spawn(monkeypatch)
    launch = tmp_path / "fakehome" / ".hermes"
    served = launch / "profiles" / "b"
    served.mkdir(parents=True)
    (served / "config.yaml").write_text(
        "terminal:\n  backend: docker\n  docker_image: b-image\n  home_mode: profile\n",
        encoding="utf-8")
    monkeypatch.setenv("HOME", str(tmp_path / "fakehome"))
    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.setenv("TERMINAL_ENV", "local")  # ambient launch-profile policy
    monkeypatch.setenv("TERMINAL_DOCKER_IMAGE", "launch-image")
    return served


def test_worker_profile_scope_installs_the_assigned_profiles_terminal_policy(profile_b):
    """The toolset-resolution seam reads config under B's own policy."""
    with kanban_db_dispatch._worker_profile_scope(str(profile_b)):
        scope = get_terminal_scope() or {}
    assert scope.get("TERMINAL_ENV") == "docker"
    assert scope.get("TERMINAL_DOCKER_IMAGE") == "b-image", (
        f"worker inherited the launch profile's terminal policy: {scope}")


def _spawn_env_for_profile_b(monkeypatch, tmp_path):
    """Run ``_default_spawn`` far enough to capture the worker env, never spawning anything."""
    from gateway import systemd_scope

    _isolate_spawn(monkeypatch)
    captured: list[dict] = []

    def _capture(env):
        captured.append(dict(env))
        raise _StopSpawn

    monkeypatch.setattr(systemd_scope, "systemd_user_bus_env", _capture)

    with pytest.raises(_StopSpawn):
        kanban_db_dispatch._default_spawn(_claimed_task(), str(tmp_path / "ws"))
    assert captured, "_default_spawn never built a worker env"
    return captured[0]


def test_worker_for_another_profile_never_inherits_the_dispatchers_credentials(
        profile_b, tmp_path, monkeypatch):
    """Single-profile host (multiplex OFF) — the case the gateway-wide flag left unprotected."""
    monkeypatch.setenv("OPENAI_API_KEY", "dispatcher-launch-key")
    env = _spawn_env_for_profile_b(monkeypatch, tmp_path)
    assert "OPENAI_API_KEY" not in env, (
        "B's worker inherited the dispatcher's provider credential")


def test_launch_profiles_own_worker_keeps_its_credentials(tmp_path, monkeypatch):
    """Control: a worker for the LAUNCH profile is not acting for another tenant."""
    launch = tmp_path / "fakehome" / ".hermes"
    (launch / "profiles").mkdir(parents=True)
    _isolate_spawn(monkeypatch)
    monkeypatch.setenv("HOME", str(tmp_path / "fakehome"))
    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.setenv("OPENAI_API_KEY", "dispatcher-launch-key")

    from gateway import systemd_scope

    captured: list[dict] = []

    def _capture(env):
        captured.append(dict(env))
        raise _StopSpawn

    monkeypatch.setattr(systemd_scope, "systemd_user_bus_env", _capture)
    with pytest.raises(_StopSpawn):
        kanban_db_dispatch._default_spawn(
            _claimed_task(assignee="default"), str(tmp_path / "ws"))

    assert captured and captured[0].get("OPENAI_API_KEY") == "dispatcher-launch-key"
    # The claim's run id is pinned into the worker env: it is what makes the worker and its
    # scoped cgroup attributable to this attempt (see _restart_safe_worker_argv below).
    assert captured[0].get("HERMES_KANBAN_RUN_ID") == "1"


def test_spawn_refuses_a_worker_that_no_run_can_be_attributed_to(tmp_path, monkeypatch):
    """The run guard the fixtures must satisfy: under a systemd topology a worker with no run
    id is refused rather than silently scoped to an unattributable cgroup suffix.

    ``current_run_id`` is pinned by ``claim_task`` before any spawn, so this is a contract the
    spawn path may rely on — a fixture Task without it is not a claimed task.
    """
    from gateway import systemd_scope

    launch = tmp_path / "fakehome" / ".hermes"
    (launch / "profiles").mkdir(parents=True)
    _isolate_spawn(monkeypatch)
    monkeypatch.setenv("HOME", str(tmp_path / "fakehome"))
    monkeypatch.setenv("HERMES_HOME", str(launch))
    # A managed gateway: under systemd, and the user scope is what makes the wrap possible.
    monkeypatch.setenv("INVOCATION_ID", "11111111111111111111111111111111")
    monkeypatch.setattr(systemd_scope, "_systemd_run_user_scope_available", lambda: True)
    monkeypatch.setattr(systemd_scope, "systemd_user_bus_env", lambda env: env)

    unclaimed = _claimed_task(assignee="default")
    object.__setattr__(unclaimed, "current_run_id", None)
    with pytest.raises(RuntimeError, match="no current run id"):
        kanban_db_dispatch._default_spawn(unclaimed, str(tmp_path / "ws"))


def test_worker_for_another_profile_can_still_import_hermes(profile_b, tmp_path, monkeypatch):
    """The routed-profile scrub strips Hermes-owned PYTHONPATH entries, but the worker IS Hermes
    (`-m hermes_cli.kanban_worker_client`): a PYTHONPATH-launched dispatcher must hand it a tree
    it can import, or it dies on `No module named 'hermes_cli'` before reaching the owner."""
    repo_root = Path(kanban_db_dispatch.__file__).resolve().parent.parent
    monkeypatch.setenv("PYTHONPATH", str(repo_root))
    env = _spawn_env_for_profile_b(monkeypatch, tmp_path)
    assert str(repo_root) in env.get("PYTHONPATH", "").split(os.pathsep)


def test_worker_for_another_profile_keeps_the_instance_config_deployment(profile_b, tmp_path, monkeypatch):
    """The config backend's deployment usually arrives in the launch profile's ``.env``, which is
    launch residue for B's worker. It is the instance's, so B's worker (and the gateway it may
    cold-start for B) keeps it; anything else from that ``.env`` does not reach B. The selected
    backend names the deployment (``deployment_env_names``); the file backend names none, so a
    stand-in backend names one here, through the real dispatch path."""
    from hermes_cli import config_backend

    launch = Path(os.environ["HERMES_HOME"])
    (launch / ".env").write_text("FIXTURE_CONFIG_PLANE=plane-1\nFIXTURE_PLANE_TOKEN=secret\n", encoding="utf-8")
    monkeypatch.setenv("FIXTURE_CONFIG_PLANE", "plane-1")
    monkeypatch.setenv("FIXTURE_PLANE_TOKEN", "secret")
    monkeypatch.setattr(config_backend, "deployment_env_names", lambda: frozenset({"FIXTURE_CONFIG_PLANE"}))
    env = _spawn_env_for_profile_b(monkeypatch, tmp_path)
    assert env.get("FIXTURE_CONFIG_PLANE") == "plane-1", "B's worker lost the instance's config deployment"
    assert "FIXTURE_PLANE_TOKEN" not in env, "B's worker inherited the launch profile's .env credential"


def test_worker_profile_scope_reports_the_assigned_profiles_home_mode(profile_b):
    """``terminal.home_mode`` must survive the profile projection as a terminal policy value.

    ``TERMINAL_HOME_MODE`` is the variable ``hermes_constants.get_subprocess_home`` reads, so a
    mode the profile pins in its own ``config.yaml`` has to reach the bound scope the dispatcher
    reads through; otherwise the profile's isolation silently is not policy at all (#146103).
    """
    with kanban_db_dispatch._worker_profile_scope(str(profile_b)):
        scope = get_terminal_scope() or {}
    assert scope.get("TERMINAL_HOME_MODE") == "profile", (
        f"the profile's own home_mode is missing from its terminal policy: {scope!r}")


def test_served_child_env_for_another_profile_drops_the_launch_home_mode(profile_b, monkeypatch):
    """A child acting for B (``hermes -p b`` workers, ``key_cmd`` helpers, browser drivers) must not
    inherit the LAUNCH profile's bridged ``TERMINAL_HOME_MODE``: B's child bridges its own
    ``terminal.home_mode``, and an inherited one wins wherever B's config leaves it unset (#146103)."""
    from terminal_backends.local import served_profile_child_env

    monkeypatch.setenv("TERMINAL_HOME_MODE", "profile")  # what the dispatcher's bridge exported
    env = served_profile_child_env(target_home=str(profile_b))
    assert "TERMINAL_HOME_MODE" not in env, (
        f"B's child inherited the launch profile's home mode: {env['TERMINAL_HOME_MODE']!r}")
