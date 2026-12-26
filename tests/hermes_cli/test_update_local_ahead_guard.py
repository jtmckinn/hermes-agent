"""A local-ahead checkout must stop the destructive reset, not just get a warning.

2026-12-05 incident: fleet ``hermes update --backup --yes`` runs reset ``main`` to
``origin/main`` while the branch carried 7 unpushed platform commits; the rescue-ref
notice printed inside the update noise and nothing stopped the loss. Divergence on the
target branch is shape-identical to an upstream force-push, so the only safe default is
to refuse, name the commits, and require ``HERMES_UPDATE_ALLOW_LOCAL_AHEAD=1`` to
accept the reset (the rescue-ref + reset path stays intact under that override).
"""

from __future__ import annotations

import subprocess

import pytest

from hermes_cli import update_cmd
# Import main at collection time, not lazily inside a fixture: hermes_cli.main
# runs hermes_bootstrap.activate_dependencies on import, which reads the
# payload manifest for the checkout root. The rest of tests/hermes_cli imports
# main at module level, so that read lands during collection — before the
# home-I/O guard activates at the test phase. A lazy import (``_m()``) defers
# it into the guarded phase, which on a host whose checkout lives inside the
# real hermes home (the fleet main host) is real-home I/O: exactly what this
# file's guard refuses.
from hermes_cli import main  # noqa: F401  (warm bootstrap/manifest caches at collection)

GIT = ["git"]
ENV = "HERMES_UPDATE_ALLOW_LOCAL_AHEAD"


def _git(repo, *args, check=True):
    return subprocess.run(
        GIT + list(args), cwd=repo, capture_output=True, text=True, check=check)


def _commit(repo, name, text):
    (repo / name).write_text(text, encoding="utf-8")
    _git(repo, "add", name)
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@example.invalid",
         "commit", "-q", "-m", f"add {name}")
    return _git(repo, "rev-parse", "HEAD").stdout.strip()


def _rescue_refs(checkout):
    return _git(checkout, "for-each-ref", "refs/hermes-update-backups/").stdout.strip()


def _pull():
    update_cmd._pull_updates(
        GIT, "main", None, prompt_for_restore=False, gw_input_fn=None,
        discard_local_changes=False, keep_stash=False)


@pytest.fixture(autouse=True)
def _no_real_home_io(monkeypatch, tmp_path):
    """Keep every resolution these tests can take off the operator's home.

    Monkeypatching ``update_cmd.PROJECT_ROOT`` alone is not hermetic on hosts
    whose checkout lives inside the real hermes home (the fleet main host):

    * the live-system guard's gateway-spawn matcher calls
      ``pm.environments.cli_launcher_names()``, whose first call per pytest
      process (cold ``functools.cache`` — any single-file run) reads
      ``<checkout-parent>/manifest.json``, i.e. the REAL home. A copy-lane
      parent directory had always masked this;
    * anything in the update path resolving the Hermes home from
      ``HERMES_HOME``/``HOME``.

    Serve the stable launcher names without disk I/O (the same shim
    ``tests/gateway/test_status_store_launcher.py`` uses) and point the home
    env vars at the per-test tmp dir. The whole point of this file's guard is
    that the update path never touches the operator's home — so no skips and
    no allow-lists: the real-home I/O simply does not happen.
    """
    from gateway import status as gateway_status

    monkeypatch.setattr(
        gateway_status,
        "cli_launcher_names",
        lambda: frozenset({"hermes", "hermes.exe"}),
    )
    gateway_status._gateway_command_subcommand.cache_clear()
    home = tmp_path / "fake-home"
    hermes_home = home / ".hermes"
    hermes_home.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    yield
    gateway_status._gateway_command_subcommand.cache_clear()


@pytest.fixture()
def diverged_checkout(tmp_path, monkeypatch):
    """A checkout on ``main`` carrying a local commit its ``origin/main`` does not have."""
    monkeypatch.delenv(ENV, raising=False)
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    _git(upstream, "init", "-q", "-b", "main")
    _commit(upstream, "shared.txt", "shared\n")
    _commit(upstream, "upstream-only.txt", "upstream\n")

    checkout = tmp_path / "checkout"
    _git(tmp_path, "clone", "-q", str(upstream), str(checkout))
    _git(checkout, "reset", "-q", "--hard", "HEAD~1")           # back to the shared commit
    local_sha = _commit(checkout, "local-fix.txt", "local\n")   # diverges from origin/main
    monkeypatch.setattr(update_cmd._m(), "PROJECT_ROOT", checkout)
    return checkout, local_sha


def test_local_ahead_refuses_and_names_everything(diverged_checkout, capsys):
    checkout, local_sha = diverged_checkout

    with pytest.raises(SystemExit) as exc:
        _pull()

    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert "refusing to reset --hard" in out
    assert "add local-fix.txt" in out, "the commits must be named, not merely counted"
    assert "HERMES_UPDATE_ALLOW_LOCAL_AHEAD=1" in out
    # Nothing moved: same HEAD, no rescue ref (nothing was dropped), no destructive line.
    assert _git(checkout, "rev-parse", "HEAD").stdout.strip() == local_sha
    assert _rescue_refs(checkout) == ""
    assert "Fast-forward not possible (history diverged)" not in out


def test_override_env_keeps_rescue_ref_reset(diverged_checkout, monkeypatch, capsys):
    checkout, local_sha = diverged_checkout
    monkeypatch.setenv(ENV, "1")

    _pull()

    assert _git(checkout, "rev-parse", "HEAD").stdout.strip() == \
        _git(checkout, "rev-parse", "origin/main").stdout.strip()
    refs = _git(checkout, "for-each-ref", "--format=%(refname) %(objectname)",
                "refs/hermes-update-backups/").stdout.splitlines()
    entries = [line.split() for line in refs if line.strip()]
    assert any(sha == local_sha for _, sha in entries), \
        f"the accepted reset must still rescue HEAD: {refs}"
    assert any("diverged-main-" in ref for ref, _ in entries)


def test_channel_target_sha_ahead_also_refuses(diverged_checkout, capsys):
    """Channel updates name an explicit target SHA; the guard binds to that target too."""
    checkout, local_sha = diverged_checkout
    target = _git(checkout, "rev-parse", "origin/main").stdout.strip()

    with pytest.raises(SystemExit) as exc:
        update_cmd._reconcile_diverged_checkout(GIT, "main", local_sha, target_ref=target)

    assert exc.value.code == 1
    assert "refusing to reset --hard" in capsys.readouterr().out
    assert _git(checkout, "rev-parse", "HEAD").stdout.strip() == local_sha


def test_orphan_divergence_refuses_too(tmp_path, monkeypatch, capsys):
    """HEAD sharing no common ancestor with origin/main is refused as well, changing nothing."""
    monkeypatch.delenv(ENV, raising=False)
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    _git(upstream, "init", "-q", "-b", "main")
    _commit(upstream, "shared.txt", "shared\n")

    checkout = tmp_path / "checkout"
    _git(tmp_path, "clone", "-q", str(upstream), str(checkout))
    _git(checkout, "checkout", "-q", "--orphan", "stray")
    orphan_sha = _commit(checkout, "orphan.txt", "orphan\n")
    _git(checkout, "checkout", "-q", "-B", "main")   # main now IS the orphan commit
    monkeypatch.setattr(update_cmd._m(), "PROJECT_ROOT", checkout)

    with pytest.raises(SystemExit) as exc:
        update_cmd._reconcile_diverged_checkout(GIT, "main", orphan_sha)

    assert exc.value.code == 1
    assert "refusing to reset --hard" in capsys.readouterr().out
    assert _git(checkout, "rev-parse", "HEAD").stdout.strip() == orphan_sha
    assert _rescue_refs(checkout) == ""


def test_strictly_behind_checkout_still_fast_forwards(tmp_path, monkeypatch):
    """The guard must not touch the ordinary path: HEAD strictly behind just ff's."""
    monkeypatch.delenv(ENV, raising=False)
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    _git(upstream, "init", "-q", "-b", "main")
    first = _commit(upstream, "shared.txt", "shared\n")
    tip = _commit(upstream, "upstream-only.txt", "upstream\n")

    checkout = tmp_path / "checkout"
    _git(tmp_path, "clone", "-q", str(upstream), str(checkout))
    _git(checkout, "reset", "-q", "--hard", first)
    monkeypatch.setattr(update_cmd._m(), "PROJECT_ROOT", checkout)

    _pull()

    assert _git(checkout, "rev-parse", "HEAD").stdout.strip() == tip
