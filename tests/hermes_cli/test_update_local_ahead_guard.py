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
