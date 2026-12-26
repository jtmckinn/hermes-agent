"""A chosen release channel completes at HEAD when the checkout already CONTAINS the release.

The vm108 fleet install proved the failure class (receipt
``update_20261225_100008_*.json``): channel ``stable`` is a CHOSEN pin (persisted, so
``rides_default_channel`` is False → ``forward_only`` was False), while the checkout rides a
fleet branch whose merge commits always contain the release commit and can never equal it.
The resolver returned the release SHA as the target, the post-pull completion check
(update_cmd.py, ``completion_request['expected_sha']`` vs observed HEAD) could never match a
fleet merge commit, and every ``hermes update`` exited 1 (``head_moved``) booking no
completion — and once a newer release commit landed inside the tree, ``hermes update`` moved
the fleet BACKWARD to the release commit.

The rule that fixes it already existed for unchosen default subscriptions: a checkout that
provably contains the selected release completes at its own HEAD. These tests pin the
extended semantics: PROVEN containment completes at HEAD for a CHOSEN channel too, while a
genuinely-behind checkout still advances and a divergent history without the release commit
still resolves to the release (fail closed).
"""

from __future__ import annotations

import subprocess
from types import SimpleNamespace

import pytest

from hermes_cli import source_check, source_releases
from hermes_cli.source_releases import SourceTarget

pytestmark = pytest.mark.real_release_channels


def _git(repo, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
         "-c", "commit.gpgsign=false", *args],
        cwd=repo, text=True,
    ).strip()


@pytest.fixture
def fleet_repo(tmp_path, monkeypatch):
    """A real git repo; ``release`` is contained by the fleet-merge tip and predates main_tip."""
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    # The live-system guard inspects every subprocess command, which resolves this
    # process's own CLI launcher via the parent of the project root — here that parent is
    # the real Hermes home. Point the project root at the fixture before any git call.
    import hermes_cli._startup_fast as _startup_fast
    monkeypatch.setattr(_startup_fast, "project_root_str", lambda: str(tmp_path))
    repo = tmp_path / "hermes-agent"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "commit", "--allow-empty", "-m", "first")
    _git(repo, "commit", "--allow-empty", "-m", "release v1.1.0")
    release = _git(repo, "rev-parse", "HEAD")
    _git(repo, "commit", "--allow-empty", "-m", "main tip after release")
    main_tip = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", release + "~1")
    _git(repo, "checkout", "-q", "-b", "behind")
    _git(repo, "commit", "--allow-empty", "-m", "older line, not containing the release")
    behind = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "-b", "fleet/main", release)
    _git(repo, "commit", "--allow-empty", "-m", "fleet work")
    _git(repo, "merge", "--no-ff", "-m", "merge main into fleet", main_tip)
    fleet_tip = _git(repo, "rev-parse", "HEAD")
    # A divergent orphan history that does NOT contain the release commit.
    _git(repo, "checkout", "-q", "--orphan", "orphan")
    _git(repo, "commit", "--allow-empty", "-m", "unrelated root")
    orphan = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "fleet/main")
    # Official-origin identity without a network: the resolver reads the config file directly.
    _git(repo, "remote", "add", "origin", "https://github.com/NousResearch/hermes-agent.git")
    # The release resolution is the network half; pin it to the fixture's own commit.
    monkeypatch.setattr(
        source_releases, "_resolve_source_target",
        lambda channel, git_cmd=None, cwd=None, *, repository=None: SourceTarget(
            "stable", "stable", "NousResearch/hermes-agent", commit=release, version="1.1.0"),
        raising=True)
    # The GitHub compare must never be the proof for the locally-decidable cases here.
    monkeypatch.setattr(
        source_check, "_github_compare",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("GitHub compare must not decide a locally proven relation")),
        raising=True)
    return SimpleNamespace(repo=repo, release=release, main_tip=main_tip,
                           fleet_tip=fleet_tip, behind=behind, orphan=orphan)


def _resolve(repo, head: str, *, forward_only: bool):
    _git(repo, "checkout", "-q", "--detach", head)
    return source_releases.resolve_source_target(
        "stable", ["git"], repo, forward_only=forward_only)


def test_chosen_channel_completes_at_head_when_release_is_contained(fleet_repo):
    """The receipt state: chosen stable (forward_only=False), HEAD is a fleet merge commit
    containing the release. Proven containment must complete at HEAD — select_apply_target
    then books the completion with the current sha (target.commit == HEAD) and takes the
    already-proven no-move path (target_is_head=True)."""
    target = _resolve(fleet_repo.repo, fleet_repo.fleet_tip, forward_only=False)
    assert target.commit == fleet_repo.fleet_tip
    assert target.ahead is True
    assert target.ahead_proven is True


def test_unchosen_default_semantics_unchanged(fleet_repo):
    """The pre-existing forward_only rule keeps working identically on the same checkout."""
    target = _resolve(fleet_repo.repo, fleet_repo.fleet_tip, forward_only=True)
    assert target.commit == fleet_repo.fleet_tip
    assert target.ahead is True
    assert target.ahead_proven is True


def test_chosen_channel_at_the_release_is_up_to_date(fleet_repo):
    """HEAD exactly at the release commit stays the release itself (no spurious ahead flag)."""
    target = _resolve(fleet_repo.repo, fleet_repo.release, forward_only=False)
    assert target.commit == fleet_repo.release
    assert target.ahead is False


def test_chosen_channel_behind_still_advances(fleet_repo, monkeypatch):
    """A genuinely-behind checkout (release commit not local, ahead on origin) still targets
    the release commit: containment must never hold a behind checkout in place."""
    future = "f" * 40
    monkeypatch.setattr(
        source_releases, "_resolve_source_target",
        lambda channel, git_cmd=None, cwd=None, *, repository=None: SourceTarget(
            "stable", "stable", "NousResearch/hermes-agent", commit=future, version="1.2.0"),
        raising=True)
    monkeypatch.setattr(source_check, "_github_compare",
                        lambda base, head, repository: {"status": "behind"}, raising=True)
    target = _resolve(fleet_repo.repo, fleet_repo.behind, forward_only=False)
    assert target.commit == future
    assert target.ahead is False


def test_chosen_channel_divergent_history_fails_closed(fleet_repo):
    """A history WITHOUT the release commit (proven absent by full local history) still
    resolves to the release commit: the containment rule never fires, the channel is obeyed."""
    target = _resolve(fleet_repo.repo, fleet_repo.orphan, forward_only=False)
    assert target.commit == fleet_repo.release
    assert target.ahead is False


def test_chosen_channel_linear_ahead_tip_completes_at_head(fleet_repo):
    """A linear ahead tip containing the release (the fleet branch between merges) completes
    at HEAD too — the 276-commits-ahead shape."""
    target = _resolve(fleet_repo.repo, fleet_repo.main_tip, forward_only=False)
    assert target.commit == fleet_repo.main_tip
    assert target.ahead is True
    assert target.ahead_proven is True
