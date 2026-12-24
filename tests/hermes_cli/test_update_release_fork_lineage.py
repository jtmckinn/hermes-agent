"""Release-target updates must never silently orphan a local fork branch.

Live context (fleet, 2026-12-18): every production checkout runs on a local
fork branch carrying bot-authored commits that exist nowhere upstream, and
the fleet update path applies pinned *release tags*. A release move is a
``git checkout --detach <tag>``, which leaves those fork commits on the
branch while the running code silently detaches from it — the fork lineage
is no longer what is running, and nothing says so.

Contract under test (driving the REAL ``_prepare_checkout_for_update`` +
``_pull_updates`` against real git repos, like test_update_parked_branch_guard):

- ``updates.parked_branch_strategy: update_in_place`` + a release target +
  a named fork branch with unique commits  → the release is merged INTO the
  fork branch (no detach; fork commits stay on the running branch). A merge
  conflict refuses loudly and leaves branch, tip and tree untouched.
- default strategy (switch): detach is unchanged, but the kept-commits
  situation is announced loudly — never silent.
- No unique commits (fork fully contained in the release) or detached HEAD
  → exact historical detach behavior; no gratuitous merge commit.
"""

import subprocess
from pathlib import Path

import pytest

from hermes_cli import main as hermes_main
from hermes_cli import update_cmd

GIT = ["git"]
FORK_BRANCH = "local/fork"


def _git(cwd, *args, check=True):
    return subprocess.run(GIT + list(args), cwd=str(cwd),
                          capture_output=True, text=True, check=check)


def _out(cwd, *args):
    return _git(cwd, *args).stdout.strip()


def _sha(cwd, ref):
    return _out(cwd, "rev-parse", ref)


def _branch(cwd):
    return _out(cwd, "rev-parse", "--abbrev-ref", "HEAD")


def _is_ancestor(cwd, ancestor, descendant):
    return _git(cwd, "merge-base", "--is-ancestor", ancestor, descendant,
                check=False).returncode == 0


def _make_repo_pair(tmp_path, *, fork_edits_shared_file: bool):
    """Origin with tagged release c1+c2+c3; clone parked on FORK_BRANCH.

    Returns (clone, release_sha, fork_sha). The fork branch cuts at c1 and
    carries exactly one unique commit — either a new file (mergeable) or an
    edit to a.txt that upstream also rewrote (guaranteed merge conflict).
    """
    origin = tmp_path / "origin"
    origin.mkdir()
    _git(origin, "init", "-q", "-b", "main")
    _git(origin, "config", "user.email", "test@example.com")
    _git(origin, "config", "user.name", "Test")
    (origin / "a.txt").write_text("one\n", encoding="utf-8")
    _git(origin, "add", "a.txt")
    _git(origin, "commit", "-qm", "c1")

    clone = tmp_path / "clone"
    _git(tmp_path, "clone", "-q", str(origin), str(clone))
    _git(clone, "config", "user.email", "test@example.com")
    _git(clone, "config", "user.name", "Test")
    _git(clone, "checkout", "-qb", FORK_BRANCH)
    if fork_edits_shared_file:
        (clone / "a.txt").write_text("FORK\n", encoding="utf-8")
        _git(clone, "commit", "-aqm", "fork edit on the contested line")
    else:
        (clone / "fork.txt").write_text("fork work\n", encoding="utf-8")
        _git(clone, "add", "fork.txt")
        _git(clone, "commit", "-qm", "fork work")
    fork_sha = _sha(clone, "HEAD")

    # Upstream advances and cuts a release the fork has never had.
    (origin / "a.txt").write_text("two\n", encoding="utf-8")
    _git(origin, "commit", "-aqm", "c2")
    (origin / "b.txt").write_text("three\n", encoding="utf-8")
    _git(origin, "add", "b.txt")
    _git(origin, "commit", "-qm", "c3")
    _git(origin, "tag", "v0.0.9")

    _git(clone, "fetch", "-q", "origin", "main", "--tags")
    _git(clone, "checkout", "-q", FORK_BRANCH)
    return clone, _sha(clone, "v0.0.9^{commit}"), fork_sha


@pytest.fixture(autouse=True)
def _seams(monkeypatch):
    """Keep the update phases inside the fixture repo; no receipts, no venv debt.

    PROJECT_ROOT is patched to the fixture clone by ``_run_release_update`` —
    the git phases run their real subprocesses there.
    """
    monkeypatch.setattr(
        hermes_main, "_stash_local_changes_if_needed", lambda *a, **k: None)
    monkeypatch.setattr(update_cmd, "_record_stop", lambda *a, **k: None)
    commit = update_cmd._commit
    monkeypatch.setattr(commit, "arm_commit_point", lambda *a, **k: None)
    monkeypatch.setattr(commit, "disarm_commit_obligations", lambda *a, **k: None)
    monkeypatch.setattr(commit, "tree_syntax_error", lambda *a, **k: None)


def _strategy(monkeypatch, strategy):
    monkeypatch.setattr(
        update_cmd, "_updates_config",
        lambda: {} if strategy is None else {"parked_branch_strategy": strategy})


def _run_release_update(monkeypatch, clone, release_sha):
    """Drive the exact pair of calls ``_update_run`` makes for a release target."""
    monkeypatch.setattr(hermes_main, "PROJECT_ROOT", Path(clone))
    plan = update_cmd._prepare_checkout_for_update(
        GIT, "main", _branch(clone), is_fork=False, assume_yes=True,
        gateway_mode=True, gw_input_fn=None, switch_branch=False,
        target_ref=release_sha, _windows_gateway_resume=None)
    update_cmd._pull_updates(
        GIT, "main", plan.auto_stash_ref, prompt_for_restore=False,
        gw_input_fn=None, discard_local_changes=False, keep_stash=True,
        target_ref=release_sha, pre_sync_sha=plan.pre_sync_sha,
        rollback_branch=plan.rollback_branch, sync_upstream=False,
        assume_yes=True, in_place_update=plan.in_place_update,
        _windows_gateway_resume=None, expected_sha=None,
        release_in_place=plan.release_in_place)
    return plan


# ---------------------------------------------------------------------------


def test_release_merges_into_fork_branch_when_update_in_place(tmp_path, monkeypatch, capsys):
    """Strategy update_in_place: the release lands ON the fork branch.

    RED on base: base silently runs ``checkout --detach <tag>``, so the
    checkout is no longer on the fork branch and the running tree no longer
    carries the fork lineage.
    """
    clone, release_sha, fork_sha = _make_repo_pair(tmp_path, fork_edits_shared_file=False)
    _strategy(monkeypatch, "update_in_place")

    _run_release_update(monkeypatch, clone, release_sha)

    assert _branch(clone) == FORK_BRANCH, "release must not detach a fork branch"
    assert _is_ancestor(clone, release_sha, "HEAD"), "release commit must be in the running tree"
    assert _is_ancestor(clone, fork_sha, "HEAD"), "fork lineage must stay on the running branch"
    assert (clone / "fork.txt").exists()
    assert (clone / "b.txt").exists(), "release content must be present"
    out = capsys.readouterr().out
    assert "detach" not in out.lower() or "merg" in out.lower()


def test_release_detach_with_default_strategy_announces_kept_fork_commits(tmp_path, monkeypatch, capsys):
    """Default (switch): detach behavior is kept, but never silently — the
    fork commits staying behind must be announced loudly."""
    clone, release_sha, fork_sha = _make_repo_pair(tmp_path, fork_edits_shared_file=False)
    _strategy(monkeypatch, None)

    _run_release_update(monkeypatch, clone, release_sha)

    assert _branch(clone) == "HEAD"
    assert _sha(clone, "HEAD") == release_sha
    out = capsys.readouterr().out
    assert FORK_BRANCH in out and "kept" in out.lower(), (
        "detach that orphans fork-branch commits must name the branch and the kept commits")


def test_release_in_place_conflict_refuses_and_leaves_state_untouched(tmp_path, monkeypatch, capsys):
    """A conflicting fork edit refuses with exit 1; branch, tip and tree untouched."""
    clone, release_sha, fork_sha = _make_repo_pair(tmp_path, fork_edits_shared_file=True)
    _strategy(monkeypatch, "update_in_place")

    with pytest.raises(SystemExit) as exc_info:
        _run_release_update(monkeypatch, clone, release_sha)

    assert exc_info.value.code == 1
    assert _branch(clone) == FORK_BRANCH
    assert _sha(clone, f"refs/heads/{FORK_BRANCH}") == fork_sha, "fork tip must be untouched"
    assert (clone / "a.txt").read_text(encoding="utf-8") == "FORK\n", "tree must be left whole"
    out = capsys.readouterr().out
    assert "conflict" in out.lower()


def test_release_already_merged_into_fork_branch_is_up_to_date(tmp_path, monkeypatch):
    """The branch already carries the release: nothing to pull, so the gateways are never paused.

    RED on base: commit_count is -1, so the update reaches the commit point (gateway pause),
    merges nothing and exits 1 with "Code did not move".
    """
    clone, release_sha, _fork = _make_repo_pair(tmp_path, fork_edits_shared_file=False)
    _git(clone, "merge", "-q", "--no-edit", release_sha)
    _strategy(monkeypatch, "update_in_place")
    monkeypatch.setattr(hermes_main, "PROJECT_ROOT", Path(clone))

    def plan(target):
        return update_cmd._prepare_checkout_for_update(
            GIT, "main", _branch(clone), is_fork=False, assume_yes=True,
            gateway_mode=True, gw_input_fn=None, switch_branch=False,
            target_ref=target, _windows_gateway_resume=None)

    assert plan(release_sha).commit_count == 0

    # The next release still lands: it is not in the branch yet.
    origin = tmp_path / "origin"
    (origin / "c.txt").write_text("four\n", encoding="utf-8")
    _git(origin, "add", "c.txt")
    _git(origin, "commit", "-qm", "c4")
    _git(clone, "fetch", "-q", "origin", "main")
    newer = _sha(clone, "origin/main")
    assert plan(newer).commit_count != 0
    _run_release_update(monkeypatch, clone, newer)
    assert _is_ancestor(clone, newer, "HEAD")
    assert _branch(clone) == FORK_BRANCH


def test_contained_release_still_detaches_under_the_default_strategy(tmp_path, monkeypatch):
    """Only update_in_place keeps the branch: an explicit channel under ``switch`` still moves back."""
    clone, release_sha, _fork = _make_repo_pair(tmp_path, fork_edits_shared_file=False)
    _git(clone, "merge", "-q", "--no-edit", release_sha)
    _strategy(monkeypatch, None)

    _run_release_update(monkeypatch, clone, release_sha)

    assert _branch(clone) == "HEAD"
    assert _sha(clone, "HEAD") == release_sha


# --- negative controls: behavior for clean lineage must not change ----------


def test_release_without_unique_fork_commits_still_detaches_exactly(tmp_path, monkeypatch):
    """Fork branch contained in the release → exact historical detach at the tag sha."""
    clone, release_sha, _fork = _make_repo_pair(tmp_path, fork_edits_shared_file=False)
    # Named branch parked at c1 — strictly behind the release, zero unique commits.
    _git(clone, "checkout", "-q", "--detach", "v0.0.9~2")
    _git(clone, "checkout", "-qb", "local/plain")
    _strategy(monkeypatch, "update_in_place")

    _run_release_update(monkeypatch, clone, release_sha)
    # Nothing of ours to keep: detach at the exact release commit is still the landing.
    assert _branch(clone) == "HEAD"
    assert _sha(clone, "HEAD") == release_sha


def test_detached_head_release_untouched_by_in_place_policy(tmp_path, monkeypatch):
    """A checkout already detached at some commit keeps the old detach behavior."""
    clone, release_sha, fork_sha = _make_repo_pair(tmp_path, fork_edits_shared_file=False)
    _git(clone, "checkout", "-q", "--detach", fork_sha)
    _strategy(monkeypatch, "update_in_place")

    _run_release_update(monkeypatch, clone, release_sha)

    assert _branch(clone) == "HEAD"
    assert _sha(clone, "HEAD") == release_sha
