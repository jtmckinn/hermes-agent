"""Base-worktree placement, the git budget knob, and checkout-timeout cleanup.

Regression fixtures for the VM108 failure where the ty gate aborted on every run: TMPDIR was an
NFS export, the base checkout needed ~124 s there against 1.76 s on local disk, and the killed
``git worktree add`` left a ``locked initializing`` registration behind that prune could not clear.
The locality tests use a synthetic mount table over real directories under ``tmp_path`` so they
need no second filesystem on the test host.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from scripts.ci import lint_baseline
from tests.ci.lint_baseline.helpers import _git, _init_repo


def _mountinfo(rows: list[tuple[str, str]]) -> str:
    lines = [
        f"{index} 0 0:{60 + index} / {point} rw,relatime - {fstype} source rw"
        for index, (point, fstype) in enumerate(rows, start=1)
    ]
    return "\n".join(lines) + "\n"


def _worktree_count(repo: Path) -> int:
    porcelain = _git(repo, "worktree", "list", "--porcelain")
    return sum(1 for line in porcelain.splitlines() if line.startswith("worktree "))


def _worktree_admin_entries(repo: Path) -> list[Path]:
    """Registrations under ``.git/worktrees`` — the directory git deletes once the last one goes."""
    admin = repo / ".git" / "worktrees"
    return sorted(admin.iterdir()) if admin.is_dir() else []


@pytest.fixture()
def fake_mounts(tmp_path, monkeypatch):
    """Real directories plus a mount table labelling some of them nfs4 and some ext4.

    Everything lives on one device, so the device-first match in ``_fs_type`` resolves to the
    longest (most specific) mount point, exactly as it does on a real host.
    """
    net = tmp_path / "net"
    local = tmp_path / "local"
    cache_home = local / "cachehome"
    for directory in (net, local, cache_home, cache_home / ".cache"):
        directory.mkdir(parents=True)
    mountfile = tmp_path / "mountinfo"
    mountfile.write_text(
        _mountinfo(
            [
                (str(tmp_path), "ext4"),
                # VM108's real shape: the systemd autofs trigger row is listed for the same mount
                # point as the export that gets automounted under it.
                (str(net), "autofs"),
                (str(net), "nfs4"),
                (str(local), "ext4"),
                (str(cache_home), "ext4"),
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(lint_baseline, "_MOUNTINFO", mountfile)
    # Keep the locality decision independent of how much space the test host happens to have.
    monkeypatch.setattr(lint_baseline, "_BASELINE_MIN_FREE_BYTES", 1)
    for var in ("TMPDIR", "TMP", "TEMP", "XDG_CACHE_HOME", "HERMES_LINT_BASELINE_DIR"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HOME", str(cache_home))
    return {"net": net, "local": local, "cache_home": cache_home}


def test_network_tmpdir_moves_the_base_tree_to_local_disk(fake_mounts, monkeypatch):
    monkeypatch.setenv("TMPDIR", str(fake_mounts["net"]))
    assert lint_baseline._baseline_root() == fake_mounts["cache_home"] / ".cache"


def test_local_tmpdir_is_used_as_is(fake_mounts, monkeypatch):
    monkeypatch.setenv("TMPDIR", str(fake_mounts["local"]))
    assert lint_baseline._baseline_root() == fake_mounts["local"]


def test_host_without_any_local_root_follows_tempfile(fake_mounts, monkeypatch):
    monkeypatch.setenv("TMPDIR", str(fake_mounts["net"]))
    monkeypatch.setattr(
        lint_baseline, "_baseline_candidates", lambda: [fake_mounts["net"]]
    )
    # None means "let tempfile decide", which is TMPDIR: the pre-existing behaviour, network and all.
    assert lint_baseline._baseline_root() is None


def test_baseline_dir_env_wins_over_the_locality_search(fake_mounts, monkeypatch):
    pick = fake_mounts["net"] / "picked"
    pick.mkdir()
    monkeypatch.setenv("TMPDIR", str(fake_mounts["net"]))
    monkeypatch.setenv("HERMES_LINT_BASELINE_DIR", str(pick))
    assert lint_baseline._baseline_root() == pick


def test_root_without_room_for_a_checkout_is_skipped(fake_mounts, monkeypatch):
    monkeypatch.setenv("TMPDIR", str(fake_mounts["local"]))
    monkeypatch.setattr(lint_baseline, "_BASELINE_MIN_FREE_BYTES", 2**62)
    assert lint_baseline._baseline_root() is None


def test_missing_mount_table_counts_as_local(tmp_path, monkeypatch):
    monkeypatch.setattr(lint_baseline, "_MOUNTINFO", tmp_path / "no-such-mountinfo")
    assert lint_baseline._mount_points() == []
    assert lint_baseline._is_network_mount(tmp_path) is False


def test_mount_table_decodes_escaped_spaces_and_prefers_the_longest_prefix(
    tmp_path, monkeypatch
):
    spaced = tmp_path / "with space"
    spaced.mkdir()
    escaped = str(spaced).replace(" ", "\\040")
    mountfile = tmp_path / "mountinfo"
    mountfile.write_text(
        _mountinfo([(str(tmp_path), "ext4")])
        + f"99 0 0:99 / {escaped} rw - cifs //srv/share rw\n"
        + "malformed line without a separator field\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(lint_baseline, "_MOUNTINFO", mountfile)
    assert lint_baseline._is_network_mount(spaced) is True
    assert lint_baseline._is_network_mount(tmp_path) is False


def test_automount_trigger_row_does_not_hide_the_network_backing(tmp_path, monkeypatch):
    """VM108 regression: /mnt/pve-scratch has an `autofs` row and an `nfs4` row for one mount point.

    ``stat`` of the trigger point follows into the automounted export, so both rows match by device
    and only the row preference can tell them apart. Read as ``autofs`` the NFS TMPDIR looks local
    and the checkout silently gets the 120 s local budget again — the original defect.
    """
    export = tmp_path / "mnt" / "pve-scratch"
    scratch = export / "vm108" / "tmp"
    scratch.mkdir(parents=True)
    mountfile = tmp_path / "mountinfo"
    mountfile.write_text(
        _mountinfo(
            [
                (str(tmp_path), "ext4"),
                (str(export), "autofs"),
                (str(export), "nfs4"),
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(lint_baseline, "_MOUNTINFO", mountfile)
    assert lint_baseline._fs_type(scratch) == "nfs4"
    assert lint_baseline._is_network_mount(scratch) is True
    # A path that is genuinely on the local filesystem keeps being local.
    assert lint_baseline._is_network_mount(tmp_path / "home") is False


def test_git_timeout_env_knob_overrides_the_filesystem_default(monkeypatch, capfd):
    monkeypatch.delenv("HERMES_LINT_BASELINE_GIT_TIMEOUT", raising=False)
    assert lint_baseline._git_timeout() == lint_baseline._GIT_TIMEOUT_DEFAULT
    assert (
        lint_baseline._git_timeout(lint_baseline._GIT_TIMEOUT_NETWORK_DEFAULT) == 300.0
    )

    monkeypatch.setenv("HERMES_LINT_BASELINE_GIT_TIMEOUT", "45")
    assert lint_baseline._git_timeout() == 45.0
    assert lint_baseline._git_timeout(300.0) == 45.0

    for bad in ("bogus", "0", "-3"):
        monkeypatch.setenv("HERMES_LINT_BASELINE_GIT_TIMEOUT", bad)
        monkeypatch.setattr(lint_baseline, "_GIT_TIMEOUT_WARNED", False)
        assert lint_baseline._git_timeout(300.0) == 300.0
        assert "HERMES_LINT_BASELINE_GIT_TIMEOUT" in capfd.readouterr().err


def test_prune_alone_cannot_clear_a_locked_initializing_worktree(tmp_path):
    """The stranded state a killed checkout leaves, and why the fix has to unlock first."""
    repo, base_sha = _init_repo(tmp_path)
    stranded = tmp_path / "stranded"
    _git(repo, "worktree", "add", "--detach", str(stranded), base_sha)
    _git(repo, "worktree", "lock", "--reason", "initializing", str(stranded))
    shutil.rmtree(stranded)

    _git(repo, "worktree", "prune")
    assert (
        _worktree_count(repo) == 2
    )  # prune skipped it: still registered, still locked

    lint_baseline._discard_worktree(repo, stranded)
    assert _worktree_count(repo) == 1
    assert _worktree_admin_entries(repo) == []


def test_checkout_timeout_discards_the_worktree_and_explains_the_knobs(
    tmp_path, fake_mounts, monkeypatch
):
    repo, base_sha = _init_repo(tmp_path)
    monkeypatch.setenv("HERMES_LINT_BASELINE_DIR", str(fake_mounts["local"]))

    real_run = subprocess.run
    seen: list[str] = []

    def fake_run(cmd, *args, **kwargs):
        if list(cmd[:3]) == ["git", "worktree", "add"]:
            worktree = Path(cmd[4])
            seen.append(str(worktree))
            real_run(cmd, *args, **kwargs)
            # Exactly what a killed checkout leaves behind: registration locked `initializing`,
            # and the TemporaryDirectory around it already deleted by Python.
            _git(repo, "worktree", "lock", "--reason", "initializing", str(worktree))
            shutil.rmtree(worktree)
            raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout") or 0)
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(lint_baseline.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError, match="HERMES_LINT_BASELINE_DIR") as exc:
        with lint_baseline._base_worktree(repo, base_sha):
            pytest.fail("must not yield after a timed-out checkout")

    assert "timed out" in str(exc.value)
    assert seen and "HERMES_LINT_BASELINE_GIT_TIMEOUT" in str(exc.value)
    assert _worktree_count(repo) == 1
    assert _worktree_admin_entries(repo) == []
