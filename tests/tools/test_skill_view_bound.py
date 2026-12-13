"""Tests for the bounded skill_view main-body view (skills.view_head_chars).

Red on base: a plain skill_view returns the whole SKILL.md body (no content_truncated).
Green on patch: no-file_path tool views return a head <= the cap plus a content_note naming
file_path='SKILL.md'; file_path views, direct callers, short skills and failures pass through.
"""

import json
import os
import time

import pytest

from tools.skills_tool import (
    _skill_view_with_bump,
    reset_skill_view_dedup,
    skill_view,
)

_SETTLED_NS = time.time_ns() - 3600 * 1_000_000_000
_FRONTMATTER = "---\nname: big-skill\ndescription: Big skill for bound tests.\n---\n"
_BODY = "# Big\n\n" + "\n".join(
    f"Line {i}: instruction body content padding padding padding." for i in range(1400)
)
# The main-path content is the RAW file text, frontmatter included (proven against live results).
_FULL = _FRONTMATTER + _BODY


@pytest.fixture
def skills_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    d = home / "skills" / "big-skill"
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(_FRONTMATTER + _BODY, encoding="utf-8")
    refs = d / "references"
    refs.mkdir()
    (refs / "deep.md").write_text("# Deep\n\n" + _BODY, encoding="utf-8")
    small = home / "skills" / "small-skill"
    small.mkdir(parents=True)
    (small / "SKILL.md").write_text(
        "---\nname: small-skill\ndescription: Small skill.\n---\n# Small\n\nJust a few lines.\n",
        encoding="utf-8",
    )
    for p in (d, refs, small, d / "SKILL.md", refs / "deep.md", small / "SKILL.md"):
        os.utime(p, ns=(_SETTLED_NS, _SETTLED_NS))
    monkeypatch.setenv("HERMES_HOME", str(home))
    reset_skill_view_dedup()
    from tools.skill_manager_guards import _reset_background_review_read_marks
    _reset_background_review_read_marks()
    return home


def _view(name, file_path=None, task="t-svb"):
    args = {"name": name}
    if file_path:
        args["file_path"] = file_path
    return json.loads(_skill_view_with_bump(args, task_id=task))


class TestSkillViewBound:
    def test_plain_view_is_bounded_with_note(self, skills_home):
        r = _view("big-skill", task="t-b1")
        assert r["success"] is True
        assert r.get("content_truncated") is True
        assert len(r["content"]) <= 8000
        assert r["content_chars_total"] == len(_FULL)
        assert r["content_chars_shown"] == len(r["content"])
        assert "file_path='SKILL.md'" in r["content_note"]
        # The index survives the bound.
        assert "deep.md" in json.dumps(r["linked_files"])

    def test_cut_lands_on_line_boundary(self, skills_home):
        r = _view("big-skill", task="t-b2")
        shown = r["content_chars_shown"]
        assert _FULL[:shown] == r["content"]
        assert shown < len(_FULL) and _FULL[shown] == "\n"
        assert shown > 4000  # not chopped below half the cap

    def test_full_body_via_file_path_skill_md(self, skills_home):
        r = _view("big-skill", file_path="SKILL.md", task="t-b3")
        assert r["success"] is True
        assert "content_truncated" not in r
        # file_path serves the raw file: frontmatter included, body whole.
        assert r["content"] == _FRONTMATTER + _BODY

    def test_linked_file_view_unbounded(self, skills_home):
        r = _view("big-skill", file_path="references/deep.md", task="t-b4")
        assert "content_truncated" not in r
        assert r["content"] == "# Deep\n\n" + _BODY

    def test_repeat_view_of_bounded_payload_still_dedups(self, skills_home):
        first = _view("big-skill", task="t-b5")
        assert first.get("content_truncated") is True
        second = _view("big-skill", task="t-b5")
        assert second.get("dedup") is True
        assert "content" not in second

    def test_short_skill_untouched(self, skills_home):
        r = _view("small-skill", task="t-b6")
        assert r["success"] is True
        assert "content_truncated" not in r
        assert "Just a few lines." in r["content"]

    def test_failure_result_untouched(self, skills_home):
        r = _view("no-such-skill-xyz", task="t-b7")
        assert r["success"] is False
        assert "content_truncated" not in r

    def test_direct_caller_gets_full_body(self, skills_home):
        # Cron prompt injection / slash / preload call skill_view() directly: never bounded.
        r = json.loads(skill_view("big-skill"))
        assert r["success"] is True
        assert "content_truncated" not in r
        assert r["content"] == _FULL

    def test_knob_zero_disables_bound(self, skills_home):
        (skills_home / "config.yaml").write_text(
            "skills:\n  view_head_chars: 0\n", encoding="utf-8")
        r = _view("big-skill", task="t-b9")
        assert "content_truncated" not in r
        assert r["content"] == _FULL

    def test_knob_custom_cap(self, skills_home):
        (skills_home / "config.yaml").write_text(
            "skills:\n  view_head_chars: 2000\n", encoding="utf-8")
        r = _view("big-skill", task="t-b10")
        assert r.get("content_truncated") is True
        assert len(r["content"]) <= 2000
        assert r["content_chars_total"] == len(_FULL)
