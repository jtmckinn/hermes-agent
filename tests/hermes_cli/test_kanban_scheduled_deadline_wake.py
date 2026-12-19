"""The ``scheduled`` park's deadline timer.

Before ``tasks.scheduled_until`` existed, ``kanban_schedule`` was a park with no
timer: the tool text itself said "it does not create a timer", and a parked card
only moved again if a human or an orchestrator noticed it. Workers wrote a
``SCHEDULED_UNTIL=<ISO8601>`` marker into ``reason`` because the contract told
them to, and nothing ever read it — so "scheduled until Friday" was a note, not
a wake-up.

These tests pin the timer contract:

* The deadline is resolved at park time from ``until`` (explicit beats the
  reason marker) or from a ``SCHEDULED_UNTIL=<ISO8601>`` marker.
* A deadline the caller meant but cannot read is REFUSED before any write. A
  park that silently loses its timer is the original bug, so it must be loud.
* ``recompute_ready`` (the dispatcher tick) wakes due parks, records
  ``unblocked`` with reason ``scheduled deadline elapsed``, and clears the
  deadline so the wake cannot repeat.
* Time never wakes a park that has no deadline (an event-park), and never wakes
  one early.
* A wake obeys parent gating: a card with an unfinished parent lands in
  ``todo``, not ``ready``.
* A legacy board (no column) gains the column at connect time and its
  pre-existing parks are armed from the marker of the event that parked them;
  unparseable markers (``SCHEDULED_UNTIL=never``) stay event-parks.
"""

from __future__ import annotations

import datetime as dt
import json
import time
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_schedule as sched


@pytest.fixture
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_BOARD", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _iso(offset_seconds: int) -> str:
    return (
        dt.datetime.now(dt.timezone.utc) + dt.timedelta(seconds=offset_seconds)
    ).strftime("%Y-%m-%dT%H:%M:%S+00:00")


def _events(conn, task_id: str) -> list[tuple[str, dict]]:
    return [
        (row["kind"], json.loads(row["payload"] or "{}"))
        for row in conn.execute(
            "SELECT kind, payload FROM task_events WHERE task_id = ? ORDER BY rowid",
            (task_id,),
        ).fetchall()
    ]


def _park(title: str, *, reason: str | None = None, until: str | None = None) -> str:
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title=title, assignee="hermes-worker")
        kb.schedule_task(conn, tid, reason=reason, until=until)
        return tid


# ---------------------------------------------------------------- deadline reading


def test_explicit_until_beats_the_reason_marker(kanban_home):
    tid = _park(
        "explicit wins",
        reason=f"noise SCHEDULED_UNTIL={_iso(3600)}",
        until=_iso(7200),
    )
    with kbc.connect() as conn:
        got = kb.get_task(conn, tid).scheduled_until
    assert got is not None
    assert abs(got - (int(time.time()) + 7200)) <= 5


def test_naive_stamp_is_read_in_the_configured_hermes_timezone(kanban_home, monkeypatch):
    from hermes_cli import kanban_db_schedule as s

    zone = ZoneInfo("Europe/Berlin")
    monkeypatch.setattr(s, "get_timezone", lambda: zone)
    stamp = "2026-06-01T12:00:00"
    expected = int(dt.datetime.fromisoformat(stamp).replace(tzinfo=zone).timestamp())
    assert s.parse_until_iso(stamp) == expected
    # An explicit offset is honoured verbatim and never re-zoned.
    assert s.parse_until_iso(stamp + "+00:00") == expected + 2 * 3600
    # With no configured zone a naive stamp falls back to server-local.
    monkeypatch.setattr(s, "get_timezone", lambda: None)
    assert s.parse_until_iso(stamp) == int(
        dt.datetime.fromisoformat(stamp).timestamp()
    )


@pytest.mark.parametrize(
    "text, expected_raw, want_deadline",
    [
        # No marker at all.
        ("waiting on the vendor", None, False),
        # Clean marker.
        (f"SCHEDULED_UNTIL={_iso(60)}", None, True),
        # Marker inside prose, with a dash-explained tail after it.
        (f"SCHEDULED_UNTIL={_iso(60)} - after the release window", None, True),
        # Date only means local midnight, not "unknown".
        ("SCHEDULED_UNTIL=2027-01-04", None, True),
        # A stated time that the grammar cannot read must NOT be silently
        # truncated to the date — that would wake the card hours early.
        ("SCHEDULED_UNTIL=2026-10-20 9:20", "2026-10-20", False),
        # Non-instant value: a real word, not a timestamp.
        ("SCHEDULED_UNTIL=never", "never", False),
        # Missing separator.
        ("SCHEDULED_UNTIL 2026-10-20T09:00:00+00:00", "2026-10-20T09:00:00+00:00", False),
    ],
)
def test_marker_grammar(kanban_home, text, expected_raw, want_deadline):
    raw, deadline = sched.parse_scheduled_marker(text)
    if expected_raw is None and want_deadline:
        assert deadline is not None, text
        return
    assert raw == expected_raw or (expected_raw is None and raw is not None), text
    assert (deadline is not None) is want_deadline, (text, raw, deadline)


def test_a_deadline_that_cannot_be_read_is_refused_before_any_write(kanban_home):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="refused park", assignee="hermes-worker")
        before = kb.get_task(conn, tid).status
        with pytest.raises(ValueError, match="unparseable until"):
            kb.schedule_task(conn, tid, reason="note", until="tomorrow-ish")
        task = kb.get_task(conn, tid)
        assert task.status == before
        assert task.scheduled_until is None
        assert not [e for e in _events(conn, tid) if e[0] == "scheduled"]

        tid2 = kb.create_task(conn, title="refused marker park", assignee="hermes-worker")
        with pytest.raises(ValueError, match="unreadable SCHEDULED_UNTIL marker"):
            kb.schedule_task(conn, tid2, reason="SCHEDULED_UNTIL=soon-ish")
        assert kb.get_task(conn, tid2).status != "scheduled"


# ------------------------------------------------------------------- the timer


def test_a_future_deadline_is_not_woken_early(kanban_home):
    tid = _park("waits for friday", reason="SCHEDULED_UNTIL=" + _iso(3600))
    with kbc.connect() as conn:
        assert kb.recompute_ready(conn) == 0
        task = kb.get_task(conn, tid)
        assert task.status == "scheduled"
        assert task.scheduled_until is not None


def test_an_overdue_park_wakes_and_records_why(kanban_home):
    tid = _park("overdue", until=_iso(60))
    with kbc.connect() as conn:
        fired_at = int(time.time()) - 30
        conn.execute("UPDATE tasks SET scheduled_until = ? WHERE id = ?", (fired_at, tid))
        kb.recompute_ready(conn)
        task = kb.get_task(conn, tid)
        assert task.status in ("ready", "todo")
        assert task.scheduled_until is None, "wake must clear the deadline"
        wake = [p for k, p in _events(conn, tid) if k == "unblocked"]
        assert wake and wake[-1]["reason"] == "scheduled deadline elapsed"
        assert wake[-1]["deadline"] == fired_at
        assert wake[-1]["status"] == task.status


def test_the_wake_lands_in_todo_while_a_parent_is_open(kanban_home):
    with kbc.connect() as conn:
        parent = kb.create_task(conn, title="blocker", assignee="hermes-worker")
        child = kb.create_task(conn, title="child park", assignee="hermes-worker")
        kb.link_tasks(conn, parent, child)
        kb.schedule_task(conn, child, reason="SCHEDULED_UNTIL=" + _iso(-60))
        conn.execute("UPDATE tasks SET scheduled_until = ? WHERE id = ?", (int(time.time()) - 1, child))
        kb.recompute_ready(conn)
        assert kb.get_task(conn, child).status == "todo"
        # ...and the parent finishing promotes it for real on the next tick.
        kb.claim_task(conn, parent)
        kb.complete_task(conn, parent, summary="done")
        kb.recompute_ready(conn)
        assert kb.get_task(conn, child).status == "ready"


def test_time_never_wakes_an_event_park(kanban_home):
    tid = _park("waiting on a human decision", reason="QUARANTINED, no timer")
    with kbc.connect() as conn:
        assert kb.get_task(conn, tid).scheduled_until is None
        conn.execute("UPDATE tasks SET created_at = ? WHERE id = ?", (int(time.time()) - 86400 * 30, tid))
        for _ in range(3):
            assert kb.recompute_ready(conn) == 0
        assert kb.get_task(conn, tid).status == "scheduled"


def test_an_explicit_unblock_clears_the_deadline(kanban_home):
    tid = _park("unblocked by hand", until=_iso(3600))
    with kbc.connect() as conn:
        assert kb.unblock_task(conn, tid) is True
        task = kb.get_task(conn, tid)
        assert task.status in ("ready", "todo")
        assert task.scheduled_until is None
        # A re-park without a deadline must not inherit the old one.
        kb.schedule_task(conn, tid, reason="event park")
        assert kb.get_task(conn, tid).scheduled_until is None


def test_the_wake_is_idempotent_across_ticks(kanban_home):
    tid = _park("wake once", until=_iso(-60))
    with kbc.connect() as conn:
        conn.execute("UPDATE tasks SET scheduled_until = ? WHERE id = ?", (int(time.time()) - 60, tid))
        kb.recompute_ready(conn)
        first = [p for k, p in _events(conn, tid) if p.get("reason") == "scheduled deadline elapsed"]
        kb.recompute_ready(conn)
        kb.recompute_ready(conn)
        second = [p for k, p in _events(conn, tid) if p.get("reason") == "scheduled deadline elapsed"]
        assert len(first) == 1 == len(second)


# ------------------------------------------------------- legacy board migration


def test_legacy_board_arms_existing_parks_from_their_markers(kanban_home):
    db = kanban_home / "kanban.db"
    marker = _iso(3 * 3600)
    with kbc.connect() as conn:
        armed = kb.create_task(conn, title="marker park", assignee="hermes-worker")
        kb.schedule_task(conn, armed, reason=f"SCHEDULED_UNTIL={marker}")
        eventless = kb.create_task(conn, title="prose park", assignee="hermes-worker")
        kb.schedule_task(conn, eventless, reason="waiting on @hermes, no deadline")
        word = kb.create_task(conn, title="never park", assignee="hermes-worker")
        kb.schedule_task(conn, word, reason="parked by hand")
        # A legacy board can hold a marker the grammar cannot read (the old
        # contract accepted any text). Write one the way old code did: the
        # reason lives on the ``scheduled`` event, the column does not exist.
        conn.execute(
            "UPDATE task_events SET payload = json_set(payload, '$.reason', ?)"
            " WHERE task_id = ? AND kind = 'scheduled'",
            ("SCHEDULED_UNTIL=never", word),
        )

    # Simulate a board written before the column existed.
    import sqlite3

    raw = sqlite3.connect(db)
    raw.execute("ALTER TABLE tasks DROP COLUMN scheduled_until")
    raw.commit()
    raw.close()
    assert "scheduled_until" not in {
        r[1] for r in sqlite3.connect(db).execute("PRAGMA table_info(tasks)")
    }

    with kbc.connect() as conn:  # opening a legacy board migrates it
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(tasks)")}
        assert "scheduled_until" in cols
        assert kb.get_task(conn, armed).scheduled_until is not None
        assert kb.get_task(conn, eventless).scheduled_until is None
        # An unparseable marker is NOT an error at upgrade time: the park keeps
        # its previous (manual) semantics rather than being woken at random.
        assert kb.get_task(conn, word).scheduled_until is None

    with kbc.connect() as conn:  # idempotent reopen
        assert kb.get_task(conn, armed).scheduled_until is not None
        assert kb.get_task(conn, word).scheduled_until is None


# ------------------------------------------------------------------ surfaces


def test_the_deadline_is_projected_to_readers(kanban_home):
    import dataclasses

    tid = _park("visible deadline", until=_iso(600))
    with kbc.connect() as conn:
        task = kb.get_task(conn, tid)
        assert task is not None
        # What ``kanban show --json`` prints for the card.
        assert dataclasses.asdict(task)["scheduled_until"] == task.scheduled_until
    # The same value reaches the dispatcher's own read of the row.
    with kbc.connect() as conn:
        row = conn.execute(
            "SELECT scheduled_until FROM tasks WHERE id = ?", (tid,)
        ).fetchone()
        assert row["scheduled_until"] == task.scheduled_until


def test_the_schedule_tool_accepts_until_and_refuses_an_unreadable_one(kanban_home):
    from tools import kanban_tools as kt

    with kbc.connect() as conn:
        good = kb.create_task(conn, title="tool until", assignee="hermes-worker")
        bad = kb.create_task(conn, title="tool bad until", assignee="hermes-worker")

    out = kt._handle_schedule({"task_id": good, "until": _iso(1800), "reason": "tool park"})
    assert "scheduled" in out
    with kbc.connect() as conn:
        assert kb.get_task(conn, good).scheduled_until is not None
        assert kb.get_task(conn, good).status == "scheduled"

    try:
        rejected = kt._handle_schedule({"task_id": bad, "until": "tomorrow-ish"})
    except Exception as exc:  # _Reject surfaces as the tool's error payload
        rejected = str(exc)
    assert "unparseable until" in rejected
    with kbc.connect() as conn:
        assert kb.get_task(conn, bad).status != "scheduled"
        assert kb.get_task(conn, bad).scheduled_until is None


def test_the_tool_schema_advertises_until(kanban_home):
    from tools.kanban_tools_schemas import KANBAN_SCHEDULE_SCHEMA

    params = KANBAN_SCHEDULE_SCHEMA["parameters"]
    props = params["properties"]
    assert "until" in props
    assert "ISO8601" in props["until"]["description"]
    # A park without a deadline must stay legal — event-parks are the majority.
    assert "until" not in params.get("required", [])
