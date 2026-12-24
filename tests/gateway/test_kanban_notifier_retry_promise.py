"""A notice promises a retry only when one follows (t_faeb89d2). The last allowed timeout or crash
used to say "dispatcher will retry" about a card that was already blocked."""
import asyncio

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_notify as kbn
from tests.gateway.test_kanban_notifier import (
    RecordingAdapter,
    _make_runner,
    _run_one_notifier_tick,
    _wake_text,
)

PROMISES = ("will retry", "will be retried", "retried automatically")
GAVE_UP = ("gave_up", {"failures": 2, "error": "elapsed 612s > limit 600s"})


def _notices(tmp_path, monkeypatch, *events):
    """``(pings, wake)`` for one tick that picks up exactly ``events``."""
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "kanban.db"))
    kb.init_db()
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="slow", assignee="worker", session_id="agent:main:telegram:dm:chat-1")
        kbn.add_notify_sub(conn, task_id=tid, platform="telegram", chat_id="chat-1", chat_type="dm",
                           delivery_mode="notify+wake")
        with kb.write_txn(conn):
            for kind, payload in events:
                kb._append_event(conn, tid, kind, payload)
    adapter = RecordingAdapter()
    asyncio.run(_run_one_notifier_tick(monkeypatch, _make_runner(adapter)))
    return " ".join(sent["text"] for sent in adapter.sent), _wake_text(adapter)


@pytest.mark.parametrize("kind", ["timed_out", "crashed"])
@pytest.mark.parametrize("batch", [
    pytest.param([{"will_retry": False}, GAVE_UP], id="both-events"),
    pytest.param([{"will_retry": False}], id="picked-up-alone"),
    pytest.param([None, GAVE_UP], id="written-before-the-field"),
])
def test_no_retry_is_promised_for_a_blocked_card(tmp_path, monkeypatch, kind, batch):
    events = [e if isinstance(e, tuple) else (kind, e) for e in batch]
    for text in _notices(tmp_path, monkeypatch, *events):
        assert not [p for p in PROMISES if p in text], text
        assert "blocked" in text


@pytest.mark.parametrize("kind", ["timed_out", "crashed"])
def test_a_retry_that_follows_is_still_announced(tmp_path, monkeypatch, kind):
    ping, wake = _notices(tmp_path, monkeypatch, (kind, {"will_retry": True, "limit_seconds": 600}))
    assert "will be retried automatically" in ping and "dispatcher will retry" in wake
