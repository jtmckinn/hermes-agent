"""A nonspawnable skip must reach the CREATOR, not only the periodic census (t_b551beb0).

The dispatcher buckets a card whose assignee names no spawnable profile as
``skipped_nonspawnable`` and writes one board event for it (#122422), but until now
the kind was claimed by nothing and formatted by nothing: the card sat ``ready``
forever, telemetry green, and only the hours-later liveness census surfaced it —
never the session that created the card. Contract proven here: the event is a
claimed terminal kind, it renders a ping naming the offending assignee, it wakes
the origin session with actionable wording, it is classified as infrastructure
attention (diagnostic), and the cursor dedup means one delivery per condition.
"""
import asyncio

from gateway.config import Platform
from gateway.run import GatewayRunner
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_notify as kbn


class RecordingAdapter:
    def __init__(self):
        self.sent = []
        self.handled = []

    async def send(self, chat_id, text, metadata=None):
        self.sent.append({"chat_id": chat_id, "text": text, "metadata": metadata or {}})

    async def handle_message(self, event):
        self.handled.append(event)
        event._gateway_accepted = True


async def _run_one_tick(monkeypatch, runner):
    real_sleep = asyncio.sleep

    async def fake_sleep(delay):
        if delay == 5:
            return
        runner._running = False
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    await runner._kanban_notifier_watcher(interval=1)


def _runner(adapter):
    runner = GatewayRunner.__new__(GatewayRunner)
    runner._running = True
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner._kanban_sub_fail_counts = {}
    runner._kanban_dispatcher_lock_handle = object()
    return runner


def _create_dead_card(delivery_mode, assignee="ghost-profile"):
    conn = kbc.connect()
    try:
        task_id = kb.create_task(
            conn,
            title="card filed against a chat handle",
            assignee=assignee,
            session_id="agent:main:telegram:thread:chat-1:topic-7",
        )
        kbn.add_notify_sub(
            conn,
            task_id=task_id,
            platform="telegram",
            chat_id="chat-1",
            thread_id="topic-7",
            chat_type="thread",
            delivery_mode=delivery_mode,
            delivery_metadata={"thread_id": "topic-7", "chat_type": "thread"},
        )
        # The dispatcher's own one-shot diagnostic event (kanban_db_dispatch
        # writes exactly this shape when it buckets the card).
        kb._append_event(conn, task_id, "skipped_nonspawnable", {"assignee": assignee})
        return task_id
    finally:
        conn.close()


def _unseen(task_id):
    conn = kbc.connect()
    try:
        _, events = kbn.unseen_events_for_sub(
            conn,
            task_id=task_id,
            platform="telegram",
            chat_id="chat-1",
            thread_id="topic-7",
            kinds=["skipped_nonspawnable"],
        )
        return events
    finally:
        conn.close()


def test_nonspawnable_is_claimed_terminal_kind():
    from gateway.kanban_watchers_notifier import TERMINAL_KINDS, _WAKE_KINDS, diagnostic_event

    assert "skipped_nonspawnable" in TERMINAL_KINDS, "notifier never claims the skip event"
    assert "skipped_nonspawnable" in _WAKE_KINDS, "creator is not woken to reassign"

    class _Ev:
        kind = "skipped_nonspawnable"
        payload = {"assignee": "ghost-profile"}

    assert diagnostic_event(_Ev()) is True, "infrastructure attention, not an owner decision"


def test_nonspawnable_notify_wake_names_assignee_and_dedups(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "nonspawn.db"))
    kb.init_db()
    task_id = _create_dead_card("notify+wake")
    adapter = RecordingAdapter()

    asyncio.run(_run_one_tick(monkeypatch, _runner(adapter)))

    assert len(adapter.sent) == 1, "the skip produced no creator ping"
    text = adapter.sent[0]["text"]
    assert task_id in text
    assert "ghost-profile" in text, f"ping must name the offending assignee: {text!r}"
    assert "dispatch" in text.lower()
    assert adapter.sent[0]["metadata"]["thread_id"] == "topic-7"

    assert len(adapter.handled) == 1, "origin session was not woken to act"
    wake = adapter.handled[0]
    assert wake.source.chat_id == "chat-1"
    assert task_id in wake.text
    # Wake wording must be actionable prose, never a raw i18n key leaking through.
    assert "gateway.kanban" not in wake.text
    assert "not a spawnable profile" in wake.text

    # Cursor advanced: a restart replays nothing.
    asyncio.run(_run_one_tick(monkeypatch, _runner(adapter)))
    assert len(adapter.sent) == 1
    assert len(adapter.handled) == 1
    assert _unseen(task_id) == []


def test_nonspawnable_notify_only_has_no_wake(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "nonspawn-notify.db"))
    kb.init_db()
    _create_dead_card("notify")
    adapter = RecordingAdapter()

    asyncio.run(_run_one_tick(monkeypatch, _runner(adapter)))

    assert len(adapter.sent) == 1
    assert adapter.handled == []
