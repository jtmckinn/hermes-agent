"""Regression: a replay of an ARCHIVED row must not be re-INSERTed either.

Card t_8517f4ef census (2026-12-21, all 22 profile ``state.db`` files on this
host): every duplicate ``(session_id, timestamp)`` group of delivered
``[Cronjob ...`` user messages sits on ``active = 0`` rows — the live
(``active = 1``) transcript holds ZERO duplicate groups in any profile.  The
same ``(session_id, message_uid)`` duplication is far larger than the Bot Chat
slice and is not specific to deliveries: fleet-wide excess copies are
``tool`` 155 302, ``assistant`` 109 970, ``user`` 8 557 — all ``active = 0``.
Every copy carries the SAME ``message_uid`` and timestamp as its first copy at a
distinct AUTOINCREMENT id, interleaved with other rows: repeated re-inserts of
ONE logical message, not N deliveries of it.

``tests/agent/test_flush_uid_reinsert_guard.py`` fixed the re-insert defect for a
replayed message whose uid names an ACTIVE durable row.  ``_active_uid_dedupe``
probes ``active = 1`` only, so once compaction / ``/retry`` replace / a session
reset has archived that row (``active = 0``), the same replay — a warm agent
whose persistence markers were cleared by a marker-stripping recovery
(``agent.session_persistence._db_flush_failed`` "healed" full replay, or
``_db_flush_adopt_compression_tip``, both of which reset the markers) — passes
the guard and lands ANOTHER physical copy.  Under context-pressure saturation
this repeats: pve's owner Bot Chat session carries 23 copies of one delivered
cron payload (ids 71280..71486, one ``message_uid``), 11 168 excess archived
copies in that one session.

This file reproduces the archived-row half of the class end-to-end.
"""

from __future__ import annotations

import os
import sqlite3
from unittest.mock import patch

import pytest

from agent.context_compressor import _DB_PERSISTED_MARKER
from persistence.conversation.messages import ConversationRequest, NewMessage, TranscriptRead, TranscriptView
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_read import conversation, transcript_rows


@pytest.fixture()
def store(tmp_path):
    handle = open_persistence(profile_scope(home=tmp_path))
    yield handle
    handle.close()


def _make_agent(store, tmp_path):
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
        from run_agent import AIAgent

        agent = AIAgent(
            api_key="test-key",
            base_url="https://openrouter.ai/api/v1",
            model="test/model",
            quiet_mode=True,
            session_db=store,
            persistence=store,
            session_id="archived-reinsert-001",
            skip_context_files=True,
            skip_memory=True,
            cwd=str(tmp_path),
        )
    agent._ensure_db_session()
    return agent


def _row_count(store, session_id):
    return len(transcript_rows(store, session_id, TranscriptRead(view=TranscriptView.ALL)))


def _archive_all_rows(store, session_id):
    """The durable state compaction / ``/retry`` replace leaves behind: every row of the
    session archived (``active = 0``), so no uid names an ACTIVE row any more."""
    con = sqlite3.connect(store.scope.profile_dir / "state.db")
    try:
        con.execute("UPDATE messages SET active = 0, compacted = 1 WHERE session_id = ?", (session_id,))
        con.commit()
    finally:
        con.close()


@pytest.mark.parametrize("role", ["user", "assistant"])
def test_archived_row_replay_is_not_reinserted(store, tmp_path, role):
    """The production signature: flush a turn, have its rows archived, then let a
    marker-stripping recovery replay the same in-memory dicts. Zero new rows may land."""
    agent = _make_agent(store, tmp_path)
    sid = agent.session_id

    turn = [
        {"role": "user", "content": "[Cronjob \"watch\" output — scheduled job, not the user.]", "timestamp": 2000.0},
        {"role": "assistant", "content": "reviewed, no action", "timestamp": 2001.0},
    ]
    agent._flush_messages_to_session_db(turn)
    assert _row_count(store, sid) == 2, "one row per message, before archiving"

    _archive_all_rows(store, sid)

    # The warm agent replays the dicts it still holds. A marker-stripping recovery clears
    # `_db_persisted` (and the underscore identity the wire strip removes), leaving the durable
    # uid as the only identity — exactly the shape `_active_uid_dedupe` was built to catch.
    replay = [{k: v for k, v in m.items() if not k.startswith("_")} for m in conversation(store, sid,
            ConversationRequest(view=TranscriptView.ALL, repair_alternation=True))]
    replay = [m for m in replay if m.get("role") == role]
    assert replay, "the archived row must still read back as the tested role"
    assert all(not m.get(_DB_PERSISTED_MARKER) for m in replay)

    before = _row_count(store, sid)
    agent._flush_messages_to_session_db(turn + replay)

    assert _row_count(store, sid) == before, (
        f"replaying an archived {role} row re-INSERTed a physical copy: {before} -> "
        f"{_row_count(store, sid)}"
    )


def test_archived_row_replay_that_changed_still_inserts(store, tmp_path):
    """The fix must stay append-only for real new content: an edited copy of an archived
    message is a different payload and lands."""
    agent = _make_agent(store, tmp_path)
    sid = agent.session_id
    turn = [{"role": "user", "content": "original", "timestamp": 3000.0}]
    agent._flush_messages_to_session_db(turn)
    _archive_all_rows(store, sid)

    edited = {k: v for k, v in conversation(store, sid, ConversationRequest(view=TranscriptView.ALL))[-1].items()
              if not k.startswith("_")}
    edited["content"] = "edited after archiving"
    before = _row_count(store, sid)
    agent._flush_messages_to_session_db([edited])

    assert _row_count(store, sid) == before + 1, "an edited replay must still be stored"
    assert "edited after archiving" in [m["content"] for m in conversation(store, sid)]


def test_no_delivery_is_lost_under_the_replay_saturation_loop(store, tmp_path):
    """Card Do.2 non-loss leg: run the defect's own saturation loop — archived rows, a markerless
    replay of everything already durable, plus one genuinely new delivery — five times.

    Every distinct delivery must land exactly once. Before the fix the loop grows the store by the
    replayed rows too; after it, only the new deliveries appear. Neither outcome may lose one.
    """
    agent = _make_agent(store, tmp_path)
    sid = agent.session_id
    delivered = []
    for i in range(5):
        batch = [{"role": "user", "content": f"[Cronjob daily] alert {i}", "timestamp": 5000.0 + i}]
        if delivered:
            # the saturated replay: everything already durable, handed over again without markers
            batch = [
                {k: v for k, v in row.items() if not k.startswith("_")}
                for row in conversation(store, sid, ConversationRequest(view=TranscriptView.ALL))
            ] + batch
        agent._flush_messages_to_session_db(batch)
        _archive_all_rows(store, sid)
        delivered.append(f"[Cronjob daily] alert {i}")

    stored = [m["content"] for m in conversation(store, sid, ConversationRequest(view=TranscriptView.ALL))]
    for text in delivered:
        assert stored.count(text) == 1, f"delivery lost or duplicated: {text!r} x{stored.count(text)}"


def test_append_batch_reports_an_archived_replay_without_inserting(store, tmp_path):
    """The public contract leg: ``append_batch`` must answer a skipped archived replay with one
    outcome per row (never an exception over a row state it never wrote) and insert nothing.

    ``_append_chunk`` resolves an unwritten restored dict to the newest ACTIVE row of its uid; with the
    row archived there is none, so the outcome must still be well-formed.
    """
    agent = _make_agent(store, tmp_path)
    sid = agent.session_id
    agent._flush_messages_to_session_db([{"role": "user", "content": "durable once", "timestamp": 4000.0}])
    stored = conversation(store, sid, ConversationRequest(view=TranscriptView.ALL))[-1]
    uid = stored["message_uid"]
    assert isinstance(uid, str) and uid

    _archive_all_rows(store, sid)
    before = _row_count(store, sid)

    replay = NewMessage.from_live({**{k: v for k, v in stored.items() if not k.startswith("_")},
                                   "_restored_from_store": True})
    result = store.messages.append_batch(sid, [replay])

    assert len(result.outcomes) == 1, "one outcome per row"
    assert result.outcomes[0].message_uid == uid
    con = sqlite3.connect(store.scope.profile_dir / "state.db")
    try:
        archived_ids = {int(r[0]) for r in con.execute(
            "SELECT id FROM messages WHERE session_id = ? AND active = 0 AND compacted = 1", (sid,))}
    finally:
        con.close()
    assert int(result.outcomes[0].id) in archived_ids, (
        "the skipped replay resolves to the real archived row it was skipped against")
    assert _row_count(store, sid) == before, "the archived replay inserted a second physical copy"


def test_a_message_archived_then_rewound_inserts_again(store, tmp_path):
    """The newest inactive copy decides. An older compaction archive of a message whose LATER copy the user
    rewound is not permission to skip: the restored copy must be stored, or the live transcript loses it."""
    agent = _make_agent(store, tmp_path)
    sid = agent.session_id
    agent._flush_messages_to_session_db([{"role": "user", "content": "asked once", "timestamp": 6000.0}])
    stored = conversation(store, sid, ConversationRequest(view=TranscriptView.ALL))[-1]
    _archive_all_rows(store, sid)
    con = sqlite3.connect(store.scope.profile_dir / "state.db")
    try:
        # A second generation of the same message (what the pre-guard replay stored), then rewound.
        cols = ", ".join(r[1] for r in con.execute("PRAGMA table_info(messages)")
                         if r[1] not in ("id", "active", "compacted", "display_order"))
        con.execute(f"INSERT INTO messages ({cols}, active, compacted) SELECT {cols}, 0, 0 FROM messages "
                    "WHERE session_id = ?", (sid,))
        con.commit()
    finally:
        con.close()

    replay = NewMessage.from_live({**{k: v for k, v in stored.items() if not k.startswith("_")},
                                   "_restored_from_store": True})
    assert store.messages.append_batch(sid, [replay]).inserted == 1
    assert [m["content"] for m in conversation(store, sid)] == ["asked once"]


def test_the_guard_never_walks_the_whole_session(store, tmp_path):
    """Both probes run inside the write lock on every flush that re-hands a stored row, so neither may be planned
    on ``idx_messages_session_id``: that index visits every row the session ever stored."""
    from persistence.sqlite.conversation._store.transcript_repair import _active_uid_dedupe

    agent = _make_agent(store, tmp_path)
    sid = agent.session_id
    agent._flush_messages_to_session_db(
        [{"role": "user", "content": f"m{i}", "timestamp": 7000.0 + i} for i in range(40)])
    held = [{**m, "_restored_from_store": True} for m in (
        {k: v for k, v in row.items() if not k.startswith("_")}
        for row in conversation(store, sid, ConversationRequest(view=TranscriptView.ALL)))]
    con = sqlite3.connect(store.scope.profile_dir / "state.db")
    con.row_factory = sqlite3.Row
    statements = []
    try:
        con.set_trace_callback(statements.append)
        assert len(_active_uid_dedupe(con, sid, held)) == 40
        con.set_trace_callback(None)
        plans = [row["detail"] for sql in statements for row in con.execute("EXPLAIN QUERY PLAN " + sql)]
    finally:
        con.close()
    assert len(statements) == 2
    assert all("idx_messages_session_uid" in p or "idx_messages_session_active" in p for p in plans), plans
