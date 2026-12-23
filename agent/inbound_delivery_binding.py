"""Ephemeral binding of an executing inbound Bot Chat request across compaction."""
from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Any

from session_rules.turns import ACTIVE_INBOUND_REQUEST_KEY, is_inbound_bot_delivery_id

logger = logging.getLogger(__name__)


def _strip_active_request_stamp(rows: Any) -> Any:
    """Remove the in-process request stamp from a compressor result in place."""
    if isinstance(rows, list):
        for row in rows:
            if isinstance(row, dict):
                row.pop(ACTIVE_INBOUND_REQUEST_KEY, None)
    return rows


@contextmanager
def executing_inbound_request_marked(agent: Any, messages: list):
    """Mark this turn's exact inbound delivery row for one ``compress()`` call.

    The row is an ``internal_notification`` that normal tail/in-flight scans skip. The
    stamp makes only the executing request actionable and is stripped on every exit.
    """
    platform_message_id = getattr(agent, "_persist_user_message_platform_id", None)
    stamped = None
    if is_inbound_bot_delivery_id(platform_message_id) and isinstance(messages, list):
        stamped = next(
            (row for row in reversed(messages) if isinstance(row, dict) and row.get("role") == "user"
             and row.get("platform_message_id") == platform_message_id),
            None,
        )
        if stamped is not None:
            stamped[ACTIVE_INBOUND_REQUEST_KEY] = True
        else:
            # This pass will summarise the request away and the turn's reply will be discarded as unbound.
            # Name the in-memory shape so the producing path is identifiable from one occurrence.
            idx = getattr(agent, "_persist_user_message_idx", None)
            row = messages[idx] if isinstance(idx, int) and 0 <= idx < len(messages) else None
            logger.warning(
                "Inbound delivery %s has no in-memory row before compaction (session=%s rows=%d user_rows=%d "
                "carriers=%d bot_rows=%d persist_idx=%s idx_row=%s)",
                str(platform_message_id)[:16], getattr(agent, "session_id", None) or "-", len(messages),
                sum(1 for m in messages if isinstance(m, dict) and m.get("role") == "user"),
                sum(1 for m in messages if isinstance(m, dict) and m.get("_compressed_summary")),
                sum(1 for m in messages if isinstance(m, dict) and is_inbound_bot_delivery_id(m.get("platform_message_id"))),
                idx,
                None if not isinstance(row, dict) else
                f"{row.get('role')}/summary={bool(row.get('_compressed_summary'))}/pmid={str(row.get('platform_message_id'))[:16]}",
            )
    try:
        yield _strip_active_request_stamp
    finally:
        if stamped is not None:
            stamped.pop(ACTIVE_INBOUND_REQUEST_KEY, None)
