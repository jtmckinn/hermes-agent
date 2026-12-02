"""Ephemeral binding of an executing inbound Bot Chat request across compaction."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any

from session_rules.turns import ACTIVE_INBOUND_REQUEST_KEY, is_inbound_bot_delivery_id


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
    try:
        yield _strip_active_request_stamp
    finally:
        if stamped is not None:
            stamped.pop(ACTIVE_INBOUND_REQUEST_KEY, None)
