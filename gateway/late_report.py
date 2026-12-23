"""Tell a Bot Chat how late a queued cron report reached it.

A report waits in the target's FIFO behind whatever that chat is doing. Its text is fixed when the
run emits it, so an hours-old copy used to read exactly like a live alert. The producer stamps the
run time in the header (``cron.scheduler_delivery.bot_chat_message``); only the start of the turn
knows the wait, so the note is added there. The stored admission, its digest and the delivery
receipt keep the producer's exact text.
"""
from datetime import datetime
import re

from session_rules.turns import is_inbound_bot_delivery_id

# Shorter waits are ordinary queueing, not staleness.
LATE_AFTER_SECONDS = 600
_HEADER = re.compile(r'\A\[Cronjob "[^\n]*" output \(execution [^\s)]+\), run at (\S+) — [^\n]*\]\n')


def _duration(seconds):
    hours, minutes = divmod(int(seconds) // 60, 60)
    return f'{hours}h {minutes:02d}m' if hours else f'{minutes}m'


def note_late_report(text, request_id, *, now=None):
    """*text* with a one-line lateness note under its cron header, or *text* unchanged when it is
    not a stamped cron delivery, is on time, or its stamp cannot be read."""
    if not isinstance(text, str) or not is_inbound_bot_delivery_id(request_id):
        return text
    header = _HEADER.match(text)
    if header is None:
        return text
    try:
        ran_at = datetime.fromisoformat(header[1])
        if now is None:
            from hermes_time import now as hermes_now
            now = hermes_now()
        waited = (now - ran_at).total_seconds()
    except (TypeError, ValueError):  # unreadable or naive stamp: the header still shows it
        return text
    if waited < LATE_AFTER_SECONDS:
        return text
    note = (f'[Late delivery: this chat received it at {now.isoformat(timespec="seconds")}, '
            f'{_duration(waited)} after the run. Check the current state before acting on it.]\n')
    return text[:header.end()] + note + text[header.end():]
