"""The terminal tool description must steer waits-on-async-work to background/notify (t_43965e6a).

Origin case (t_6475ee4e / correction t_7f41afd2, store-verified): the old sentence
"to wait a fixed time, sleep in the foreground, never a background or polling loop" ships in
every agent's tool contract every turn and read as a general authorization for a foreground
park (`sleep 120; peer status …`) even when the wait was on someone else's async work — the
competing contract won against the loaded skill rule. The foreground-sleep-guard plugin now
BLOCKS that shape (R1/R2/R3); the description must not bless in the same breath what the
enforcement layer vetoes. Decided wording:
~/atlasclaw/artifacts/foreground-sleep-guard-t6475ee4e-20261225/DECISION-core-terminal-wording.md
"""

from tools.terminal_tool import TERMINAL_TOOL_DESCRIPTION


def test_ambiguous_blanket_sleep_authorization_is_gone():
    assert "to wait a fixed time, sleep in the foreground" not in TERMINAL_TOOL_DESCRIPTION


def test_short_fixed_wait_scope_is_stated():
    lowered = TERMINAL_TOOL_DESCRIPTION.lower()
    assert "short fixed wait" in lowered
    assert "settle" in lowered and "cooldown" in lowered


def test_waits_on_async_work_are_routed_to_background_and_notify():
    assert "WAITING ON" in TERMINAL_TOOL_DESCRIPTION
    assert "background=true" in TERMINAL_TOOL_DESCRIPTION
    assert "notify=true" in TERMINAL_TOOL_DESCRIPTION
    assert "process_manage" in TERMINAL_TOOL_DESCRIPTION


def test_true_original_meaning_survives_no_fake_background_polling():
    # The sentence's genuine point stays: health-check servers separately, jobs via process_manage.
    assert "Health-check background servers separately" in TERMINAL_TOOL_DESCRIPTION
    assert "Trust the result's" in TERMINAL_TOOL_DESCRIPTION
