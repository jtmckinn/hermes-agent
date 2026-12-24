"""The soft deadline of one capped Kanban run: when it is due, and what the worker is told.

Kept apart from ``agent.run_budget_seconds``. That clock restarts on every turn, so a goal loop or
a retried turn would be warned too late or never; its notice asks for a final deliverable, which
pushes a worker to close unmet work; and it shortens model-wait timeouts, which a card's cap must
not. This one is fixed to the run's own start on the board, the instant the dispatcher kills by.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Mapping, Optional

from hermes_cli.kanban_constants import DEADLINE_PARK_LIMIT, SOFT_DEADLINE_FRACTION

_WAKE_AFTER_SECONDS = 300


@dataclass
class KanbanDeadline:
    started_at: float
    cap_seconds: float
    budget_seconds: float  # the cap, or a smaller ``agent.run_budget_seconds``
    review: bool = False
    goal_mode: bool = False
    parks: int = 0
    delivered: bool = False

    @property
    def soft_at(self) -> float:
        return self.started_at + SOFT_DEADLINE_FRACTION * self.budget_seconds

    def due(self) -> bool:
        return not self.delivered and time.time() >= self.soft_at

    def _exit_step(self) -> str:
        fix = ("If a required fix is already proven, call kanban_request_changes with the findings and what "
               "you did not check. Otherwise ") if self.review else ""
        if self.goal_mode:
            step = ('call kanban_block(kind="needs_input") asking the card\'s owner to resume it, split it or '
                    "raise the cap (kanban_schedule is refused on goal cards).")
        elif self.parks >= DEADLINE_PARK_LIMIT:
            step = (f'call kanban_block(kind="needs_input") with the measured cause: {self.parks} runs in a row '
                    "already parked at this deadline, so another park is not allowed.")
        else:
            until = datetime.fromtimestamp(time.time() + _WAKE_AFTER_SECONDS).astimezone().isoformat(timespec="seconds")
            step = (f'call kanban_schedule(reason="PARTIAL: <the same summary>", until="{until}"); the card then '
                    f"resumes by itself{' as a review' if self.review else ''}. But if this run saved no result the "
                    "next run can build on, or the next step needs a person, call kanban_block with the "
                    "measured cause instead.")
        return fix + step if fix else step[0].upper() + step[1:]

    def notice(self) -> str:
        left = max(0, int(self.started_at + self.cap_seconds - time.time()))
        return (
            f"[SYSTEM NOTICE — soft deadline of this Kanban run] About {left}s of the {int(self.cap_seconds)}s "
            "runtime cap are left; at the cap the run is killed. If the remaining work clearly fits, finish it "
            "normally. Otherwise hand the card over now:\n"
            "1. Stop your background processes and delegates, and save the partial result to a durable path.\n"
            "2. Post one kanban_comment starting with PARTIAL: what is done (with paths), what was not checked, "
            "and the exact next step.\n"
            f"3. {self._exit_step()}\n"
            "4. End your turn. Never call kanban_complete on partial work."
        )


def deadline_from_context(context: Mapping[str, Any], run_budget_seconds: Any = None) -> Optional[KanbanDeadline]:
    """The deadline of the card a worker was launched for; None for an uncapped card, or for a run
    admitted before launches carried its start time."""
    cap, launch = context.get("max_runtime_seconds"), context.get("deadline")
    if not cap or not isinstance(launch, Mapping) or not launch.get("started_at"):
        return None
    budget = run_budget_seconds if isinstance(run_budget_seconds, (int, float)) and run_budget_seconds > 0 else cap
    return KanbanDeadline(
        started_at=float(launch["started_at"]), cap_seconds=float(cap), budget_seconds=float(min(cap, budget)),
        review=launch.get("phase") == "review", goal_mode=bool(context.get("goal_mode")),
        parks=int(launch.get("parks") or 0))


def deadline_of(agent: Any) -> Optional[KanbanDeadline]:
    deadline = getattr(agent, "_kanban_deadline", None)
    return deadline if isinstance(deadline, KanbanDeadline) else None


def with_due_notice(agent: Any, prompt: str) -> str:
    """``prompt`` for a turn that starts past the soft deadline carries the notice itself: a goal
    or retry turn may answer without the tool call the notice otherwise rides on."""
    deadline = deadline_of(agent)
    if deadline is None or not deadline.due():
        return prompt
    deadline.delivered = True
    return f"{prompt}\n\n{deadline.notice()}"
