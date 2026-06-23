"""Goal-proximity heuristic for guiding the planner.

Produces a scalar score estimating how close the current observation is to
triggering a level-up or win, based on patterns recorded in the action model.

Pure functions — no side effects, no arcengine imports.
"""

from __future__ import annotations

from synthesist.model.hypotheses import ActionModel
from synthesist.observation import Observation


def goal_score(observation: Observation, action_model: ActionModel) -> float:
    """Return a heuristic score estimating proximity to a goal state.

    Higher scores indicate the agent is more likely to achieve a level-up or
    win from the current observation.

    The score is:
    - +5.0 if any action with a recorded goal signal (LEVEL_UP/WIN) is
      currently available.
    - +2.0 for each productive (non-null) action in ``available``.
    - Fractional bonus based on the fraction of actions with positive history.

    Args:
        observation:  Current environment snapshot.
        action_model: Per-game empirical effect model.

    Returns:
        Non-negative float; 0.0 when no useful signal exists.
    """
    available = observation.available
    if not available:
        return 0.0

    score = 0.0
    productive_count = 0

    for name in available:
        if name == "RESET":
            continue
        if action_model.has_goal_signal(name):
            score += 5.0
        effect = action_model.effect_class(name)
        if effect not in ("NULL", "GAME_OVER"):
            score += 2.0
            productive_count += 1

    non_reset = [a for a in available if a != "RESET"]
    if non_reset:
        score += productive_count / len(non_reset)

    return score
