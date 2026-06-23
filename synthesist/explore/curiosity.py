"""Curiosity-driven action ranking.

Scores available actions by novelty and historical productivity so the
agent prefers unexplored or effective actions over confirmed no-ops.

Pure functions — no side effects, no arcengine imports.
"""

from __future__ import annotations

import random

from synthesist.actions import Action, complex_action, reset, simple
from synthesist.explore.coord_probe import DEFAULT_K, salient_coordinates
from synthesist.model.graph import TransitionGraph
from synthesist.model.hypotheses import ActionModel
from synthesist.observation import Observation
from synthesist.perception.diff import ChangedCells
from synthesist.perception.segment import Object

# Effect score weights: higher = more interesting to explore next
_EFFECT_SCORE: dict[str, float] = {
    "WIN": 10.0,
    "LEVEL_UP": 8.0,
    "CHANGED": 4.0,
    "NULL": 0.5,
    "GAME_OVER": 0.1,
}


def _action_score(
    action_name: str,
    action_model: ActionModel,
    graph: TransitionGraph,
    current_hash: str,
    rng: random.Random,
) -> float:
    """Compute a novelty + productivity score for a single action name.

    Args:
        action_name:   Name of the action to score.
        action_model:  Per-game empirical effect model.
        graph:         Transition graph.
        current_hash:  Hash of the current state.
        rng:           Seeded RNG for tie-breaking.

    Returns:
        Float score (higher = preferred).
    """
    # Unseen actions (from this state) get an exploration bonus
    if not graph.is_known(current_hash, action_name):
        obs_count = action_model.total_observations(action_name)
        if obs_count == 0:
            # Never seen at all — baseline novelty pull
            return 3.0 + rng.uniform(0, 0.01)
        # Seen elsewhere but not from this state-context
        base_no_edge = 2.0
        # Boost actions with a goal signal even without a local edge
        if action_model.has_goal_signal(action_name):
            base_no_edge += 5.0
        return base_no_edge + rng.uniform(0, 0.01)

    # Known edge from here — score by observed effect
    edge = graph.get_edge(current_hash, action_name)
    base = _EFFECT_SCORE.get(edge.effect if edge else "NULL", 0.5)

    # Demote confirmed no-ops strongly
    if action_model.is_confirmed_noop(action_name):
        return 0.1 + rng.uniform(0, 0.001)

    # Boost actions that carried goal signals in the past
    if action_model.has_goal_signal(action_name):
        base += 3.0

    return base + rng.uniform(0, 0.01)


def rank_actions(
    observation: Observation,
    action_model: ActionModel,
    graph: TransitionGraph,
    current_hash: str,
    objects: list[Object],
    changed_cells: ChangedCells,
    rng: random.Random,
    k: int = DEFAULT_K,
) -> list[Action]:
    """Return available actions ranked by curiosity score (best first).

    ACTION6 candidates are expanded into individual (x, y) probes drawn from
    salient coordinates.  If no salient coordinates can be produced the whole
    ACTION6 family is omitted.

    A confirmed no-op is never placed ahead of a non-noop unless it is the
    only option.

    Args:
        observation:   Current environment observation.
        action_model:  Per-game empirical effect model.
        graph:         Transition graph for the current game.
        current_hash:  Hash of the current grid state.
        objects:       Segmented objects in the current grid.
        changed_cells: Cells changed since the previous frame.
        rng:           Seeded random instance for tie-breaking.
        k:             Max salient coordinates for ACTION6 expansion.

    Returns:
        Ranked list of ``Action`` objects, best first.  Never empty if any
        action is available; falls back to ``reset()`` if ``available`` is empty.
    """
    available = observation.available
    if not available:
        return [reset()]

    scored: list[tuple[float, Action]] = []

    for name in available:
        if name == "RESET":
            # RESET is only used explicitly; never ranked here
            continue
        if name == "ACTION6":
            # Expand to salient coordinate probes
            coords = salient_coordinates(observation.grid, objects, changed_cells, k=k)
            if not coords:
                # No salient coords — skip ACTION6
                continue
            for x, y in coords:
                act = complex_action(x, y)
                # Score ACTION6 by its aggregate action-model record
                score = _action_score("ACTION6", action_model, graph, current_hash, rng)
                # Slight variation per coordinate to break ties meaningfully
                score += rng.uniform(0, 0.001)
                scored.append((score, act))
        else:
            score = _action_score(name, action_model, graph, current_hash, rng)
            scored.append((score, simple(name)))

    if not scored:
        return [reset()]

    # Sort descending by score
    scored.sort(key=lambda t: t[0], reverse=True)

    # Ensure confirmed no-ops come last if any better action exists
    noop_acts = [(s, a) for s, a in scored if action_model.is_confirmed_noop(a.name)]
    good_acts = [(s, a) for s, a in scored if not action_model.is_confirmed_noop(a.name)]

    ordered = good_acts + noop_acts
    return [a for _, a in ordered]
