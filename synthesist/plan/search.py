"""BFS-based plan search over the transition graph.

Pure functions — no side effects, no arcengine imports.
"""

from __future__ import annotations

from synthesist.actions import Action, complex_action, simple
from synthesist.model.graph import TransitionGraph


def plan_next(
    graph: TransitionGraph,
    current_hash: str,
    available: tuple[str, ...],
) -> Action | None:
    """Return the first action toward a goal-adjacent state, using BFS.

    Goal-adjacent means: a state reachable via edges whose effect is
    LEVEL_UP or WIN.

    Args:
        graph:        Transition graph built during the current game.
        current_hash: Hash of the current state.
        available:    Action names available right now.

    Returns:
        The first ``Action`` on the shortest path, or None if no path found.
    """
    available_set = set(available) - {"RESET"}

    def goal_predicate(h: str) -> bool:
        # A node is a goal if any incoming edge to it has a productive effect.
        # We look at all edges and check if any leads to h with LEVEL_UP/WIN.
        for (_, _ak), edge in graph._edges.items():  # noqa: SLF001
            if edge.to_hash == h and edge.effect in ("LEVEL_UP", "WIN"):
                return True
        return False

    path = graph.bfs(current_hash, goal_predicate)
    if path is None or not path:
        return None

    first_action = path[0]

    # Validate the action is currently available
    if first_action not in available_set:
        return None

    # Convert action name to Action object
    if first_action == "ACTION6":
        # For ACTION6, we don't know coordinates from the plan alone;
        # return None so the caller falls back to coord probing.
        return None

    return simple(first_action)


def plan_next_toward_frontier(
    graph: TransitionGraph,
    current_hash: str,
    available: tuple[str, ...],
) -> Action | None:
    """Return the first action toward the nearest unexplored frontier state.

    A frontier state is one that has been reached before but not all its
    available actions have been tried.

    Args:
        graph:        Transition graph built during the current game.
        current_hash: Hash of the current state.
        available:    Action names available right now.

    Returns:
        First ``Action`` toward the frontier, or None.
    """
    available_set = set(available) - {"RESET"}

    # All states that have outgoing edges (have been visited as sources)
    visited_hashes = set(graph._tried.keys())  # noqa: SLF001

    def frontier_predicate(h: str) -> bool:
        """True for visited states that still have untried edges."""
        if h not in visited_hashes:
            return False
        tried = graph._tried.get(h, set())  # noqa: SLF001
        # A frontier exists if there are actions not yet tried
        return len(tried) < 7  # at most 7 non-RESET actions

    path = graph.bfs(current_hash, frontier_predicate)
    if path is None or not path:
        return None

    first_action = path[0]
    if first_action not in available_set:
        return None
    if first_action == "ACTION6":
        return None
    return simple(first_action)


def action_from_name(name: str, x: int | None = None, y: int | None = None) -> Action:
    """Convert an action name + optional coords to an ``Action`` object.

    Args:
        name: Action name string.
        x:    Column coordinate (ACTION6 only).
        y:    Row coordinate (ACTION6 only).

    Returns:
        Corresponding ``Action``.
    """
    if name == "ACTION6":
        if x is None or y is None:
            raise ValueError("ACTION6 requires x and y")
        return complex_action(x, y)
    return simple(name)
