"""BFS-based plan search over the transition graph.

Pure functions — no side effects, no arcengine imports.
"""

from __future__ import annotations

from synthesist.actions import Action, complex_action, simple
from synthesist.model.graph import TransitionGraph
from synthesist.model.hypotheses import ActionModel

# Maximum number of non-RESET actions the agent knows about.
# Used by the legacy frontier predicate only.
_MAX_NON_RESET_ACTIONS: int = 7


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


def _is_dead_state(graph: TransitionGraph, state_hash: str) -> bool:
    """Return True when every observed outgoing edge from this state is a no-op.

    A dead state is one where all known actions produced only NULL effects.
    We require at least one observed edge before declaring a state dead.

    Args:
        graph:      The transition graph.
        state_hash: The state to test.

    Returns:
        True if all outgoing edges are NULL-effect and at least one edge exists.
    """
    effects = graph.all_edge_effects_for_state(state_hash)
    if not effects:
        return False  # no information yet — not dead
    return all(e == "NULL" for e in effects)


def _frontier_score(
    state_hash: str,
    graph: TransitionGraph,
    action_model: ActionModel,
    all_action_names: frozenset[str],
) -> float:
    """Score a frontier state for exploration priority.

    Higher scores are preferred.  The score combines:
    - +5.0 for each untried action with a known goal signal (LEVEL_UP/WIN)
    - +2.0 for each untried action that is productive (has any non-NULL effect)
    - +0.5 per untried action (basic exploration incentive)

    Args:
        state_hash:       Hash of the candidate frontier state.
        graph:            Transition graph.
        action_model:     Per-game empirical effect model.
        all_action_names: Full set of non-RESET action names known to exist.

    Returns:
        Non-negative float; 0.0 for states with no useful signal.
    """
    tried = graph.tried_actions(state_hash)
    untried = all_action_names - tried

    score = 0.0
    for name in untried:
        if name == "RESET":
            continue
        score += 0.5  # basic untried bonus
        if action_model.has_goal_signal(name):
            score += 5.0
        elif action_model.effect_class(name) not in ("NULL", "GAME_OVER"):
            score += 2.0

    return score


def plan_next_toward_frontier(
    graph: TransitionGraph,
    current_hash: str,
    available: tuple[str, ...],
    action_model: ActionModel | None = None,
) -> Action | None:
    """Return the first action toward the most promising unexplored frontier state.

    A frontier state is one that has been reached before but still has untried
    non-RESET actions.  Fully-explored states (all known actions tried) with
    nothing but NULL effects are excluded; states that have untried actions are
    always considered — even if every *tried* action produced NULL, the untried
    actions may still lead somewhere useful.

    The path to the chosen frontier is computed via
    :py:meth:`~synthesist.model.graph.TransitionGraph.bfs_path_to`, which
    guarantees the shortest known-edge path.

    When ``action_model`` is provided, frontier candidates are ranked by a
    heuristic that prefers states with untried productive actions and/or goal
    signals (actions that ever produced LEVEL_UP/WIN). Without an action model
    the original simple predicate (any untried action) is used.

    Args:
        graph:        Transition graph built during the current game.
        current_hash: Hash of the current state.
        available:    Action names available right now.
        action_model: Optional per-game action-effect model for heuristic ranking.

    Returns:
        First ``Action`` toward the best frontier state, or None if none reachable.
    """
    available_set = set(available) - {"RESET"}
    if not available_set:
        return None

    # Collect all state hashes that have been recorded as sources
    visited_hashes: set[str] = set(graph._tried.keys())  # noqa: SLF001

    # All known non-RESET action names (for untried computation)
    all_action_names: frozenset[str] = frozenset(ak for (_, ak) in graph._edges if ak != "RESET")
    if not all_action_names:
        all_action_names = frozenset(a for a in available if a != "RESET")

    def is_useful_frontier(h: str) -> bool:
        """True for reachable visited states that still have untried actions.

        A state is a frontier whenever there exist known action names that have
        not yet been tried from it — regardless of whether all *tried* edges
        produced NULL.  Fully-explored null-only states return False (no untried
        actions remain).

        Excludes ``current_hash`` so BFS always navigates *away* from here.
        """
        if h == current_hash:
            return False  # don't treat the current position as a destination
        if h not in visited_hashes:
            return False
        tried = graph.tried_actions(h)
        return bool(all_action_names - tried)

    # Collect all frontier candidates reachable from current state
    if action_model is not None:
        # Heuristic: find ALL frontier states via BFS, rank them, pick best
        candidate_hashes = _find_frontier_candidates(graph, current_hash, is_useful_frontier)
        if not candidate_hashes:
            return None

        # Rank candidates by heuristic score (descending)
        scored: list[tuple[float, str]] = [
            (_frontier_score(h, graph, action_model, all_action_names), h) for h in candidate_hashes
        ]
        scored.sort(key=lambda t: t[0], reverse=True)

        for score, best_hash in scored:
            if score <= 0.0:
                break  # no useful signal in remaining candidates
            # Compute shortest path to this specific frontier via bfs_path_to
            path = graph.bfs_path_to(current_hash, best_hash)
            if path is None or not path:
                continue  # already at frontier or no path — skip
            first_action = path[0]
            if first_action not in available_set or first_action == "ACTION6":
                continue
            return simple(first_action)

        return None

    # Fallback: original simple BFS to nearest frontier
    bfs_path = graph.bfs(current_hash, is_useful_frontier)
    if bfs_path is None or not bfs_path:
        return None

    first_action = bfs_path[0]
    if first_action not in available_set:
        return None
    if first_action == "ACTION6":
        return None
    return simple(first_action)


def _find_frontier_candidates(
    graph: TransitionGraph,
    from_hash: str,
    frontier_predicate: object,
) -> list[str]:
    """Collect all frontier state hashes reachable from ``from_hash`` via BFS.

    Unlike :py:meth:`~synthesist.model.graph.TransitionGraph.bfs` (which stops
    at the first match), this visits the entire reachable subgraph and returns
    every node satisfying ``frontier_predicate``.  Paths are not stored here;
    callers use :py:meth:`~synthesist.model.graph.TransitionGraph.bfs_path_to`
    to retrieve the shortest path to a specific candidate after ranking.

    Args:
        graph:              Transition graph.
        from_hash:          Starting state hash.
        frontier_predicate: Callable ``(state_hash: str) -> bool``.

    Returns:
        List of frontier state hashes reachable from ``from_hash``.
    """
    from collections import defaultdict, deque

    predicate = frontier_predicate  # mypy: callable

    # Build adjacency from known edges
    adj: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for (fh, ak), edge in graph._edges.items():
        adj[fh].append((ak, edge.to_hash))

    visited: set[str] = {from_hash}
    queue: deque[str] = deque([from_hash])
    results: list[str] = []

    while queue:
        current = queue.popleft()
        for _action_key, next_hash in adj.get(current, []):
            if next_hash in visited:
                continue
            visited.add(next_hash)
            if predicate(next_hash):  # type: ignore[operator]
                results.append(next_hash)
            queue.append(next_hash)

    return results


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
