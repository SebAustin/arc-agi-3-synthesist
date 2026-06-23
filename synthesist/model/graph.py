"""Transition graph: directed state graph keyed on (state_hash, action_name).

Pure Python — no arcengine imports, no side effects.
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass


@dataclass
class Edge:
    """A directed transition in the graph.

    Attributes:
        from_hash:  Hash of the source state.
        action_key: Action name string (e.g. ``"ACTION1"``).
        to_hash:    Hash of the destination state.
        effect:     Effect class string (NULL | CHANGED | LEVEL_UP | WIN | GAME_OVER).
        count:      Number of times this transition has been observed.
    """

    from_hash: str
    action_key: str
    to_hash: str
    effect: str
    count: int = 1


class TransitionGraph:
    """Directed graph of observed world-state transitions.

    Nodes are state hashes; edges are labelled with (action_key, effect).

    All methods are O(1) or O(V+E) worst-case.
    """

    def __init__(self) -> None:
        # (from_hash, action_key) -> Edge
        self._edges: dict[tuple[str, str], Edge] = {}
        # from_hash -> set of action_keys tried
        self._tried: dict[str, set[str]] = defaultdict(set)

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def add(self, from_hash: str, action_key: str, to_hash: str, effect: str) -> None:
        """Record one observed transition.

        If the same (from_hash, action_key) was seen before the to_hash and
        effect from the latest observation overwrite the old values, and the
        visit count is incremented.

        Args:
            from_hash:  Hash of the state before the action.
            action_key: Action name.
            to_hash:    Hash of the state after the action.
            effect:     Observed effect class string.
        """
        key = (from_hash, action_key)
        if key in self._edges:
            existing = self._edges[key]
            self._edges[key] = Edge(
                from_hash=from_hash,
                action_key=action_key,
                to_hash=to_hash,
                effect=effect,
                count=existing.count + 1,
            )
        else:
            self._edges[key] = Edge(
                from_hash=from_hash,
                action_key=action_key,
                to_hash=to_hash,
                effect=effect,
            )
        self._tried[from_hash].add(action_key)

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def is_known(self, from_hash: str, action_key: str) -> bool:
        """Return True if (from_hash, action_key) has been observed at least once."""
        return (from_hash, action_key) in self._edges

    def frontier(self, from_hash: str, available: tuple[str, ...]) -> list[str]:
        """Return available action names NOT yet tried from ``from_hash``.

        Args:
            from_hash: Current state hash.
            available: Tuple of action names available in this state.

        Returns:
            List of untried action names (may be empty).
        """
        tried = self._tried.get(from_hash, set())
        return [a for a in available if a not in tried and a != "RESET"]

    def bfs(
        self,
        from_hash: str,
        goal_predicate: Callable[[str], bool],
    ) -> list[str] | None:
        """BFS over the known graph from ``from_hash`` toward a goal state.

        Args:
            from_hash:       Hash to start searching from.
            goal_predicate:  Returns True for a goal state hash.

        Returns:
            List of action_key strings to follow, or None if no path found.
        """
        if goal_predicate(from_hash):
            return []

        # Build adjacency from edges
        adj: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for (fh, ak), edge in self._edges.items():
            adj[fh].append((ak, edge.to_hash))

        visited: set[str] = {from_hash}
        # Queue items: (current_hash, path_of_action_keys)
        queue: deque[tuple[str, list[str]]] = deque([(from_hash, [])])

        while queue:
            current, path = queue.popleft()
            for action_key, next_hash in adj.get(current, []):
                if next_hash in visited:
                    continue
                new_path = path + [action_key]
                if goal_predicate(next_hash):
                    return new_path
                visited.add(next_hash)
                queue.append((next_hash, new_path))

        return None

    def get_edge(self, from_hash: str, action_key: str) -> Edge | None:
        """Return the edge for (from_hash, action_key), or None."""
        return self._edges.get((from_hash, action_key))

    def node_count(self) -> int:
        """Number of distinct state hashes seen as sources."""
        return len(self._tried)

    def edge_count(self) -> int:
        """Total number of distinct (from_hash, action_key) pairs recorded."""
        return len(self._edges)

    def known_effects(self) -> dict[str, set[str]]:
        """Return mapping action_key -> set of observed effects across all states."""
        result: dict[str, set[str]] = defaultdict(set)
        for (_, ak), edge in self._edges.items():
            result[ak].add(edge.effect)
        return dict(result)

    def bfs_path_to(self, from_hash: str, target_hash: str) -> list[str] | None:
        """BFS shortest path from ``from_hash`` to a specific ``target_hash``.

        Args:
            from_hash:   Hash to start searching from.
            target_hash: Hash of the destination state.

        Returns:
            List of action_key strings forming the shortest path, or None if
            no path exists in the known graph.
        """
        return self.bfs(from_hash, lambda h: h == target_hash)

    def tried_actions(self, state_hash: str) -> frozenset[str]:
        """Return the set of action keys tried from ``state_hash``.

        Args:
            state_hash: State hash to query.

        Returns:
            Frozenset of action keys tried from this state (may be empty).
        """
        return frozenset(self._tried.get(state_hash, set()))

    def all_edge_effects_for_state(self, state_hash: str) -> list[str]:
        """Return the list of observed effects for all outgoing edges of a state.

        Args:
            state_hash: The source state to inspect.

        Returns:
            List of effect strings for every known outgoing edge.
        """
        effects = []
        tried = self._tried.get(state_hash, set())
        for ak in tried:
            edge = self._edges.get((state_hash, ak))
            if edge is not None:
                effects.append(edge.effect)
        return effects
