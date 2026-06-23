"""Action model: per-game empirical effect distribution for each action.

Pure Python — no arcengine imports, no side effects.
"""

from __future__ import annotations

from collections import Counter

# Effect class names (matching perception/diff.py)
_NOOP_EFFECTS = frozenset({"NULL"})
_PROGRESS_EFFECTS = frozenset({"CHANGED", "LEVEL_UP", "WIN"})


class ActionModel:
    """Track the observed effect distribution for each action.

    Also records which (action_key, effect) pattern preceded a level-up or WIN
    to help the planner focus on productive actions.
    """

    def __init__(self) -> None:
        # action_key -> Counter of effect strings
        self._effects: dict[str, Counter[str]] = {}
        # action_keys that produced a LEVEL_UP or WIN at least once
        self._goal_signals: set[str] = set()

    def record(self, action_key: str, effect: str) -> None:
        """Record one observed (action_key, effect) pair.

        Args:
            action_key: Action name string.
            effect:     Effect class string from ``perception.diff``.
        """
        if action_key not in self._effects:
            self._effects[action_key] = Counter()
        self._effects[action_key][effect] += 1
        if effect in ("LEVEL_UP", "WIN"):
            self._goal_signals.add(action_key)

    def effect_class(self, action_key: str) -> str:
        """Return the most-frequently observed effect for ``action_key``.

        Returns ``"NULL"`` for actions not yet observed.
        """
        counter = self._effects.get(action_key)
        if not counter:
            return "NULL"
        return counter.most_common(1)[0][0]

    def is_confirmed_noop(self, action_key: str) -> bool:
        """True when every observed effect for this action was NULL.

        Requires at least 2 observations to be sure.
        """
        counter = self._effects.get(action_key)
        if not counter:
            return False
        if sum(counter.values()) < 2:
            return False
        return all(e in _NOOP_EFFECTS for e in counter)

    def has_goal_signal(self, action_key: str) -> bool:
        """True if this action ever produced LEVEL_UP or WIN."""
        return action_key in self._goal_signals

    def productive_actions(self, available: tuple[str, ...]) -> list[str]:
        """Return available actions that produced at least one non-null effect.

        Args:
            available: Tuple of action name strings to filter.

        Returns:
            Subset of ``available`` with at least one CHANGED/LEVEL_UP/WIN.
        """
        result = []
        for a in available:
            counter = self._effects.get(a)
            if counter and any(e in _PROGRESS_EFFECTS for e in counter):
                result.append(a)
        return result

    def total_observations(self, action_key: str) -> int:
        """Total number of times this action has been observed."""
        counter = self._effects.get(action_key)
        return sum(counter.values()) if counter else 0

    def all_recorded(self) -> set[str]:
        """Return the set of all action keys that have been recorded at least once."""
        return set(self._effects.keys())
