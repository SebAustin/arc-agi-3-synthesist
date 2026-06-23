"""In-memory cache of winning action sequences per (game, level).

No arcengine imports, no disk I/O, no side effects beyond instance state.
"""

from __future__ import annotations

from synthesist.actions import Action


class SolutionCache:
    """Record and replay winning action sequences.

    The cache is scoped to a single game agent instance and lives only in
    RAM — consistent with FR-13 (no cross-session persistence).

    The ``Action`` objects stored here are immutable (frozen dataclass) so
    returned sequences are safe to reuse without copying.
    """

    def __init__(self) -> None:
        # level_index -> list of Action objects that led to LEVEL_UP/WIN
        self._sequences: dict[int, list[Action]] = {}
        # Accumulated actions for the current attempt
        self._current_sequence: list[Action] = []
        # Replay pointer: index into best_known_sequence for current level
        self._replay_pointer: dict[int, int] = {}

    def record_action(self, action: Action) -> None:
        """Append ``action`` to the current attempt's accumulation buffer.

        Should be called for every action taken during exploration.

        Args:
            action: The action just chosen.
        """
        self._current_sequence.append(action)

    def commit_level(self, level_index: int) -> None:
        """Commit the current accumulation buffer as a winning sequence.

        Call this when a LEVEL_UP or WIN is observed.  The sequence is stored
        only if it is shorter than any existing sequence for this level.

        Args:
            level_index: Zero-based level index for which the sequence succeeded.
        """
        new_seq = list(self._current_sequence)
        existing = self._sequences.get(level_index)
        if existing is None or len(new_seq) < len(existing):
            self._sequences[level_index] = new_seq
        # Reset accumulation buffer for the next level attempt
        self._current_sequence = []

    def reset_attempt(self) -> None:
        """Discard the current attempt's accumulation buffer (on RESET/GAME_OVER)."""
        self._current_sequence = []

    def best_known_sequence(self, level_index: int) -> list[Action] | None:
        """Return the shortest known winning sequence for this level, or None.

        Args:
            level_index: Zero-based index of the target level.

        Returns:
            Immutable list of ``Action`` objects (safe to iterate), or None.
        """
        return self._sequences.get(level_index)

    def start_replay(self, level_index: int) -> None:
        """Reset the replay pointer for ``level_index`` to position 0."""
        self._replay_pointer[level_index] = 0

    def next_replay_action(self, level_index: int) -> Action | None:
        """Return the next action in the replay sequence, advancing the pointer.

        Returns None when the sequence is exhausted or unknown.

        Args:
            level_index: Zero-based level index being replayed.
        """
        seq = self._sequences.get(level_index)
        if seq is None:
            return None
        ptr = self._replay_pointer.get(level_index, 0)
        if ptr >= len(seq):
            return None
        self._replay_pointer[level_index] = ptr + 1
        return seq[ptr]

    def is_replaying(self, level_index: int) -> bool:
        """True if a replay is active and not yet exhausted for ``level_index``."""
        seq = self._sequences.get(level_index)
        if seq is None:
            return False
        ptr = self._replay_pointer.get(level_index, -1)
        return 0 <= ptr < len(seq)
