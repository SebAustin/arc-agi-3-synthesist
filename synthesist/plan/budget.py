"""Budget management: per-level action counts and global wall-clock deadline.

No arcengine imports, no side effects.
"""

from __future__ import annotations

import time


class Budget:
    """Track per-level action budget and global deadline.

    Attributes:
        max_actions_per_level: Maximum actions allowed before forcing RESET.
        deadline_seconds:      Wall-clock seconds from construction until the
                               global deadline (total budget).
        safety_margin_seconds: Seconds before the true deadline to start
                               treating the deadline as reached (default 300).
    """

    def __init__(
        self,
        max_actions_per_level: int = 120,
        deadline_seconds: float = 32_400.0,
        safety_margin_seconds: float = 300.0,
    ) -> None:
        self.max_actions_per_level = max_actions_per_level
        self._deadline_seconds = deadline_seconds
        self._safety_margin = safety_margin_seconds
        self._start_time: float = time.monotonic()
        self._level_actions: int = 0

    # ------------------------------------------------------------------
    # Per-level counters
    # ------------------------------------------------------------------

    def note_action(self) -> None:
        """Increment the per-level action counter.  Call once per action taken."""
        self._level_actions += 1

    def note_level_up(self) -> None:
        """Reset the per-level counter when a new level begins."""
        self._level_actions = 0

    def level_exhausted(self) -> bool:
        """True when the per-level budget has been reached."""
        return self._level_actions >= self.max_actions_per_level

    # ------------------------------------------------------------------
    # Global deadline
    # ------------------------------------------------------------------

    def elapsed(self) -> float:
        """Seconds elapsed since this Budget was created."""
        return time.monotonic() - self._start_time

    def remaining(self) -> float:
        """Seconds remaining before the deadline (may be negative)."""
        return self._deadline_seconds - self.elapsed()

    def near_deadline(self) -> bool:
        """True when within ``safety_margin_seconds`` of the deadline."""
        return self.remaining() <= self._safety_margin

    # ------------------------------------------------------------------
    # Diagnostic
    # ------------------------------------------------------------------

    def level_action_count(self) -> int:
        """Current per-level action counter value."""
        return self._level_actions

    def reset_level(self) -> None:
        """Alias for note_level_up — explicit reset for clarity."""
        self._level_actions = 0
