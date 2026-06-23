"""MockEnvironment — scriptable offline ARC game simulator.

Produces real ``arcengine.FrameData`` objects so the full Synthesist
adapter path is exercised without network access.

Two built-in toy games are provided:
  - ``"toggle"``   A simple action flips cell (0,0); reaching target pattern
                   (all cells == 1) triggers LEVEL_UP.  Two levels.
  - ``"navigate"`` ACTION6 at coordinate (4, 4) advances the level (or any
                   simple action after 3 attempts).  Two levels.

Custom scripts can be passed as ``transitions``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from arcengine import FrameData, GameAction, GameState

# ---------------------------------------------------------------------------
# Script DSL
# ---------------------------------------------------------------------------


@dataclass
class Transition:
    """A scripted response to one (state, action_id) pair.

    Attributes:
        action_id:         The integer id of the triggering GameAction.
        next_state:        GameState after this transition.
        grid:              2-D grid to emit (list of list of int).
        levels_delta:      How much to increment levels_completed (0 or 1).
        available_actions: Action ids available after this transition.
        trigger_any:       If True, match any action_id (wildcard).
    """

    action_id: int
    next_state: GameState
    grid: list[list[int]]
    levels_delta: int = 0
    available_actions: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 4, 5, 6, 7])
    trigger_any: bool = False


# ---------------------------------------------------------------------------
# Game scripts
# ---------------------------------------------------------------------------

_TOGGLE_GRID_0: list[list[int]] = [[0, 0], [0, 0]]
_TOGGLE_GRID_1: list[list[int]] = [[1, 0], [0, 0]]
_TOGGLE_GRID_WIN: list[list[int]] = [[1, 1], [1, 1]]

# Level 0 of "toggle": ACTION1 flips a cell; after 4 presses → LEVEL_UP.
# Level 1 of "toggle": same mechanic → WIN.

_TOGGLE_SCRIPT: dict[int, list[Transition]] = {
    0: [
        # Press ACTION1 three times → grid fills up → then 4th → LEVEL_UP
        Transition(1, GameState.NOT_FINISHED, [[1, 0], [0, 0]]),
        Transition(1, GameState.NOT_FINISHED, [[1, 1], [0, 0]]),
        Transition(1, GameState.NOT_FINISHED, [[1, 1], [1, 0]]),
        Transition(1, GameState.NOT_FINISHED, [[1, 1], [1, 1]], levels_delta=1),
    ],
    1: [
        Transition(1, GameState.NOT_FINISHED, [[1, 0], [0, 0]]),
        Transition(1, GameState.NOT_FINISHED, [[1, 1], [0, 0]]),
        Transition(1, GameState.NOT_FINISHED, [[1, 1], [1, 0]]),
        Transition(1, GameState.WIN, [[1, 1], [1, 1]]),
    ],
}

_NAVIGATE_SCRIPT: dict[int, list[Transition]] = {
    0: [
        # ACTION6 at (4,4) wins level immediately
        Transition(6, GameState.NOT_FINISHED, [[2, 0], [0, 2]], levels_delta=1),
    ],
    1: [
        Transition(6, GameState.WIN, [[3, 3], [3, 3]]),
    ],
}


# ---------------------------------------------------------------------------
# MockEnvironment
# ---------------------------------------------------------------------------


class MockEnvironment:
    """Scriptable offline game environment.

    Produces real ``FrameData`` objects.  The ``step`` method consumes
    scripted transitions in order; any action not matching the current script
    entry is treated as a no-op (same grid, state unchanged).

    Args:
        game_name:   One of ``"toggle"`` or ``"navigate"``, or ``"custom"``.
        transitions: Custom per-level script (overrides ``game_name`` if given).
        win_levels:  Total number of levels in the game.
    """

    def __init__(
        self,
        game_name: str = "toggle",
        transitions: dict[int, list[Transition]] | None = None,
        win_levels: int = 2,
    ) -> None:
        self.game_name = game_name
        self._win_levels = win_levels

        if transitions is not None:
            self._script = transitions
        elif game_name == "toggle":
            self._script = _TOGGLE_SCRIPT
        elif game_name == "navigate":
            self._script = _NAVIGATE_SCRIPT
        else:
            raise ValueError(f"Unknown game_name: {game_name!r}")

        self._levels_completed: int = 0
        self._state: GameState = GameState.NOT_PLAYED
        self._current_grid: list[list[int]] = _TOGGLE_GRID_0 if game_name == "toggle" else [[0]]
        self._script_pointer: int = 0  # index within current level's transitions

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def reset(self) -> FrameData:
        """Reset the environment to its initial state.

        Returns:
            ``FrameData`` with state=NOT_PLAYED.
        """
        self._levels_completed = 0
        self._state = GameState.NOT_PLAYED
        self._current_grid = _TOGGLE_GRID_0 if self.game_name == "toggle" else [[0]]
        self._script_pointer = 0
        return self._make_frame()

    def step(self, action: GameAction) -> FrameData:
        """Advance the environment by one action.

        Args:
            action: The ``GameAction`` submitted by the agent.

        Returns:
            Next ``FrameData``.
        """
        # RESET always restarts the current level (not the whole game)
        if action is GameAction.RESET:
            if self._state == GameState.NOT_PLAYED:
                self._state = GameState.NOT_FINISHED
            else:
                # Stay in NOT_FINISHED (GAME_OVER logic handled externally if needed)
                self._state = GameState.NOT_FINISHED
                self._script_pointer = 0
            return self._make_frame()

        current_level = self._levels_completed
        level_script = self._script.get(current_level, [])

        if self._script_pointer >= len(level_script):
            # No more scripted transitions — return a no-op frame
            return self._make_frame()

        transition = level_script[self._script_pointer]

        # Check if this transition matches the submitted action
        action_matches = transition.trigger_any or (action.value == transition.action_id)

        if action_matches:
            self._script_pointer += 1
            self._current_grid = transition.grid
            self._levels_completed += transition.levels_delta
            self._state = transition.next_state
            if transition.levels_delta > 0:
                # Advance to next level script
                self._script_pointer = 0
        # else: action does not match → no-op, grid unchanged

        return self._make_frame()

    def current_frame(self) -> FrameData:
        """Return the current ``FrameData`` without advancing state."""
        return self._make_frame()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _make_frame(self) -> FrameData:
        """Construct a ``FrameData`` from current internal state."""
        # frame is list of 2-D grids; we always include exactly one
        frame_list: list[list[list[int]]] = [self._current_grid]

        return FrameData(
            game_id=self.game_name,
            frame=frame_list,
            state=self._state,
            levels_completed=self._levels_completed,
            win_levels=self._win_levels,
            available_actions=list(range(8)),  # all actions available
        )


# ---------------------------------------------------------------------------
# Factory helpers for test convenience
# ---------------------------------------------------------------------------


def make_toggle_env() -> MockEnvironment:
    """Return a fresh toggle-game ``MockEnvironment``."""
    return MockEnvironment(game_name="toggle")


def make_navigate_env() -> MockEnvironment:
    """Return a fresh navigate-game ``MockEnvironment``."""
    return MockEnvironment(game_name="navigate")
