"""MockEnvironment — scriptable offline ARC game simulator.

Produces real ``arcengine.FrameData`` objects so the full Synthesist
adapter path is exercised without network access.

Built-in toy games:

``"toggle"``
    ACTION1 four times fills a 2×2 grid → LEVEL_UP; same again → WIN.
    Two levels.  Tests simple-action probing (Phase A).

``"pinpoint"``
    A single non-background cell (the "target") is placed at a level-specific
    position inside a 64×64 zero grid.  The agent must issue ACTION6 with (x, y)
    *exactly* matching the target cell's column (x) and row (y).  Any other
    action or off-target ACTION6 is a no-op.  Three levels with different target
    positions.

    Win condition: ACTION6 at (target_x, target_y).

    Discriminating property: Random's odds are ~1/4096 per ACTION6 call because
    it samples x and y uniformly from [0, 63].  Synthesist's ``salient_coordinates``
    produces object centroids first, so the target (the only non-background object)
    is the first coordinate tried — Synthesist wins each level in O(simple-probes +
    1) actions after discovering the target in Phase B.

``"combo"``
    The agent must perform an ORDERED pair (ACTION3 then ACTION1) to advance.
    Any other action, or the right actions in the wrong order, is a no-op that
    leaves the grid unchanged (not GAME_OVER, so the level stays learnable).
    Two levels.

    Win condition: ACTION3 followed immediately by ACTION1.

    Discriminating property: Random must guess the ordered pair purely by chance
    (~1/49 per two-action window) and will rarely sequence them correctly within
    budget.  Synthesist probes all simple actions in Phase A, records which ones
    cause a state change, and discovers the correct pair through graph-guided
    probing.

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
        target_x:          Required x coordinate for ACTION6 (None = any x).
        target_y:          Required y coordinate for ACTION6 (None = any y).
    """

    action_id: int
    next_state: GameState
    grid: list[list[int]]
    levels_delta: int = 0
    available_actions: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 4, 5, 6, 7])
    trigger_any: bool = False
    target_x: int | None = None
    target_y: int | None = None


# ---------------------------------------------------------------------------
# Helper: build a 64×64 zero grid with a single colored cell
# ---------------------------------------------------------------------------

_GRID_SIZE = 64
_BACKGROUND_COLOR = 0


def _make_pinpoint_grid(target_x: int, target_y: int, color: int = 3) -> list[list[int]]:
    """Return a 64×64 zero grid with one non-zero cell at (target_x, target_y).

    Args:
        target_x: Column index of the target cell (0-based).
        target_y: Row index of the target cell (0-based).
        color:    Cell color for the target (1–15, default 3).

    Returns:
        64×64 nested list with ``grid[target_y][target_x] == color``.
    """
    grid = [[_BACKGROUND_COLOR] * _GRID_SIZE for _ in range(_GRID_SIZE)]
    grid[target_y][target_x] = color
    return grid


# ---------------------------------------------------------------------------
# Game scripts
# ---------------------------------------------------------------------------

# ---- toggle ----------------------------------------------------------------

_TOGGLE_GRID_0: list[list[int]] = [[0, 0], [0, 0]]

_TOGGLE_SCRIPT: dict[int, list[Transition]] = {
    0: [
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

# ---- pinpoint --------------------------------------------------------------
#
# Three levels; target cell moves to a different position each level.
# Only ACTION6 at *exactly* (target_x, target_y) advances the level.
# The grid carries the target as the sole non-background object so
# Synthesist's connected_components → salient_coordinates path surfaces it.

_PINPOINT_TARGETS: list[tuple[int, int, int]] = [
    (10, 20, 3),  # level 0: target at col=10, row=20, color=3
    (50, 5, 5),  # level 1: target at col=50, row=5,  color=5
    (33, 45, 7),  # level 2: target at col=33, row=45, color=7
]


def _build_pinpoint_script() -> dict[int, list[Transition]]:
    """Construct the pinpoint game script from ``_PINPOINT_TARGETS``."""
    script: dict[int, list[Transition]] = {}
    n = len(_PINPOINT_TARGETS)
    for level, (tx, ty, _color) in enumerate(_PINPOINT_TARGETS):
        is_last = level == n - 1
        win_grid = _make_pinpoint_grid(tx, ty, color=1)
        if is_last:
            t = Transition(
                action_id=6,
                next_state=GameState.WIN,
                grid=win_grid,
                levels_delta=1,
                target_x=tx,
                target_y=ty,
            )
        else:
            next_tx, next_ty, next_color = _PINPOINT_TARGETS[level + 1]
            t = Transition(
                action_id=6,
                next_state=GameState.NOT_FINISHED,
                grid=_make_pinpoint_grid(next_tx, next_ty, next_color),
                levels_delta=1,
                target_x=tx,
                target_y=ty,
            )
        script[level] = [t]
    return script


_PINPOINT_SCRIPT: dict[int, list[Transition]] = _build_pinpoint_script()

# Initial pinpoint grid: level-0 target
_PINPOINT_INITIAL_GRID: list[list[int]] = _make_pinpoint_grid(
    _PINPOINT_TARGETS[0][0],
    _PINPOINT_TARGETS[0][1],
    _PINPOINT_TARGETS[0][2],
)

# ---- combo -----------------------------------------------------------------
#
# Win condition: ACTION3 followed immediately by ACTION1.
# The game has two distinct sub-states per level:
#   - "idle":  waiting for ACTION3 (start of combo)
#   - "armed": ACTION3 was just pressed; waiting for ACTION1 to complete
#
# Any other action in "idle" is a no-op.
# Any action other than ACTION1 in "armed" returns to "idle" (no progress, grid back).
#
# Implementation: we give "armed" a visually distinct grid so Synthesist's
# state hash changes and the brain correctly tracks the two states.

_COMBO_GRID_IDLE: list[list[int]] = [[2, 0], [0, 2]]
_COMBO_GRID_ARMED: list[list[int]] = [[2, 1], [1, 2]]
_COMBO_GRID_WIN: list[list[int]] = [[3, 3], [3, 3]]

# The combo script uses TWO entries per level accessed by the step() loop
# through _script_pointer.  But combo has STATE-DEPENDENT branching that the
# simple linear script DSL can't express directly — we implement combo via
# a custom subclass (ComboCScript) rather than the generic transition table.

# Legacy navigate kept for backward compat (replaced by pinpoint as discriminator)
_NAVIGATE_SCRIPT: dict[int, list[Transition]] = {
    0: [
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

    For ``"pinpoint"`` the match also checks that ACTION6 coordinates equal
    the transition's ``target_x``/``target_y`` fields.

    Args:
        game_name:   One of ``"toggle"``, ``"pinpoint"``, ``"combo"``, or
                     ``"navigate"``.  Pass ``"custom"`` and supply
                     ``transitions`` for bespoke scripts.
        transitions: Custom per-level script (overrides ``game_name`` if given).
        win_levels:  Total number of levels in the game.
    """

    def __init__(
        self,
        game_name: str = "toggle",
        transitions: dict[int, list[Transition]] | None = None,
        win_levels: int | None = None,
    ) -> None:
        self.game_name = game_name
        self._levels_completed: int = 0
        self._state: GameState = GameState.NOT_PLAYED

        if transitions is not None:
            self._script = transitions
            self._current_grid: list[list[int]] = [[0]]
            self._win_levels: int = win_levels if win_levels is not None else 2
        elif game_name == "toggle":
            self._script = _TOGGLE_SCRIPT
            self._current_grid = _TOGGLE_GRID_0
            self._win_levels = 2
        elif game_name == "navigate":
            self._script = _NAVIGATE_SCRIPT
            self._current_grid = [[0]]
            self._win_levels = 2
        elif game_name == "pinpoint":
            self._script = _PINPOINT_SCRIPT
            self._current_grid = _PINPOINT_INITIAL_GRID
            self._win_levels = len(_PINPOINT_TARGETS)
        elif game_name == "combo":
            # Combo uses a state-machine subclass; raise to direct callers there.
            raise ValueError(
                "Use ComboEnvironment() for the 'combo' game (state-machine game, "
                "not scriptable with the generic linear transition DSL)."
            )
        else:
            raise ValueError(f"Unknown game_name: {game_name!r}")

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
        self._script_pointer = 0
        if self.game_name == "toggle":
            self._current_grid = _TOGGLE_GRID_0
        elif self.game_name == "pinpoint":
            self._current_grid = _PINPOINT_INITIAL_GRID
        else:
            self._current_grid = [[0]]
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
        action_id_matches = transition.trigger_any or (action.value == transition.action_id)

        # For coordinate-sensitive transitions (pinpoint), also check x/y
        coord_matches = True
        if (
            action_id_matches
            and action.value == 6
            and (transition.target_x is not None or transition.target_y is not None)
        ):
            action_data = action.action_data
            ax = action_data.x if action_data is not None else None
            ay = action_data.y if action_data is not None else None
            if transition.target_x is not None and ax != transition.target_x:
                coord_matches = False
            if transition.target_y is not None and ay != transition.target_y:
                coord_matches = False

        if action_id_matches and coord_matches:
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
# ComboEnvironment — state-machine game
# ---------------------------------------------------------------------------


class ComboEnvironment:
    """State-machine combo game.

    Win condition: perform ACTION3 then ACTION1 in immediate sequence.

    The game has two ordered states per level:
    - *idle*:  grid shows ``_COMBO_GRID_IDLE``; only ACTION3 arms the combo.
      Any other action is a no-op that leaves the grid unchanged.
    - *armed*: grid shows ``_COMBO_GRID_ARMED``; only ACTION1 completes the
      combo.  Any other action disarms (returns to idle grid) without GAME_OVER
      so the level stays learnable.

    Two levels are provided; level 1 ends with WIN.

    Discriminating property: Synthesist discovers ACTION3 causes a state change
    in Phase A, then discovers ACTION1 completes the level from the *armed*
    state — both via per-state probing and graph tracking.  Random must
    accidentally press ACTION3 then ACTION1 consecutively (~1/49 per pair).
    """

    _NUM_LEVELS: int = 2

    def __init__(self) -> None:
        self.game_name: str = "combo"
        self._win_levels: int = self._NUM_LEVELS
        self._levels_completed: int = 0
        self._state: GameState = GameState.NOT_PLAYED
        self._armed: bool = False  # True if ACTION3 was the last action

    # ------------------------------------------------------------------
    # Public interface (mirrors MockEnvironment)
    # ------------------------------------------------------------------

    def reset(self) -> FrameData:
        """Reset the environment to its initial state."""
        self._levels_completed = 0
        self._state = GameState.NOT_PLAYED
        self._armed = False
        return self._make_frame()

    def step(self, action: GameAction) -> FrameData:
        """Advance the combo game by one action."""
        if action is GameAction.RESET:
            if self._state == GameState.NOT_PLAYED:
                self._state = GameState.NOT_FINISHED
            else:
                self._state = GameState.NOT_FINISHED
                self._armed = False
            return self._make_frame()

        # Arm: ACTION3 from idle state
        if action.value == 3 and not self._armed:
            self._armed = True
            return self._make_frame()

        # Complete: ACTION1 from armed state
        if action.value == 1 and self._armed:
            self._armed = False
            self._levels_completed += 1
            if self._levels_completed >= self._NUM_LEVELS:
                self._state = GameState.WIN
            return self._make_frame()

        # Any other action: disarm if armed (no-op if idle)
        self._armed = False
        return self._make_frame()

    def current_frame(self) -> FrameData:
        """Return the current ``FrameData`` without advancing state."""
        return self._make_frame()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _make_frame(self) -> FrameData:
        """Construct a ``FrameData`` from current internal state."""
        if self._state == GameState.WIN:
            grid = _COMBO_GRID_WIN
        elif self._armed:
            grid = _COMBO_GRID_ARMED
        else:
            grid = _COMBO_GRID_IDLE
        frame_list: list[list[list[int]]] = [grid]
        return FrameData(
            game_id=self.game_name,
            frame=frame_list,
            state=self._state,
            levels_completed=self._levels_completed,
            win_levels=self._win_levels,
            available_actions=list(range(8)),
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


def make_pinpoint_env() -> MockEnvironment:
    """Return a fresh pinpoint-game ``MockEnvironment``."""
    return MockEnvironment(game_name="pinpoint")


def make_combo_env() -> ComboEnvironment:
    """Return a fresh combo-game ``ComboEnvironment``."""
    return ComboEnvironment()
