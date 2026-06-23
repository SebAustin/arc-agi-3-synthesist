"""Observation dataclass — the brain's view of the world.

All fields are plain Python types or numpy arrays.  No ``arcengine`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Observation:
    """A single snapshot of the environment as seen by the brain.

    Attributes:
        grid:              Current 2-D integer grid (dtype int32, shape H×W).
                           Empty array (shape 0×0) when the frame carries no grid.
        state:             String name of the game state: one of
                           NOT_PLAYED | NOT_FINISHED | WIN | GAME_OVER.
        levels_completed:  Monotonically non-decreasing level counter.
        available:         Tuple of action NAME strings present in this frame.
    """

    grid: np.ndarray
    state: str
    levels_completed: int
    available: tuple[str, ...]

    def is_empty_grid(self) -> bool:
        """Return True when the grid carries no data."""
        return self.grid.size == 0

    def grid_shape(self) -> tuple[int, int]:
        """Return (rows, cols) of the current grid."""
        if self.is_empty_grid():
            return (0, 0)
        return (int(self.grid.shape[0]), int(self.grid.shape[1]))


def empty_grid() -> np.ndarray:
    """Return a 0×0 int32 array representing an absent grid."""
    return np.empty((0, 0), dtype=np.int32)


def grid_from_raw(raw: list[list[int]]) -> np.ndarray:
    """Convert a raw 2-D list of ints to an int32 numpy array.

    Args:
        raw: Nested list where raw[row][col] is an integer in [0, 15].

    Returns:
        numpy array of shape (H, W) and dtype int32.
    """
    if not raw:
        return empty_grid()
    return np.array(raw, dtype=np.int32)


def make_observation(
    raw_frame: list[list[list[int]]],
    state_name: str,
    levels_completed: int,
    available_int_ids: list[int],
) -> Observation:
    """Build an ``Observation`` from raw ``FrameData`` fields.

    This helper lives in the core package (no arcengine dependency) so that
    tests can call it directly with plain Python data.

    Args:
        raw_frame:          ``FrameData.frame`` — a list of 2-D grids.
                            The LAST element is treated as the current grid.
        state_name:         ``FrameData.state.name`` (str).
        levels_completed:   ``FrameData.levels_completed`` (int).
        available_int_ids:  ``FrameData.available_actions`` (list of int IDs).

    Returns:
        Fully constructed ``Observation``.
    """
    # The _value_ of each GameAction enum member is its integer id.
    # Build the mapping without importing arcengine by hardcoding the spec.
    _ID_TO_NAME: dict[int, str] = {
        0: "RESET",
        1: "ACTION1",
        2: "ACTION2",
        3: "ACTION3",
        4: "ACTION4",
        5: "ACTION5",
        6: "ACTION6",
        7: "ACTION7",
    }

    current_grid = grid_from_raw(raw_frame[-1]) if raw_frame else empty_grid()

    available: tuple[str, ...] = tuple(
        _ID_TO_NAME[i] for i in available_int_ids if i in _ID_TO_NAME
    )

    return Observation(
        grid=current_grid,
        state=state_name,
        levels_completed=levels_completed,
        available=available,
    )
