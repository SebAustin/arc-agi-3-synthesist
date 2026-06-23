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


# ARC-AGI-3 grids are at most 64×64 with integer cells in [0, 15] (the docs).
# These bounds are enforced at the trust boundary so the rest of the core can
# assume a clean, rectangular, in-range grid.
MAX_GRID_DIM = 64
MIN_CELL = 0
MAX_CELL = 15


def empty_grid() -> np.ndarray:
    """Return a 0×0 int32 array representing an absent grid."""
    return np.empty((0, 0), dtype=np.int32)


def grid_from_raw(raw: list[list[int]]) -> np.ndarray:
    """Convert a raw 2-D list of ints to a rectangular int32 numpy array.

    Defensive against untrusted frames: a ragged (non-rectangular) ``raw`` is
    coerced to a rectangle by padding short rows with 0 and truncating long rows
    to the modal width, rather than raising. Returns an empty grid when ``raw``
    is missing or has no width.

    Args:
        raw: Nested list where raw[row][col] is an integer (expected in [0, 15]).

    Returns:
        numpy array of shape (H, W) and dtype int32 (possibly empty).
    """
    if not raw:
        return empty_grid()
    try:
        widths = [len(row) for row in raw]
    except TypeError:
        return empty_grid()
    if not widths or max(widths) == 0:
        return empty_grid()
    if len(set(widths)) == 1:
        return np.array(raw, dtype=np.int32)
    # Ragged input — coerce to the modal width (pad with 0 / truncate).
    from collections import Counter

    width = Counter(widths).most_common(1)[0][0]
    if width == 0:
        return empty_grid()
    rect = [(list(row)[:width] + [0] * (width - len(row)))[:width] for row in raw]
    return np.array(rect, dtype=np.int32)


def sanitize_grid(grid: np.ndarray) -> np.ndarray:
    """Crop a grid to ``MAX_GRID_DIM`` and clamp cells into ``[MIN_CELL, MAX_CELL]``.

    Fail-soft: out-of-range cell values are clamped (never raise) and oversized
    grids are cropped, so a malformed or adversarial frame degrades gracefully
    instead of corrupting the world model or inflating per-step latency.

    Args:
        grid: Raw int grid (any shape / values).

    Returns:
        An int32 grid of shape at most ``MAX_GRID_DIM × MAX_GRID_DIM`` with
        cells in ``[MIN_CELL, MAX_CELL]``.
    """
    if grid.size == 0:
        return grid
    cropped = grid[:MAX_GRID_DIM, :MAX_GRID_DIM]
    clamped: np.ndarray = np.clip(cropped, MIN_CELL, MAX_CELL).astype(np.int32)
    return clamped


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

    current_grid = sanitize_grid(grid_from_raw(raw_frame[-1])) if raw_frame else empty_grid()

    available: tuple[str, ...] = tuple(
        _ID_TO_NAME[i] for i in available_int_ids if i in _ID_TO_NAME
    )

    return Observation(
        grid=current_grid,
        state=state_name,
        levels_completed=levels_completed,
        available=available,
    )
