"""Grid diff and effect classification utilities.

Pure functions — no side effects, no arcengine imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class ChangedCells:
    """Result of comparing two grids cell-by-cell.

    Attributes:
        cells:  Frozenset of (row, col) pairs that differ.
        before: Mapping (row, col) -> old value for each changed cell.
        after:  Mapping (row, col) -> new value for each changed cell.
    """

    cells: frozenset[tuple[int, int]]
    before: dict[tuple[int, int], int] = field(default_factory=dict, compare=False)
    after: dict[tuple[int, int], int] = field(default_factory=dict, compare=False)

    def count(self) -> int:
        """Number of changed cells."""
        return len(self.cells)

    def is_empty(self) -> bool:
        """True when prev and cur grids were identical."""
        return len(self.cells) == 0


def grid_diff(prev: np.ndarray, cur: np.ndarray) -> ChangedCells:
    """Return the set of cells that changed between two grids.

    Handles shape mismatches gracefully — only the overlapping region is
    compared; cells outside the overlap are ignored.

    Args:
        prev: Previous grid, shape (H, W), dtype int.
        cur:  Current grid, shape (H, W), dtype int.

    Returns:
        ``ChangedCells`` describing every (row, col) that differs.
    """
    if prev.size == 0 or cur.size == 0:
        return ChangedCells(cells=frozenset(), before={}, after={})

    # Clip to the common bounding box
    h = min(prev.shape[0], cur.shape[0])
    w = min(prev.shape[1], cur.shape[1])
    p = prev[:h, :w]
    c = cur[:h, :w]

    mask = p != c
    rows, cols = np.where(mask)

    before: dict[tuple[int, int], int] = {}
    after: dict[tuple[int, int], int] = {}
    cells: set[tuple[int, int]] = set()

    for r, col in zip(rows.tolist(), cols.tolist(), strict=True):
        key = (int(r), int(col))
        cells.add(key)
        before[key] = int(p[r, col])
        after[key] = int(c[r, col])

    return ChangedCells(cells=frozenset(cells), before=before, after=after)


def change_bbox(diff: ChangedCells) -> tuple[int, int, int, int] | None:
    """Return the bounding box (min_row, min_col, max_row, max_col) of changed cells.

    Returns None when no cells changed.
    """
    if diff.is_empty():
        return None
    rows = [r for r, _ in diff.cells]
    cols = [c for _, c in diff.cells]
    return (min(rows), min(cols), max(rows), max(cols))


# Effect class labels
EFFECT_NULL = "NULL"
EFFECT_CHANGED = "CHANGED"
EFFECT_LEVEL_UP = "LEVEL_UP"
EFFECT_WIN = "WIN"
EFFECT_GAME_OVER = "GAME_OVER"


def classify_effect(
    prev_grid: np.ndarray,
    cur_grid: np.ndarray,
    prev_levels: int,
    cur_levels: int,
    cur_state: str,
) -> str:
    """Classify the observable effect of the last action.

    Priority: WIN > GAME_OVER > LEVEL_UP > CHANGED > NULL.

    Args:
        prev_grid:   Grid before the action.
        cur_grid:    Grid after the action.
        prev_levels: ``levels_completed`` before the action.
        cur_levels:  ``levels_completed`` after the action.
        cur_state:   Current state name string.

    Returns:
        One of the EFFECT_* constants defined in this module.
    """
    if cur_state == "WIN":
        return EFFECT_WIN
    if cur_state == "GAME_OVER":
        return EFFECT_GAME_OVER
    if cur_levels > prev_levels:
        return EFFECT_LEVEL_UP
    diff = grid_diff(prev_grid, cur_grid)
    if not diff.is_empty():
        return EFFECT_CHANGED
    return EFFECT_NULL
