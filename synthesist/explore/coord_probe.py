"""Salient coordinate extraction for ACTION6.

Produces a bounded set of candidate (x, y) coordinates for ACTION6.

Coordinate convention (consistent with arcengine):
    x = column index (0-based)   → the "horizontal" game axis
    y = row    index (0-based)   → the "vertical" game axis
    Frame grid access: ``grid[y][x]``

Pure function — no side effects, no arcengine imports.
"""

from __future__ import annotations

import numpy as np

from synthesist.perception.diff import ChangedCells
from synthesist.perception.segment import Object

# Default cap on candidates returned
DEFAULT_K: int = 32

# Zone-grid resolution for coarse coverage probing
_ZONE_STEP: int = 16


def salient_coordinates(
    grid: np.ndarray,
    objects: list[Object],
    changed_cells: ChangedCells,
    k: int = DEFAULT_K,
) -> list[tuple[int, int]]:
    """Return up to ``k`` salient (x, y) coordinates for ACTION6 probing.

    Sources (merged and deduplicated, priority order):
    1. Centroids of detected objects  — rounded to nearest cell.
    2. Corners and center of the change bounding box.
    3. Bounding-box corners of each object.
    4. Coarse zone-center grid (every 16 cells) for global coverage.

    Args:
        grid:          Current 2-D grid (shape H×W).
        objects:       Connected components detected in the current frame.
        changed_cells: Set of cells that changed since the previous frame.
        k:             Maximum number of coordinates to return (default 32).

    Returns:
        List of (x, y) pairs (length <= k), each in [0, 63] × [0, 63].
        x = column, y = row.
    """
    if grid.size == 0:
        return []

    h, w = grid.shape
    seen: set[tuple[int, int]] = set()
    result: list[tuple[int, int]] = []

    def _add(col: int, row: int) -> None:
        """Clip, deduplicate, and append a coordinate."""
        col = max(0, min(63, col))
        row = max(0, min(63, row))
        pt = (col, row)  # (x, y) — x=col, y=row
        if pt not in seen:
            seen.add(pt)
            result.append(pt)

    # 1. Object centroids
    for obj in objects:
        row_f, col_f = obj.centroid
        _add(round(col_f), round(row_f))

    # 2. Change-bbox corners and center
    if not changed_cells.is_empty():
        from synthesist.perception.diff import change_bbox

        bb = change_bbox(changed_cells)
        if bb is not None:
            min_r, min_c, max_r, max_c = bb
            ctr_r = (min_r + max_r) // 2
            ctr_c = (min_c + max_c) // 2
            for r, c in [
                (min_r, min_c),
                (min_r, max_c),
                (max_r, min_c),
                (max_r, max_c),
                (ctr_r, ctr_c),
            ]:
                _add(c, r)

    # 3. Object bounding-box corners
    for obj in objects:
        min_r, min_c, max_r, max_c = obj.bbox
        for r, c in [(min_r, min_c), (min_r, max_c), (max_r, min_c), (max_r, max_c)]:
            _add(c, r)

    # 4. Coarse zone-center grid — guaranteed global coverage
    for row_start in range(0, h, _ZONE_STEP):
        for col_start in range(0, w, _ZONE_STEP):
            row_ctr = min(row_start + _ZONE_STEP // 2, h - 1)
            col_ctr = min(col_start + _ZONE_STEP // 2, w - 1)
            _add(col_ctr, row_ctr)

    return result[:k]
