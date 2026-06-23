"""Grid segmentation: connected-component extraction and background estimation.

Pure functions — no side effects, no arcengine imports.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Object:
    """A connected component extracted from a grid.

    Attributes:
        color:    Integer color value of the component.
        cells:    Frozenset of (row, col) belonging to this object.
        centroid: (row, col) centroid (float coordinates).
        bbox:     (min_row, min_col, max_row, max_col) bounding box.
        size:     Number of cells.
    """

    color: int
    cells: frozenset[tuple[int, int]]
    centroid: tuple[float, float]
    bbox: tuple[int, int, int, int]
    size: int


def estimate_background(grid: np.ndarray) -> int:
    """Return the most-common cell value, used as the background color.

    In case of a tie the smallest value is chosen for determinism.

    Args:
        grid: 2-D integer array.

    Returns:
        Integer background color.
    """
    if grid.size == 0:
        return 0
    flat = grid.flatten().tolist()
    counter: Counter[int] = Counter(flat)
    # Sort by (-count, value) so ties break on smaller value
    return min(counter.keys(), key=lambda c: (-counter[c], c))


def connected_components(grid: np.ndarray, background: int) -> list[Object]:
    """Extract 4-connected components of non-background cells.

    Args:
        grid:       2-D integer array of shape (H, W).
        background: Color value to treat as background (ignored).

    Returns:
        List of ``Object`` instances, one per connected component.
        Background cells are never returned as components.
    """
    if grid.size == 0:
        return []

    h, w = grid.shape
    visited = np.zeros((h, w), dtype=bool)
    objects: list[Object] = []

    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    for start_r in range(h):
        for start_c in range(w):
            color = int(grid[start_r, start_c])
            if color == background or visited[start_r, start_c]:
                continue

            # BFS flood fill
            queue: deque[tuple[int, int]] = deque([(start_r, start_c)])
            visited[start_r, start_c] = True
            cells: list[tuple[int, int]] = []

            while queue:
                r, c = queue.popleft()
                cells.append((r, c))
                for dr, dc in directions:
                    nr, nc = r + dr, c + dc
                    if (
                        0 <= nr < h
                        and 0 <= nc < w
                        and not visited[nr, nc]
                        and int(grid[nr, nc]) == color
                    ):
                        visited[nr, nc] = True
                        queue.append((nr, nc))

            rows = [r for r, _ in cells]
            cols = [c for _, c in cells]
            centroid = (float(sum(rows)) / len(rows), float(sum(cols)) / len(cols))
            bbox = (min(rows), min(cols), max(rows), max(cols))

            objects.append(
                Object(
                    color=color,
                    cells=frozenset(cells),
                    centroid=centroid,
                    bbox=bbox,
                    size=len(cells),
                )
            )

    return objects
