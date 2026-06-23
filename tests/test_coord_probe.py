"""Tests for explore.coord_probe — salient coordinate extraction."""

from __future__ import annotations

import numpy as np

from synthesist.explore.coord_probe import DEFAULT_K, salient_coordinates
from synthesist.perception.diff import ChangedCells
from synthesist.perception.segment import Object


def _empty_diff() -> ChangedCells:
    return ChangedCells(cells=frozenset(), before={}, after={})


def _obj(row: int, col: int) -> Object:
    return Object(
        color=1,
        cells=frozenset([(row, col)]),
        centroid=(float(row), float(col)),
        bbox=(row, col, row, col),
        size=1,
    )


class TestSalientCoordinates:
    def test_empty_grid_returns_empty(self) -> None:
        g = np.empty((0, 0), dtype=np.int32)
        result = salient_coordinates(g, [], _empty_diff(), k=32)
        assert result == []

    def test_respects_k_cap(self) -> None:
        g = np.zeros((64, 64), dtype=np.int32)
        # Create many objects to potentially exceed k
        objects = [_obj(r, c) for r in range(10) for c in range(10)]
        result = salient_coordinates(g, objects, _empty_diff(), k=DEFAULT_K)
        assert len(result) <= DEFAULT_K

    def test_never_returns_4096_items(self) -> None:
        g = np.zeros((64, 64), dtype=np.int32)
        result = salient_coordinates(g, [], _empty_diff(), k=DEFAULT_K)
        assert len(result) < 4096
        assert len(result) <= DEFAULT_K

    def test_custom_k_cap_respected(self) -> None:
        g = np.zeros((64, 64), dtype=np.int32)
        for k in [1, 5, 10, 16]:
            result = salient_coordinates(g, [], _empty_diff(), k=k)
            assert len(result) <= k, f"k={k} violated: got {len(result)}"

    def test_object_centroids_included(self) -> None:
        g = np.zeros((16, 16), dtype=np.int32)
        obj = _obj(4, 7)
        result = salient_coordinates(g, [obj], _empty_diff(), k=32)
        # Centroid should be (x=7, y=4)
        assert (7, 4) in result

    def test_changed_cells_bbox_corners_included(self) -> None:
        g = np.zeros((16, 16), dtype=np.int32)
        cells = frozenset({(2, 3), (6, 9)})
        diff = ChangedCells(
            cells=cells, before={(2, 3): 0, (6, 9): 0}, after={(2, 3): 1, (6, 9): 1}
        )
        result = salient_coordinates(g, [], diff, k=32)
        # Bbox corners: (min_r=2,min_c=3) → (x=3,y=2), (max_r=6,max_c=9) → (x=9,y=6)
        assert (3, 2) in result
        assert (9, 6) in result

    def test_coordinates_in_valid_range(self) -> None:
        g = np.zeros((64, 64), dtype=np.int32)
        result = salient_coordinates(g, [], _empty_diff(), k=32)
        for x, y in result:
            assert 0 <= x <= 63, f"x={x} out of range"
            assert 0 <= y <= 63, f"y={y} out of range"

    def test_no_duplicates(self) -> None:
        g = np.zeros((32, 32), dtype=np.int32)
        result = salient_coordinates(g, [], _empty_diff(), k=32)
        assert len(result) == len(set(result))
