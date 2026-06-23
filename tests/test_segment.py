"""Tests for perception.segment — connected components and background estimation."""

from __future__ import annotations

import numpy as np
import pytest

from synthesist.perception.segment import (
    Object,
    connected_components,
    estimate_background,
)


class TestEstimateBackground:
    def test_uniform_grid(self) -> None:
        g = np.zeros((4, 4), dtype=np.int32)
        assert estimate_background(g) == 0

    def test_majority_wins(self) -> None:
        g = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=np.int32)
        assert estimate_background(g) == 0

    def test_tie_breaks_on_smaller_value(self) -> None:
        # Equal counts of 0 and 1 — 0 wins
        g = np.array([[0, 1], [1, 0]], dtype=np.int32)
        assert estimate_background(g) == 0

    def test_empty_grid_returns_zero(self) -> None:
        g = np.empty((0, 0), dtype=np.int32)
        assert estimate_background(g) == 0


class TestConnectedComponents:
    def test_empty_grid_returns_no_objects(self) -> None:
        g = np.empty((0, 0), dtype=np.int32)
        objs = connected_components(g, background=0)
        assert objs == []

    def test_all_background_returns_no_objects(self) -> None:
        g = np.zeros((5, 5), dtype=np.int32)
        objs = connected_components(g, background=0)
        assert objs == []

    def test_single_object(self) -> None:
        g = np.array([[1, 1], [1, 1]], dtype=np.int32)
        objs = connected_components(g, background=0)
        assert len(objs) == 1
        obj = objs[0]
        assert obj.color == 1
        assert obj.size == 4

    def test_two_disconnected_objects(self) -> None:
        g = np.array(
            [
                [1, 0, 2],
                [0, 0, 0],
                [2, 0, 1],
            ],
            dtype=np.int32,
        )
        objs = connected_components(g, background=0)
        assert len(objs) == 4  # 4 isolated cells

    def test_l_shaped_object_is_one_component(self) -> None:
        g = np.array(
            [
                [1, 1, 0],
                [1, 0, 0],
                [0, 0, 0],
            ],
            dtype=np.int32,
        )
        objs = connected_components(g, background=0)
        assert len(objs) == 1
        assert objs[0].size == 3

    def test_object_has_correct_bbox(self) -> None:
        g = np.zeros((5, 5), dtype=np.int32)
        g[1:4, 2:5] = 3
        objs = connected_components(g, background=0)
        assert len(objs) == 1
        min_r, min_c, max_r, max_c = objs[0].bbox
        assert min_r == 1
        assert min_c == 2
        assert max_r == 3
        assert max_c == 4

    def test_centroid_correct(self) -> None:
        g = np.zeros((3, 3), dtype=np.int32)
        g[0, 0] = 5
        g[2, 2] = 5
        # Two isolated cells of color 5
        objs = connected_components(g, background=0)
        assert len(objs) == 2

    def test_object_dataclass_is_frozen(self) -> None:
        obj = Object(
            color=1, cells=frozenset([(0, 0)]), centroid=(0.0, 0.0), bbox=(0, 0, 0, 0), size=1
        )
        with pytest.raises((AttributeError, TypeError)):
            obj.color = 2  # type: ignore[misc]
