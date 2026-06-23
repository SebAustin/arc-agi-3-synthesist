"""Tests for perception.diff — grid diff and effect classification."""

from __future__ import annotations

import numpy as np

from synthesist.perception.diff import (
    EFFECT_CHANGED,
    EFFECT_GAME_OVER,
    EFFECT_LEVEL_UP,
    EFFECT_NULL,
    EFFECT_WIN,
    ChangedCells,
    change_bbox,
    classify_effect,
    grid_diff,
)


class TestGridDiff:
    def test_identical_grids_returns_empty(self) -> None:
        g = np.array([[0, 1], [2, 3]], dtype=np.int32)
        diff = grid_diff(g, g)
        assert diff.is_empty()
        assert diff.count() == 0

    def test_single_cell_changed(self) -> None:
        prev = np.array([[0, 0], [0, 0]], dtype=np.int32)
        cur = np.array([[1, 0], [0, 0]], dtype=np.int32)
        diff = grid_diff(prev, cur)
        assert diff.count() == 1
        assert (0, 0) in diff.cells
        assert diff.before[(0, 0)] == 0
        assert diff.after[(0, 0)] == 1

    def test_multiple_cells_changed(self) -> None:
        prev = np.zeros((3, 3), dtype=np.int32)
        cur = np.ones((3, 3), dtype=np.int32)
        diff = grid_diff(prev, cur)
        assert diff.count() == 9

    def test_empty_prev_grid(self) -> None:
        prev = np.empty((0, 0), dtype=np.int32)
        cur = np.array([[1, 2]], dtype=np.int32)
        diff = grid_diff(prev, cur)
        assert diff.is_empty()

    def test_empty_cur_grid(self) -> None:
        prev = np.array([[1, 2]], dtype=np.int32)
        cur = np.empty((0, 0), dtype=np.int32)
        diff = grid_diff(prev, cur)
        assert diff.is_empty()

    def test_shape_mismatch_clips_to_overlap(self) -> None:
        prev = np.zeros((4, 4), dtype=np.int32)
        cur = np.ones((2, 2), dtype=np.int32)
        diff = grid_diff(prev, cur)
        # Only the 2x2 overlap is compared
        assert diff.count() == 4


class TestChangeBbox:
    def test_none_when_empty(self) -> None:
        diff = ChangedCells(cells=frozenset(), before={}, after={})
        assert change_bbox(diff) is None

    def test_single_cell(self) -> None:
        diff = ChangedCells(cells=frozenset({(3, 5)}), before={(3, 5): 0}, after={(3, 5): 1})
        bb = change_bbox(diff)
        assert bb == (3, 5, 3, 5)

    def test_multiple_cells(self) -> None:
        cells = frozenset({(0, 0), (5, 10), (3, 2)})
        diff = ChangedCells(cells=cells, before={}, after={})
        bb = change_bbox(diff)
        assert bb == (0, 0, 5, 10)


class TestClassifyEffect:
    def _grid(self, value: int = 0) -> np.ndarray:
        return np.full((4, 4), value, dtype=np.int32)

    def test_null_identical_grids(self) -> None:
        g = self._grid(0)
        assert classify_effect(g, g, 0, 0, "NOT_FINISHED") == EFFECT_NULL

    def test_changed_when_grid_differs(self) -> None:
        prev = self._grid(0)
        cur = self._grid(1)
        assert classify_effect(prev, cur, 0, 0, "NOT_FINISHED") == EFFECT_CHANGED

    def test_level_up_takes_priority_over_changed(self) -> None:
        prev = self._grid(0)
        cur = self._grid(1)
        assert classify_effect(prev, cur, 0, 1, "NOT_FINISHED") == EFFECT_LEVEL_UP

    def test_win_takes_highest_priority(self) -> None:
        prev = self._grid(0)
        cur = self._grid(1)
        assert classify_effect(prev, cur, 0, 1, "WIN") == EFFECT_WIN

    def test_game_over(self) -> None:
        g = self._grid(0)
        assert classify_effect(g, g, 0, 0, "GAME_OVER") == EFFECT_GAME_OVER
