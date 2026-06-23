"""Tests for perception.track — object matching across frames."""

from __future__ import annotations

import pytest

from synthesist.perception.segment import Object
from synthesist.perception.track import match_objects


def _obj(color: int, row: float, col: float, size: int = 4) -> Object:
    """Helper to create a minimal Object for testing."""
    r, c = int(row), int(col)
    return Object(
        color=color,
        cells=frozenset([(r, c)]),
        centroid=(row, col),
        bbox=(r, c, r, c),
        size=size,
    )


class TestMatchObjects:
    def test_empty_lists_return_no_matches(self) -> None:
        assert match_objects([], []) == []

    def test_empty_prev_returns_no_matches(self) -> None:
        cur = [_obj(1, 0.0, 0.0)]
        assert match_objects([], cur) == []

    def test_empty_cur_returns_no_matches(self) -> None:
        prev = [_obj(1, 0.0, 0.0)]
        assert match_objects(prev, []) == []

    def test_identical_position_matches(self) -> None:
        prev = [_obj(1, 5.0, 5.0)]
        cur = [_obj(1, 5.0, 5.0)]
        matches = match_objects(prev, cur)
        assert len(matches) == 1
        assert matches[0].distance == pytest.approx(0.0)

    def test_close_object_matches_within_max_dist(self) -> None:
        prev = [_obj(2, 0.0, 0.0)]
        cur = [_obj(2, 3.0, 4.0)]  # distance = 5.0
        matches = match_objects(prev, cur, max_dist=10.0)
        assert len(matches) == 1
        assert matches[0].distance == pytest.approx(5.0)

    def test_far_object_not_matched(self) -> None:
        prev = [_obj(2, 0.0, 0.0)]
        cur = [_obj(2, 100.0, 100.0)]
        matches = match_objects(prev, cur, max_dist=10.0)
        assert matches == []

    def test_different_colors_not_matched(self) -> None:
        prev = [_obj(1, 0.0, 0.0)]
        cur = [_obj(2, 0.0, 0.0)]  # same position, different color
        assert match_objects(prev, cur) == []

    def test_each_cur_used_at_most_once(self) -> None:
        prev = [_obj(1, 0.0, 0.0), _obj(1, 0.0, 0.1)]
        cur = [_obj(1, 0.0, 0.0)]
        matches = match_objects(prev, cur)
        # Only one cur object → at most one match
        assert len(matches) <= 1
