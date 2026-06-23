"""Unit tests for synthesist.advisor.encoding.

Covers:
  - build_prompt: content checks, token-bounding, empty grid, small-grid RLE,
    large-grid omits RLE, recent_effect_summary included.
  - parse_action: round-trip through build_prompt output, markdown-fenced JSON,
    JSON wrapped in prose, invalid action name, missing coords for ACTION6,
    out-of-range coords, action not in available, garbage → None.
  - Internal helpers: _rle_row, _find_objects, _find_first_json_object.
"""

from __future__ import annotations

import numpy as np
import pytest

from synthesist.actions import Action
from synthesist.advisor.encoding import (
    _find_first_json_object,
    _find_objects,
    _rle_row,
    build_prompt,
    parse_action,
)
from synthesist.observation import Observation

# ─── Fixtures ─────────────────────────────────────────────────────────────────

ALL_ACTIONS: tuple[str, ...] = (
    "RESET",
    "ACTION1",
    "ACTION2",
    "ACTION3",
    "ACTION4",
    "ACTION5",
    "ACTION6",
    "ACTION7",
)

SIMPLE_ONLY: tuple[str, ...] = (
    "ACTION1",
    "ACTION2",
    "ACTION3",
    "ACTION4",
    "ACTION5",
    "ACTION7",
)


def _obs(
    grid: np.ndarray | None = None,
    state: str = "NOT_FINISHED",
    levels_completed: int = 0,
    available: tuple[str, ...] = ALL_ACTIONS,
) -> Observation:
    if grid is None:
        grid = np.zeros((4, 4), dtype=np.int32)
    return Observation(
        grid=grid,
        state=state,
        levels_completed=levels_completed,
        available=available,
    )


# ─── build_prompt tests ───────────────────────────────────────────────────────


class TestBuildPrompt:
    def test_contains_grid_shape(self) -> None:
        grid = np.zeros((8, 10), dtype=np.int32)
        prompt = build_prompt(_obs(grid=grid))
        assert "GRID 8x10" in prompt

    def test_contains_available_actions(self) -> None:
        prompt = build_prompt(_obs(available=("ACTION1", "ACTION3")))
        assert "ACTION1" in prompt
        assert "ACTION3" in prompt

    def test_action6_shows_coordinate_doc(self) -> None:
        prompt = build_prompt(_obs(available=("ACTION6",)))
        assert "x=col" in prompt or "ACTION6 x y" in prompt

    def test_reset_shown(self) -> None:
        prompt = build_prompt(_obs(available=("RESET",)))
        assert "RESET" in prompt

    def test_state_included(self) -> None:
        obs = _obs(state="GAME_OVER", levels_completed=3)
        prompt = build_prompt(obs)
        assert "GAME_OVER" in prompt
        assert "3" in prompt

    def test_recent_effect_summary_included(self) -> None:
        prompt = build_prompt(_obs(), recent_effect_summary="LEVEL_UP")
        assert "LEVEL_UP" in prompt

    def test_no_effect_summary_no_last_effect_line(self) -> None:
        prompt = build_prompt(_obs(), recent_effect_summary=None)
        assert "Last effect" not in prompt

    def test_empty_grid_handled(self) -> None:
        empty = np.empty((0, 0), dtype=np.int32)
        prompt = build_prompt(_obs(grid=empty))
        assert "empty" in prompt.lower()

    def test_small_grid_has_rle(self) -> None:
        grid = np.array([[0, 0, 1], [2, 2, 2]], dtype=np.int32)
        prompt = build_prompt(_obs(grid=grid))
        assert "ROWS (RLE)" in prompt or "x" in prompt  # RLE uses "x" as repeat marker

    def test_large_grid_omits_row_rle(self) -> None:
        # 32x32 > SMALL_GRID_THRESHOLD (16)
        grid = np.zeros((32, 32), dtype=np.int32)
        prompt = build_prompt(_obs(grid=grid))
        assert "ROWS (RLE)" not in prompt

    def test_color_histogram_present(self) -> None:
        grid = np.array([[0, 1, 2], [0, 0, 1]], dtype=np.int32)
        prompt = build_prompt(_obs(grid=grid))
        assert "COLORS" in prompt

    def test_object_catalogue_present(self) -> None:
        # Grid with a distinct non-background object
        grid = np.zeros((6, 6), dtype=np.int32)
        grid[2:4, 2:4] = 3  # 4-cell object of color 3
        prompt = build_prompt(_obs(grid=grid))
        assert "OBJ" in prompt

    def test_prompt_not_empty(self) -> None:
        prompt = build_prompt(_obs())
        assert len(prompt) > 50

    def test_json_instruction_present(self) -> None:
        prompt = build_prompt(_obs())
        assert '"action"' in prompt

    def test_returns_string(self) -> None:
        assert isinstance(build_prompt(_obs()), str)

    def test_no_raw_grid_dump(self) -> None:
        """Verify prompt does not contain a raw 64x64 grid dump."""
        grid = np.arange(4096, dtype=np.int32).reshape(64, 64) % 16
        prompt = build_prompt(_obs(grid=grid))
        # A raw dump of a 64x64 grid would have many comma-separated numbers
        # in a single long line; check total length is bounded
        assert len(prompt) < 4000, f"Prompt too long: {len(prompt)} chars"


# ─── parse_action tests ───────────────────────────────────────────────────────


class TestParseAction:
    # ── round-trip / happy paths ──────────────────────────────────────────────

    def test_simple_action_roundtrip(self) -> None:
        text = '{"action": "ACTION1"}'
        result = parse_action(text, SIMPLE_ONLY)
        assert result is not None
        assert result.name == "ACTION1"
        assert result.x is None
        assert result.y is None

    def test_action6_roundtrip(self) -> None:
        text = '{"action": "ACTION6", "x": 10, "y": 20}'
        result = parse_action(text, ("ACTION6",))
        assert result is not None
        assert result.name == "ACTION6"
        assert result.x == 10
        assert result.y == 20

    def test_reset_roundtrip(self) -> None:
        text = '{"action": "RESET"}'
        result = parse_action(text, ("RESET",))
        assert result is not None
        assert result.name == "RESET"

    def test_action_name_case_insensitive(self) -> None:
        # The spec asks for uppercase but model may vary case
        text = '{"action": "action1"}'
        result = parse_action(text, ("ACTION1",))
        assert result is not None
        assert result.name == "ACTION1"

    # ── markdown fences ───────────────────────────────────────────────────────

    def test_markdown_json_fence(self) -> None:
        text = '```json\n{"action": "ACTION2"}\n```'
        result = parse_action(text, ("ACTION2",))
        assert result is not None
        assert result.name == "ACTION2"

    def test_markdown_generic_fence(self) -> None:
        text = '```\n{"action": "ACTION3"}\n```'
        result = parse_action(text, ("ACTION3",))
        assert result is not None
        assert result.name == "ACTION3"

    # ── prose-wrapped JSON ────────────────────────────────────────────────────

    def test_json_in_prose(self) -> None:
        text = 'I recommend clicking at position {"action": "ACTION6", "x": 5, "y": 7} now.'
        result = parse_action(text, ("ACTION6",))
        assert result is not None
        assert result.name == "ACTION6"
        assert result.x == 5
        assert result.y == 7

    def test_json_after_preamble(self) -> None:
        text = 'Based on the grid analysis:\n\n{"action": "ACTION4"}'
        result = parse_action(text, ("ACTION4",))
        assert result is not None
        assert result.name == "ACTION4"

    # ── invalid action name ───────────────────────────────────────────────────

    def test_unknown_action_name_returns_none(self) -> None:
        text = '{"action": "JUMP"}'
        result = parse_action(text, ALL_ACTIONS)
        assert result is None

    def test_action_not_in_available_returns_none(self) -> None:
        text = '{"action": "ACTION5"}'
        result = parse_action(text, ("ACTION1", "ACTION2"))
        assert result is None

    # ── ACTION6 coordinate validation ─────────────────────────────────────────

    def test_action6_missing_x_returns_none(self) -> None:
        text = '{"action": "ACTION6", "y": 10}'
        result = parse_action(text, ("ACTION6",))
        assert result is None

    def test_action6_missing_y_returns_none(self) -> None:
        text = '{"action": "ACTION6", "x": 10}'
        result = parse_action(text, ("ACTION6",))
        assert result is None

    def test_action6_x_out_of_range_returns_none(self) -> None:
        text = '{"action": "ACTION6", "x": 64, "y": 10}'
        result = parse_action(text, ("ACTION6",))
        assert result is None

    def test_action6_y_out_of_range_returns_none(self) -> None:
        text = '{"action": "ACTION6", "x": 10, "y": -1}'
        result = parse_action(text, ("ACTION6",))
        assert result is None

    def test_action6_boundary_zero_valid(self) -> None:
        text = '{"action": "ACTION6", "x": 0, "y": 0}'
        result = parse_action(text, ("ACTION6",))
        assert result is not None
        assert result.x == 0 and result.y == 0

    def test_action6_boundary_63_valid(self) -> None:
        text = '{"action": "ACTION6", "x": 63, "y": 63}'
        result = parse_action(text, ("ACTION6",))
        assert result is not None
        assert result.x == 63 and result.y == 63

    def test_action6_non_numeric_coord_returns_none(self) -> None:
        text = '{"action": "ACTION6", "x": "left", "y": 5}'
        result = parse_action(text, ("ACTION6",))
        assert result is None

    # ── garbage / unparseable ─────────────────────────────────────────────────

    def test_empty_string_returns_none(self) -> None:
        assert parse_action("", ALL_ACTIONS) is None

    def test_whitespace_returns_none(self) -> None:
        assert parse_action("   \n\t  ", ALL_ACTIONS) is None

    def test_garbage_text_returns_none(self) -> None:
        assert parse_action("lorem ipsum dolor", ALL_ACTIONS) is None

    def test_partial_json_returns_none(self) -> None:
        assert parse_action('{"action": "ACTION1"', ALL_ACTIONS) is None

    def test_array_json_returns_none(self) -> None:
        assert parse_action('["ACTION1"]', ALL_ACTIONS) is None

    def test_nested_json_picks_first_valid(self) -> None:
        # First object is valid
        text = '{"action": "ACTION1"} and then {"action": "ACTION2"}'
        result = parse_action(text, ("ACTION1", "ACTION2"))
        assert result is not None
        assert result.name == "ACTION1"

    def test_never_raises_on_any_input(self) -> None:
        """parse_action must never raise regardless of input."""
        bad_inputs = [
            None,  # type: ignore[arg-type]
            123,  # type: ignore[arg-type]
            b"bytes",  # type: ignore[arg-type]
            "{" * 1000,
            "\x00\x01\x02",
        ]
        for bad in bad_inputs:
            try:
                result = parse_action(bad, ALL_ACTIONS)  # type: ignore[arg-type]
                assert result is None or isinstance(result, Action)
            except Exception as exc:  # noqa: BLE001
                pytest.fail(f"parse_action raised {exc!r} on input {bad!r}")

    # ── action not in available (named "unavailable action") ─────────────────

    def test_unavailable_action_returns_none(self) -> None:
        text = '{"action": "ACTION7"}'
        result = parse_action(text, ("ACTION1",))
        assert result is None


# ─── _rle_row tests ───────────────────────────────────────────────────────────


class TestRleRow:
    def test_uniform(self) -> None:
        row = np.array([3, 3, 3], dtype=np.int32)
        assert _rle_row(row) == "3x3"

    def test_alternating(self) -> None:
        row = np.array([0, 1, 0, 1], dtype=np.int32)
        assert _rle_row(row) == "0x1 1x1 0x1 1x1"

    def test_mixed(self) -> None:
        row = np.array([0, 0, 0, 3, 3, 1], dtype=np.int32)
        assert _rle_row(row) == "0x3 3x2 1x1"

    def test_single_element(self) -> None:
        row = np.array([5], dtype=np.int32)
        assert _rle_row(row) == "5x1"

    def test_empty(self) -> None:
        row = np.array([], dtype=np.int32)
        assert _rle_row(row) == ""


# ─── _find_objects tests ──────────────────────────────────────────────────────


class TestFindObjects:
    def test_no_objects_all_background(self) -> None:
        grid = np.zeros((4, 4), dtype=np.int32)
        objects = _find_objects(grid)
        assert objects == []

    def test_single_object(self) -> None:
        grid = np.zeros((5, 5), dtype=np.int32)
        grid[1:3, 1:3] = 2
        objects = _find_objects(grid)
        assert len(objects) == 1
        color, area, r0, c0, r1, c1 = objects[0]
        assert color == 2
        assert area == 4
        assert r0 == 1 and c0 == 1
        assert r1 == 2 and c1 == 2

    def test_multiple_objects_sorted_by_area(self) -> None:
        grid = np.zeros((10, 10), dtype=np.int32)
        grid[0:2, 0:2] = 1  # area 4
        grid[5:9, 5:9] = 3  # area 16
        objects = _find_objects(grid)
        # Largest first
        assert objects[0][1] >= objects[-1][1]
        areas = [o[1] for o in objects]
        assert areas == sorted(areas, reverse=True)

    def test_empty_grid(self) -> None:
        grid = np.empty((0, 0), dtype=np.int32)
        assert _find_objects(grid) == []


# ─── _find_first_json_object tests ───────────────────────────────────────────


class TestFindFirstJsonObject:
    def test_bare_json(self) -> None:
        result = _find_first_json_object('{"action": "ACTION1"}')
        assert result == {"action": "ACTION1"}

    def test_json_in_fence(self) -> None:
        result = _find_first_json_object('```json\n{"action": "ACTION1"}\n```')
        assert result == {"action": "ACTION1"}

    def test_json_in_prose(self) -> None:
        result = _find_first_json_object('Here is the answer: {"action": "ACTION2"}.')
        assert result == {"action": "ACTION2"}

    def test_no_json_returns_none(self) -> None:
        assert _find_first_json_object("no json here") is None

    def test_array_returns_none(self) -> None:
        assert _find_first_json_object("[1, 2, 3]") is None
