"""Trust-boundary robustness tests (security findings H-1, M-1, M-2).

Untrusted game frames must never crash the agent or corrupt the world model:
ragged grids are rectangularised, oversized grids are cropped to 64×64, and
out-of-range cell values are clamped into [0, 15].
"""

from __future__ import annotations

import numpy as np
from arcengine import FrameData, GameAction, GameState

from synthesist.agent import Synthesist
from synthesist.config import Config
from synthesist.observation import (
    MAX_CELL,
    MAX_GRID_DIM,
    MIN_CELL,
    grid_from_raw,
    make_observation,
    sanitize_grid,
)


class TestGridFromRaw:
    def test_ragged_grid_is_rectangularised(self) -> None:
        # Modal width is 3 (two rows of 3) → short row padded, long row truncated.
        arr = grid_from_raw([[1, 2, 3], [4, 5], [6, 7, 8, 9], [1, 2, 3]])
        assert arr.shape == (4, 3)
        assert arr[1].tolist() == [4, 5, 0]  # padded
        assert arr[2].tolist() == [6, 7, 8]  # truncated

    def test_empty_and_degenerate_inputs(self) -> None:
        assert grid_from_raw([]).size == 0
        assert grid_from_raw([[], []]).size == 0

    def test_rectangular_grid_unchanged(self) -> None:
        arr = grid_from_raw([[1, 2], [3, 4]])
        assert arr.tolist() == [[1, 2], [3, 4]]


class TestSanitizeGrid:
    def test_oversized_grid_cropped(self) -> None:
        big = np.zeros((128, 200), dtype=np.int32)
        out = sanitize_grid(big)
        assert out.shape == (MAX_GRID_DIM, MAX_GRID_DIM)

    def test_out_of_range_cells_clamped(self) -> None:
        grid = np.array([[999, -5], [7, 15]], dtype=np.int32)
        out = sanitize_grid(grid)
        assert out.min() >= MIN_CELL
        assert out.max() <= MAX_CELL
        assert out.tolist() == [[15, 0], [7, 15]]

    def test_empty_passthrough(self) -> None:
        assert sanitize_grid(np.empty((0, 0), dtype=np.int32)).size == 0


class TestMakeObservationBoundary:
    def test_combines_rectangularise_clamp_and_crop(self) -> None:
        raw = [[[999, -1, 5], [3, 4]]]  # ragged + out of range
        obs = make_observation(raw, "NOT_FINISHED", 0, [1, 2, 6])
        rows, cols = obs.grid_shape()
        assert rows <= MAX_GRID_DIM and cols <= MAX_GRID_DIM
        assert obs.grid.min() >= MIN_CELL and obs.grid.max() <= MAX_CELL


class TestAgentNeverCrashesOnBadFrame:
    def _agent(self) -> Synthesist:
        return Synthesist(
            card_id="c",
            game_id="g",
            agent_name="a",
            ROOT_URL="http://localhost",
            record=False,
            arc_env=None,
            config=Config(),
        )

    def test_ragged_frame_returns_valid_action(self) -> None:
        agent = self._agent()
        frame = FrameData(
            game_id="g",
            frame=[[[1, 2, 3], [4, 5]]],  # ragged
            state=GameState.NOT_FINISHED,
            levels_completed=0,
            win_levels=2,
            available_actions=[1, 2, 3],
        )
        action = agent.choose_action([frame], frame)
        assert action.value in {1, 2, 3} or action is GameAction.RESET

    def test_oversized_frame_does_not_raise(self) -> None:
        agent = self._agent()
        huge = [[c % 20 for c in range(120)] for _ in range(120)]  # 120×120, values 0..19
        frame = FrameData(
            game_id="g",
            frame=[huge],
            state=GameState.NOT_FINISHED,
            levels_completed=0,
            win_levels=2,
            available_actions=[1, 2, 6],
        )
        action = agent.choose_action([frame], frame)
        assert action.value in {1, 2, 6} or action is GameAction.RESET
