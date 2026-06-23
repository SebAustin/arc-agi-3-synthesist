"""Tests for the Synthesist agent adapter — arcengine contract compliance."""

from __future__ import annotations

from arcengine import FrameData, GameAction, GameState

from synthesist.agent import Synthesist
from synthesist.config import Config


def _frame(
    state: GameState = GameState.NOT_FINISHED,
    levels_completed: int = 0,
    available: list[int] | None = None,
    grid: list[list[int]] | None = None,
) -> FrameData:
    if available is None:
        available = [0, 1, 2, 3, 4, 5, 6, 7]
    if grid is None:
        grid = [[0, 1], [2, 3]]
    return FrameData(
        game_id="test",
        frame=[grid],
        state=state,
        levels_completed=levels_completed,
        win_levels=2,
        available_actions=available,
    )


def _agent(seed: int = 42) -> Synthesist:
    cfg = Config(seed=seed, max_actions_per_level=120)
    return Synthesist(
        card_id="test-card",
        game_id="test-game",
        agent_name="test",
        ROOT_URL="http://localhost",
        record=False,
        arc_env=None,
        config=cfg,
    )


class TestSynthesistContract:
    def test_is_done_false_on_not_played(self) -> None:
        agent = _agent()
        frame = _frame(state=GameState.NOT_PLAYED)
        assert not agent.is_done([frame], frame)

    def test_is_done_false_on_not_finished(self) -> None:
        agent = _agent()
        frame = _frame(state=GameState.NOT_FINISHED)
        assert not agent.is_done([frame], frame)

    def test_is_done_true_on_win(self) -> None:
        agent = _agent()
        frame = _frame(state=GameState.WIN)
        assert agent.is_done([frame], frame)

    def test_is_done_false_on_game_over(self) -> None:
        """Agent must NOT terminate on GAME_OVER — it must retry."""
        agent = _agent()
        frame = _frame(state=GameState.GAME_OVER)
        assert not agent.is_done([frame], frame)

    def test_choose_action_reset_on_not_played(self) -> None:
        agent = _agent()
        frame = _frame(state=GameState.NOT_PLAYED)
        action = agent.choose_action([frame], frame)
        assert action is GameAction.RESET

    def test_choose_action_reset_on_game_over(self) -> None:
        agent = _agent()
        # First call establishes state
        frame0 = _frame(state=GameState.NOT_FINISHED)
        agent.choose_action([frame0], frame0)
        frame_go = _frame(state=GameState.GAME_OVER)
        action = agent.choose_action([frame_go], frame_go)
        assert action is GameAction.RESET

    def test_choose_action_only_available_actions(self) -> None:
        """Synthesist must NEVER emit an action not in available_actions."""
        agent = _agent()
        available = [1, 2]  # ACTION1 and ACTION2 only
        for i in range(20):
            frame = _frame(available=available, grid=[[i % 16, 0], [0, i % 16]])
            action = agent.choose_action([frame], frame)
            assert action.value in available, (
                f"Step {i}: emitted action id={action.value} not in {available}"
            )

    def test_choose_action_returns_game_action(self) -> None:
        agent = _agent()
        frame = _frame()
        action = agent.choose_action([frame], frame)
        assert isinstance(action, GameAction)

    def test_action6_has_coords_when_selected(self) -> None:
        agent = _agent()
        frame = _frame(available=[0, 1, 2, 3, 4, 5, 6, 7])
        for _ in range(50):
            action = agent.choose_action([frame], frame)
            if action is GameAction.ACTION6:
                data = action.action_data
                assert hasattr(data, "x")
                assert hasattr(data, "y")
                assert 0 <= data.x <= 63
                assert 0 <= data.y <= 63

    def test_fallback_when_primary_unavailable(self) -> None:
        """Agent falls back when its preferred action is not available."""
        agent = _agent()
        # Only RESET is available
        frame = _frame(available=[0])
        action = agent.choose_action([frame], frame)
        assert action is GameAction.RESET

    def test_reasoning_attached(self) -> None:
        agent = _agent()
        frame = _frame()
        action = agent.choose_action([frame], frame)
        assert hasattr(action, "reasoning")
        assert action.reasoning is not None

    def test_1000_steps_never_emit_unavailable(self) -> None:
        """SC-3 compliance: 1000 steps, zero unavailable action violations."""
        agent = _agent(seed=0)
        available = [1, 2, 3]  # ACTION1-3 only
        violations = 0
        grids = [[[v % 16, 0], [0, v % 16]] for v in range(1000)]
        for grid in grids:
            frame = _frame(available=available, grid=grid)
            action = agent.choose_action([frame], frame)
            if action.value not in available:
                violations += 1
        assert violations == 0
