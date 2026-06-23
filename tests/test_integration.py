"""Integration tests: Synthesist vs Random on mock environments."""

from __future__ import annotations

import pytest

from harness.offline_runner import _run_synthesist
from harness.random_baseline import RandomBaseline
from harness.sim.mock_env import make_navigate_env, make_toggle_env


class TestSynthesistBeatsRandom:
    def _random_result(self, game_name: str, seed: int = 99) -> dict:
        env = make_toggle_env() if game_name == "toggle" else make_navigate_env()
        return RandomBaseline(env, seed=seed).run(max_actions=300)

    def _synthesist_result(self, game_name: str) -> dict:
        env = make_toggle_env() if game_name == "toggle" else make_navigate_env()
        return _run_synthesist(env)

    def test_synthesist_wins_toggle_game(self) -> None:
        result = self._synthesist_result("toggle")
        # Synthesist must complete at least one level
        assert result["levels_completed"] >= 1

    def test_synthesist_wins_navigate_game(self) -> None:
        result = self._synthesist_result("navigate")
        assert result["levels_completed"] >= 1

    def test_synthesist_total_levels_gte_random_toggle(self) -> None:
        s = self._synthesist_result("toggle")
        r = self._random_result("toggle")
        assert s["levels_completed"] >= r["levels_completed"], (
            f"Synthesist={s['levels_completed']} < Random={r['levels_completed']}"
        )

    def test_synthesist_total_levels_gte_random_navigate(self) -> None:
        s = self._synthesist_result("navigate")
        r = self._random_result("navigate")
        assert s["levels_completed"] >= r["levels_completed"], (
            f"Synthesist={s['levels_completed']} < Random={r['levels_completed']}"
        )

    def test_synthesist_efficiency_toggle(self) -> None:
        """Synthesist should use <= actions than random to reach first WIN."""
        s = self._synthesist_result("toggle")
        r = self._random_result("toggle")
        if s["actions_to_first_win"] != 300 and r["actions_to_first_win"] != 300:
            # Both won — compare
            assert s["actions_to_first_win"] <= r["actions_to_first_win"], (
                f"Synthesist used {s['actions_to_first_win']} > Random {r['actions_to_first_win']}"
            )

    def test_mock_env_produces_valid_frame_data(self) -> None:
        """MockEnvironment produces real FrameData objects."""
        from arcengine import FrameData, GameState

        env = make_toggle_env()
        frame = env.reset()
        assert isinstance(frame, FrameData)
        assert frame.state is GameState.NOT_PLAYED
        assert isinstance(frame.frame, list)

    def test_full_offline_runner_executes(self) -> None:
        """Running the offline runner main() does not raise or sys.exit(1)."""
        from harness.offline_runner import main

        # Should complete without raising SystemExit
        try:
            main()
        except SystemExit as e:
            pytest.fail(f"offline_runner.main() exited with code {e.code}")
