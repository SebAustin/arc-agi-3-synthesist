"""Integration tests: Synthesist vs Random on mock environments."""

from __future__ import annotations

import pytest

from harness.offline_runner import _run_synthesist
from harness.random_baseline import RandomBaseline
from harness.sim.mock_env import (
    make_combo_env,
    make_pinpoint_env,
    make_toggle_env,
)


class TestSynthesistBeatsRandom:
    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _random_result(
        self,
        game_name: str,
        seed: int = 99,
    ) -> dict[str, int | float]:
        if game_name == "toggle":
            env = make_toggle_env()
        elif game_name == "pinpoint":
            env = make_pinpoint_env()
        elif game_name == "combo":
            env = make_combo_env()
        else:
            raise ValueError(f"Unknown game: {game_name!r}")
        return RandomBaseline(env, seed=seed).run(max_actions=300)

    def _synthesist_result(self, game_name: str) -> dict[str, int | float]:
        if game_name == "toggle":
            env = make_toggle_env()
        elif game_name == "pinpoint":
            env = make_pinpoint_env()
        elif game_name == "combo":
            env = make_combo_env()
        else:
            raise ValueError(f"Unknown game: {game_name!r}")
        return _run_synthesist(env)

    # ------------------------------------------------------------------
    # Per-game: Synthesist completes at least one level
    # ------------------------------------------------------------------

    def test_synthesist_wins_toggle_game(self) -> None:
        result = self._synthesist_result("toggle")
        assert result["levels_completed"] >= 1

    def test_synthesist_wins_pinpoint_game(self) -> None:
        """Synthesist's salient_coordinates finds the target cell in each level."""
        result = self._synthesist_result("pinpoint")
        # Should complete all 3 levels
        assert result["levels_completed"] >= 3

    def test_synthesist_wins_combo_game(self) -> None:
        """Synthesist discovers the ACTION3→ACTION1 sequence via per-state probing."""
        result = self._synthesist_result("combo")
        assert result["levels_completed"] >= 2

    # ------------------------------------------------------------------
    # SC-4: Synthesist >= Random + 1 total levels (aggregate)
    # ------------------------------------------------------------------

    def test_synthesist_total_levels_exceeds_random_plus_one(self) -> None:
        """Aggregate SC-4 gate: Synthesist total levels >= Random total + 1."""
        games = ["toggle", "pinpoint", "combo"]
        s_total = sum(self._synthesist_result(g)["levels_completed"] for g in games)
        r_total = sum(self._random_result(g)["levels_completed"] for g in games)
        assert s_total >= r_total + 1, (
            f"Synthesist ({s_total}) < Random ({r_total}) + 1 — SC-4 violated"
        )

    # ------------------------------------------------------------------
    # Per-game levels: Synthesist >= Random on individual games
    # ------------------------------------------------------------------

    def test_synthesist_total_levels_gte_random_toggle(self) -> None:
        s = self._synthesist_result("toggle")
        r = self._random_result("toggle")
        assert s["levels_completed"] >= r["levels_completed"], (
            f"Synthesist={s['levels_completed']} < Random={r['levels_completed']}"
        )

    def test_synthesist_total_levels_gte_random_pinpoint(self) -> None:
        """Synthesist completes pinpoint levels; Random almost never does."""
        s = self._synthesist_result("pinpoint")
        r = self._random_result("pinpoint")
        assert s["levels_completed"] >= r["levels_completed"], (
            f"Synthesist={s['levels_completed']} < Random={r['levels_completed']}"
        )

    def test_synthesist_total_levels_gte_random_combo(self) -> None:
        s = self._synthesist_result("combo")
        r = self._random_result("combo")
        assert s["levels_completed"] >= r["levels_completed"], (
            f"Synthesist={s['levels_completed']} < Random={r['levels_completed']}"
        )

    # ------------------------------------------------------------------
    # Efficiency: Synthesist <= Random on mean actions to first WIN
    # ------------------------------------------------------------------

    def test_synthesist_efficiency_toggle(self) -> None:
        """Synthesist should use <= actions than random to reach first WIN."""
        s = self._synthesist_result("toggle")
        r = self._random_result("toggle")
        if s["actions_to_first_win"] != 300 and r["actions_to_first_win"] != 300:
            assert s["actions_to_first_win"] <= r["actions_to_first_win"], (
                f"Synthesist used {s['actions_to_first_win']} > Random {r['actions_to_first_win']}"
            )

    def test_synthesist_efficiency_pinpoint(self) -> None:
        """Synthesist's coordinate probe is vastly more efficient than random guessing."""
        s = self._synthesist_result("pinpoint")
        r = self._random_result("pinpoint")
        # Synthesist should win; Random almost certainly doesn't within budget
        assert s["actions_to_first_win"] < r["actions_to_first_win"], (
            f"Synthesist used {s['actions_to_first_win']} >= Random {r['actions_to_first_win']}"
        )

    # ------------------------------------------------------------------
    # Mock env produces valid FrameData
    # ------------------------------------------------------------------

    def test_mock_env_produces_valid_frame_data(self) -> None:
        """MockEnvironment produces real FrameData objects."""
        from arcengine import FrameData, GameState

        env = make_toggle_env()
        frame = env.reset()
        assert isinstance(frame, FrameData)
        assert frame.state is GameState.NOT_PLAYED
        assert isinstance(frame.frame, list)

    def test_pinpoint_env_produces_valid_frame_data(self) -> None:
        """Pinpoint environment produces a 64×64 grid with one non-zero cell."""
        from arcengine import FrameData, GameState

        env = make_pinpoint_env()
        frame = env.reset()
        assert isinstance(frame, FrameData)
        assert frame.state is GameState.NOT_PLAYED
        grid = frame.frame[0]
        assert len(grid) == 64
        assert len(grid[0]) == 64
        # Exactly one non-background cell
        non_bg = sum(cell != 0 for row in grid for cell in row)
        assert non_bg == 1

    def test_combo_env_produces_valid_frame_data(self) -> None:
        """ComboEnvironment produces real FrameData objects in initial state."""
        from arcengine import FrameData, GameState

        env = make_combo_env()
        frame = env.reset()
        assert isinstance(frame, FrameData)
        assert frame.state is GameState.NOT_PLAYED

    # ------------------------------------------------------------------
    # Offline runner end-to-end (tightened assertion)
    # ------------------------------------------------------------------

    def test_full_offline_runner_executes(self) -> None:
        """Running the offline runner main() does not raise or sys.exit(1)."""
        from harness.offline_runner import main

        # Should complete without raising SystemExit
        try:
            main()
        except SystemExit as e:
            pytest.fail(f"offline_runner.main() exited with code {e.code}")
