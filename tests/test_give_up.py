"""Tests for the abandon-game (give-up) policy and the config-driven action ceiling.

Covers: brain.should_give_up() triggers on repeated no-progress attempts and on
nearing the global deadline, resets on level-up, and the Synthesist adapter raises
MAX_ACTIONS from the framework default (80) to the configured per-game ceiling.
"""

from __future__ import annotations

import numpy as np

from synthesist.agent import Synthesist
from synthesist.brain import SynthesistBrain
from synthesist.config import Config
from synthesist.observation import Observation

_PLAYABLE = ("RESET", "ACTION1", "ACTION2", "ACTION3", "ACTION4", "ACTION5", "ACTION7")


def _obs(state: str = "NOT_FINISHED", levels_completed: int = 0, grid_val: int = 0) -> Observation:
    return Observation(
        grid=np.full((4, 4), grid_val, dtype=np.int32),
        state=state,
        levels_completed=levels_completed,
        available=_PLAYABLE,
    )


class TestGiveUp:
    def test_fresh_brain_does_not_give_up(self) -> None:
        brain = SynthesistBrain(Config())
        assert brain.should_give_up() is False

    def test_gives_up_after_max_failed_attempts(self) -> None:
        cfg = Config(max_failed_attempts=4)
        brain = SynthesistBrain(cfg)
        # Each GAME_OVER with no level-up counts as one failed attempt.
        for _ in range(cfg.max_failed_attempts):
            brain.decide(_obs(state="GAME_OVER"))
        assert brain.should_give_up() is True

    def test_does_not_give_up_below_threshold(self) -> None:
        cfg = Config(max_failed_attempts=4)
        brain = SynthesistBrain(cfg)
        for _ in range(cfg.max_failed_attempts - 1):
            brain.decide(_obs(state="GAME_OVER"))
        assert brain.should_give_up() is False

    def test_gives_up_when_near_deadline(self) -> None:
        # remaining (~100s) <= safety_margin (200s) → near_deadline immediately.
        cfg = Config(deadline_seconds=100.0, safety_margin_seconds=200.0)
        brain = SynthesistBrain(cfg)
        assert brain.should_give_up() is True

    def test_level_up_resets_failed_attempts(self) -> None:
        cfg = Config(max_failed_attempts=3)
        brain = SynthesistBrain(cfg)
        for _ in range(cfg.max_failed_attempts):
            brain.decide(_obs(state="GAME_OVER"))
        assert brain.should_give_up() is True
        # Prime last_obs, then feed a transition where levels_completed increases
        # → classify_effect == LEVEL_UP → failed-attempt counter resets to 0.
        brain.decide(_obs(state="NOT_FINISHED", levels_completed=0, grid_val=1))
        brain.decide(_obs(state="NOT_FINISHED", levels_completed=1, grid_val=2))
        assert brain.should_give_up() is False


class TestActionCeiling:
    def test_max_actions_raised_from_config(self) -> None:
        agent = Synthesist(
            card_id="c",
            game_id="g",
            agent_name="a",
            ROOT_URL="http://localhost",
            record=False,
            arc_env=None,
            config=Config(max_actions_per_game=2000),
        )
        assert agent.MAX_ACTIONS == 2000

    def test_max_actions_default_is_not_framework_floor(self) -> None:
        agent = Synthesist(
            card_id="c",
            game_id="g",
            agent_name="a",
            ROOT_URL="http://localhost",
            record=False,
            arc_env=None,
            config=Config(),
        )
        # The framework default of 80 would starve a >=6-level game.
        assert agent.MAX_ACTIONS > 80
