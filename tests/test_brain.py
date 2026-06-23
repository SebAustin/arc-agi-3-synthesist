"""Tests for brain.py — SynthesistBrain decision invariants."""

from __future__ import annotations

import numpy as np

from synthesist.brain import SynthesistBrain
from synthesist.config import Config
from synthesist.observation import Observation


def _obs(
    state: str = "NOT_FINISHED",
    levels_completed: int = 0,
    available: tuple[str, ...] = ("ACTION1", "ACTION2", "ACTION3", "ACTION4", "ACTION5", "ACTION7"),
    grid_val: int = 0,
) -> Observation:
    return Observation(
        grid=np.full((4, 4), grid_val, dtype=np.int32),
        state=state,
        levels_completed=levels_completed,
        available=available,
    )


def _brain(seed: int = 42) -> SynthesistBrain:
    cfg = Config(seed=seed, max_actions_per_level=120)
    return SynthesistBrain(cfg)


class TestBrainInvariants:
    def test_reset_on_not_played(self) -> None:
        b = _brain()
        obs = _obs(state="NOT_PLAYED", available=("RESET", "ACTION1"))
        action = b.decide(obs)
        assert action.name == "RESET"

    def test_reset_on_game_over(self) -> None:
        b = _brain()
        # First call to set up state
        b.decide(_obs())
        obs = _obs(state="GAME_OVER", available=("RESET", "ACTION1"))
        action = b.decide(obs)
        assert action.name == "RESET"

    def test_never_returns_unavailable_action(self) -> None:
        b = _brain()
        # Only ACTION1 and RESET are available
        available = ("RESET", "ACTION1")
        for i in range(50):
            obs = _obs(available=available, grid_val=i % 16)
            action = b.decide(obs)
            assert action.name in available, f"Step {i}: {action.name!r} not in {available}"

    def test_never_returns_unavailable_action_action6(self) -> None:
        b = _brain()
        # ACTION6 NOT available
        available = ("ACTION1", "ACTION2", "ACTION3")
        for i in range(20):
            obs = _obs(available=available, grid_val=i)
            action = b.decide(obs)
            assert action.name != "ACTION6"

    def test_empty_available_returns_reset(self) -> None:
        b = _brain()
        obs = _obs(available=())
        action = b.decide(obs)
        assert action.name == "RESET"

    def test_probes_all_simple_actions_in_context(self) -> None:
        b = _brain()
        # On the same grid hash, brain should probe different simple actions
        obs = _obs()
        seen_actions: set[str] = set()
        for _ in range(10):
            action = b.decide(obs)
            seen_actions.add(action.name)
        # Should have tried more than one action
        assert len(seen_actions) > 1

    def test_level_up_advances_level_counter(self) -> None:
        b = _brain()
        obs0 = _obs(levels_completed=0)
        b.decide(obs0)
        obs1 = _obs(levels_completed=1)
        b.decide(obs1)
        assert b._current_level == 1

    def test_budget_exhaustion_triggers_reset(self) -> None:
        cfg = Config(seed=42, max_actions_per_level=3)
        b = SynthesistBrain(cfg)
        # Exhaust the budget
        for _ in range(3):
            obs = _obs()
            b.decide(obs)
        # Next call should trigger budget guard
        obs = _obs()
        action = b.decide(obs)
        assert action.name == "RESET"

    def test_action6_requires_x_y_when_returned(self) -> None:
        b = _brain()
        available = ("ACTION1", "ACTION2", "ACTION3", "ACTION4", "ACTION5", "ACTION6", "ACTION7")
        for _ in range(50):
            obs = _obs(available=available)
            action = b.decide(obs)
            if action.name == "ACTION6":
                assert action.x is not None
                assert action.y is not None
                assert 0 <= action.x <= 63
                assert 0 <= action.y <= 63
