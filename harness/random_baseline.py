"""Random policy baseline for offline harness comparison.

Mirrors the Random agent from ``agents/templates/random_agent.py`` but
operates directly on a ``MockEnvironment`` or ``ComboEnvironment`` without
requiring the live Swarm infrastructure.
"""

from __future__ import annotations

import random

from arcengine import FrameData, GameAction, GameState

from harness.sim.mock_env import ComboEnvironment, MockEnvironment

# Both MockEnvironment and ComboEnvironment expose reset()/step()/game_name
_AnyEnv = MockEnvironment | ComboEnvironment


class RandomBaseline:
    """Minimal random policy over a mock game environment.

    Chooses actions uniformly at random from the available set, excluding
    RESET (unless the game state requires it).

    Args:
        env:  A ``MockEnvironment`` or ``ComboEnvironment`` instance.
        seed: RNG seed for determinism (default 0).
    """

    def __init__(self, env: _AnyEnv, seed: int = 0) -> None:
        self._env = env
        self._rng = random.Random(seed)

    def run(self, max_actions: int = 200) -> dict[str, int | float]:
        """Play the game until WIN or ``max_actions`` is exhausted.

        Args:
            max_actions: Safety cap on total actions taken.

        Returns:
            Result dict with keys: levels_completed, total_actions,
            actions_to_first_win (or max_actions if never won).
        """
        frame = self._env.reset()
        total_actions = 0
        actions_to_first_win: int | None = None

        for _ in range(max_actions):
            action = self._choose(frame)
            frame = self._env.step(action)
            total_actions += 1

            if frame.state is GameState.WIN and actions_to_first_win is None:
                actions_to_first_win = total_actions
                break

        return {
            "levels_completed": frame.levels_completed,
            "total_actions": total_actions,
            "actions_to_first_win": actions_to_first_win
            if actions_to_first_win is not None
            else max_actions,
        }

    def _choose(self, frame: FrameData) -> GameAction:
        """Choose a random action for the current frame."""
        if frame.state in (GameState.NOT_PLAYED, GameState.GAME_OVER):
            return GameAction.RESET

        available = [GameAction.from_id(i) for i in frame.available_actions]
        candidates = [a for a in available if a is not GameAction.RESET]
        if not candidates:
            return GameAction.RESET

        action = self._rng.choice(candidates)
        if action.is_complex():
            action.set_data({"x": self._rng.randint(0, 63), "y": self._rng.randint(0, 63)})
        return action
