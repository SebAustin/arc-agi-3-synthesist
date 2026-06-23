"""Tests for explore.curiosity — action ranking."""

from __future__ import annotations

import random

import numpy as np

from synthesist.explore.curiosity import rank_actions
from synthesist.model.graph import TransitionGraph
from synthesist.model.hypotheses import ActionModel
from synthesist.observation import Observation
from synthesist.perception.diff import ChangedCells


def _obs(available: tuple[str, ...]) -> Observation:
    return Observation(
        grid=np.zeros((4, 4), dtype=np.int32),
        state="NOT_FINISHED",
        levels_completed=0,
        available=available,
    )


def _empty_diff() -> ChangedCells:
    return ChangedCells(cells=frozenset(), before={}, after={})


class TestRankActions:
    def _rng(self) -> random.Random:
        return random.Random(42)

    def test_empty_available_returns_reset(self) -> None:
        obs = _obs(())
        result = rank_actions(
            obs, ActionModel(), TransitionGraph(), "H", [], _empty_diff(), self._rng()
        )
        assert len(result) == 1
        assert result[0].name == "RESET"

    def test_reset_not_in_ranked_output(self) -> None:
        obs = _obs(("RESET", "ACTION1", "ACTION2"))
        result = rank_actions(
            obs, ActionModel(), TransitionGraph(), "H", [], _empty_diff(), self._rng()
        )
        names = [a.name for a in result]
        assert "RESET" not in names

    def test_confirmed_noop_ranked_last(self) -> None:
        model = ActionModel()
        model.record("ACTION1", "NULL")
        model.record("ACTION1", "NULL")
        model.record("ACTION2", "CHANGED")

        obs = _obs(("ACTION1", "ACTION2"))
        result = rank_actions(obs, model, TransitionGraph(), "H", [], _empty_diff(), self._rng())
        names = [a.name for a in result]
        # ACTION2 (productive) should come before ACTION1 (noop)
        assert names.index("ACTION2") < names.index("ACTION1")

    def test_goal_signal_boosts_action(self) -> None:
        model = ActionModel()
        model.record("ACTION3", "LEVEL_UP")

        obs = _obs(("ACTION3", "ACTION4"))
        result = rank_actions(obs, model, TransitionGraph(), "H", [], _empty_diff(), self._rng())
        names = [a.name for a in result]
        assert names[0] == "ACTION3"

    def test_action6_expands_to_coord_probes(self) -> None:
        obs = _obs(("ACTION6",))
        result = rank_actions(
            obs, ActionModel(), TransitionGraph(), "H", [], _empty_diff(), self._rng()
        )
        # All results should be ACTION6 with coords
        assert len(result) > 0
        for a in result:
            assert a.name == "ACTION6"
            assert a.x is not None
            assert a.y is not None

    def test_deterministic_with_same_seed(self) -> None:
        obs = _obs(("ACTION1", "ACTION2", "ACTION3"))
        r1 = rank_actions(
            obs, ActionModel(), TransitionGraph(), "H", [], _empty_diff(), random.Random(7)
        )
        r2 = rank_actions(
            obs, ActionModel(), TransitionGraph(), "H", [], _empty_diff(), random.Random(7)
        )
        assert [a.name for a in r1] == [a.name for a in r2]
