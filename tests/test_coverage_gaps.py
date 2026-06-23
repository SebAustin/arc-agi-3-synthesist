"""Focused tests targeting coverage gaps identified by --cov-report=term-missing.

Modules targeted:
- synthesist/plan/goal_heuristic.py  (0% -> covered)
- synthesist/advisor/local_vlm.py    (0% -> covered)
- synthesist/plan/search.py          (45% -> improved: plan_next_toward_frontier,
                                      action_from_name, no-path branch, ACTION6 branch)
- synthesist/agent.py                (_translate fallback paths: unknown action, not
                                      available, ACTION6 missing coords)
- synthesist/observation.py          (grid_shape on empty/non-empty, empty_grid, grid_from_raw)
- synthesist/actions.py              (validation error paths: unknown name, ACTION6 missing
                                      coords, out-of-range, non-ACTION6 with coords, simple)
- synthesist/brain.py                (near-deadline RESET, replay path, ultimate fallback,
                                      empty-grid segmentation skip, WIN handling)
- synthesist/explore/curiosity.py    (ACTION6 no salient coords, known-edge scoring)
"""

from __future__ import annotations

import random

import numpy as np
import pytest
from arcengine import FrameData, GameAction, GameState

from synthesist.actions import Action, complex_action, reset, simple
from synthesist.advisor.local_vlm import LocalAdvisor
from synthesist.agent import _translate
from synthesist.brain import SynthesistBrain
from synthesist.config import Config
from synthesist.explore.curiosity import rank_actions
from synthesist.model.graph import TransitionGraph
from synthesist.model.hypotheses import ActionModel
from synthesist.observation import (
    Observation,
    empty_grid,
    grid_from_raw,
    make_observation,
)
from synthesist.perception.diff import (
    ChangedCells,
    change_bbox,
    classify_effect,
    grid_diff,
)
from synthesist.perception.segment import connected_components, estimate_background
from synthesist.plan.budget import Budget
from synthesist.plan.goal_heuristic import goal_score
from synthesist.plan.search import action_from_name, plan_next, plan_next_toward_frontier
from synthesist.solutions.cache import SolutionCache

# ---------------------------------------------------------------------------
# Helpers shared across tests
# ---------------------------------------------------------------------------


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


def _obs(
    state: str = "NOT_FINISHED",
    levels_completed: int = 0,
    available: tuple[str, ...] = ("ACTION1", "ACTION2", "ACTION3"),
    grid: np.ndarray | None = None,
) -> Observation:
    if grid is None:
        grid = np.zeros((4, 4), dtype=np.int32)
    return Observation(
        grid=grid,
        state=state,
        levels_completed=levels_completed,
        available=available,
    )


def _empty_diff() -> ChangedCells:
    return ChangedCells(cells=frozenset(), before={}, after={})


# ---------------------------------------------------------------------------
# synthesist/actions.py — validation error paths
# ---------------------------------------------------------------------------


class TestActionValidation:
    def test_unknown_name_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown action name"):
            Action(name="NONEXISTENT")

    def test_action6_missing_x_raises(self) -> None:
        with pytest.raises(ValueError, match="ACTION6 requires x and y"):
            Action(name="ACTION6", x=None, y=5)

    def test_action6_missing_y_raises(self) -> None:
        with pytest.raises(ValueError, match="ACTION6 requires x and y"):
            Action(name="ACTION6", x=3, y=None)

    def test_action6_out_of_range_raises(self) -> None:
        with pytest.raises(ValueError, match="out of range"):
            Action(name="ACTION6", x=100, y=5)

    def test_non_action6_with_x_raises(self) -> None:
        with pytest.raises(ValueError, match="must not carry coordinates"):
            Action(name="ACTION1", x=1, y=None)

    def test_simple_invalid_name_raises(self) -> None:
        with pytest.raises(ValueError, match="not a recognised simple action"):
            simple("RESET")

    def test_valid_action6_boundary_values(self) -> None:
        a = complex_action(0, 0)
        assert a.x == 0 and a.y == 0
        b = complex_action(63, 63)
        assert b.x == 63 and b.y == 63

    def test_reset_action(self) -> None:
        r = reset()
        assert r.name == "RESET"
        assert r.x is None and r.y is None


# ---------------------------------------------------------------------------
# synthesist/observation.py — uncovered helpers
# ---------------------------------------------------------------------------


class TestObservation:
    def test_empty_grid_shape_is_zero(self) -> None:
        g = empty_grid()
        assert g.shape == (0, 0)
        assert g.dtype == np.int32

    def test_grid_from_raw_empty_returns_empty_grid(self) -> None:
        g = grid_from_raw([])
        assert g.size == 0

    def test_grid_from_raw_converts_correctly(self) -> None:
        g = grid_from_raw([[1, 2], [3, 4]])
        assert g.shape == (2, 2)
        assert g[0, 1] == 2
        assert g.dtype == np.int32

    def test_grid_shape_empty_observation(self) -> None:
        obs = Observation(
            grid=empty_grid(),
            state="NOT_FINISHED",
            levels_completed=0,
            available=("ACTION1",),
        )
        assert obs.grid_shape() == (0, 0)

    def test_grid_shape_nonempty_observation(self) -> None:
        obs = Observation(
            grid=np.ones((5, 7), dtype=np.int32),
            state="NOT_FINISHED",
            levels_completed=0,
            available=("ACTION1",),
        )
        assert obs.grid_shape() == (5, 7)

    def test_is_empty_grid_true_on_empty(self) -> None:
        obs = Observation(
            grid=empty_grid(),
            state="NOT_FINISHED",
            levels_completed=0,
            available=(),
        )
        assert obs.is_empty_grid()

    def test_make_observation_empty_raw_frame(self) -> None:
        obs = make_observation(
            raw_frame=[],
            state_name="NOT_FINISHED",
            levels_completed=0,
            available_int_ids=[1, 2],
        )
        assert obs.is_empty_grid()
        assert "ACTION1" in obs.available
        assert "ACTION2" in obs.available

    def test_make_observation_filters_unknown_ids(self) -> None:
        obs = make_observation(
            raw_frame=[[[0, 1]]],
            state_name="NOT_FINISHED",
            levels_completed=0,
            available_int_ids=[1, 99],  # 99 is not a known id
        )
        assert "ACTION1" in obs.available
        assert len(obs.available) == 1  # only ACTION1, 99 is dropped


# ---------------------------------------------------------------------------
# synthesist/advisor/local_vlm.py — stub coverage
# ---------------------------------------------------------------------------


class TestLocalAdvisor:
    def test_propose_returns_none_always(self) -> None:
        advisor = LocalAdvisor()
        obs = Observation(
            grid=np.zeros((4, 4), dtype=np.int32),
            state="NOT_FINISHED",
            levels_completed=0,
            available=("ACTION1",),
        )
        result = advisor.propose(obs)
        assert result is None

    def test_propose_with_varied_observations_returns_none(self) -> None:
        advisor = LocalAdvisor()
        for state in ("NOT_PLAYED", "NOT_FINISHED", "WIN", "GAME_OVER"):
            obs = Observation(
                grid=np.eye(3, dtype=np.int32),
                state=state,
                levels_completed=1,
                available=("ACTION1", "ACTION2"),
            )
            assert advisor.propose(obs) is None


# ---------------------------------------------------------------------------
# synthesist/plan/goal_heuristic.py — complete coverage
# ---------------------------------------------------------------------------


class TestGoalHeuristic:
    def test_empty_available_returns_zero(self) -> None:
        obs = Observation(
            grid=np.zeros((3, 3), dtype=np.int32),
            state="NOT_FINISHED",
            levels_completed=0,
            available=(),
        )
        assert goal_score(obs, ActionModel()) == 0.0

    def test_reset_only_returns_zero(self) -> None:
        obs = Observation(
            grid=np.zeros((3, 3), dtype=np.int32),
            state="NOT_FINISHED",
            levels_completed=0,
            available=("RESET",),
        )
        assert goal_score(obs, ActionModel()) == 0.0

    def test_goal_signal_boosts_score(self) -> None:
        model = ActionModel()
        model.record("ACTION1", "LEVEL_UP")
        obs = Observation(
            grid=np.zeros((3, 3), dtype=np.int32),
            state="NOT_FINISHED",
            levels_completed=0,
            available=("ACTION1",),
        )
        score = goal_score(obs, model)
        # +5.0 for goal signal + fraction bonus
        assert score >= 5.0

    def test_productive_action_boosts_score(self) -> None:
        model = ActionModel()
        model.record("ACTION2", "CHANGED")
        obs = Observation(
            grid=np.zeros((3, 3), dtype=np.int32),
            state="NOT_FINISHED",
            levels_completed=0,
            available=("ACTION2",),
        )
        score = goal_score(obs, model)
        # +2.0 for productive + fraction bonus
        assert score >= 2.0

    def test_null_action_no_bonus(self) -> None:
        model = ActionModel()
        model.record("ACTION3", "NULL")
        obs = Observation(
            grid=np.zeros((3, 3), dtype=np.int32),
            state="NOT_FINISHED",
            levels_completed=0,
            available=("ACTION3",),
        )
        score = goal_score(obs, model)
        # NULL and GAME_OVER effects do not add +2.0
        assert score == 0.0

    def test_game_over_effect_not_counted_as_productive(self) -> None:
        model = ActionModel()
        model.record("ACTION4", "GAME_OVER")
        obs = Observation(
            grid=np.zeros((3, 3), dtype=np.int32),
            state="NOT_FINISHED",
            levels_completed=0,
            available=("ACTION4",),
        )
        score = goal_score(obs, model)
        assert score == 0.0

    def test_multiple_actions_accumulate(self) -> None:
        model = ActionModel()
        model.record("ACTION1", "LEVEL_UP")
        model.record("ACTION2", "CHANGED")
        obs = Observation(
            grid=np.zeros((3, 3), dtype=np.int32),
            state="NOT_FINISHED",
            levels_completed=0,
            available=("ACTION1", "ACTION2"),
        )
        score = goal_score(obs, model)
        # At minimum: 5.0 (goal signal) + 2.0 (productive A1) + 2.0 (productive A2)
        assert score >= 9.0


# ---------------------------------------------------------------------------
# synthesist/plan/search.py — uncovered branches
# ---------------------------------------------------------------------------


class TestPlanSearch:
    def test_plan_next_no_path_returns_none(self) -> None:
        """BFS finds no path to a goal — should return None."""
        g = TransitionGraph()
        g.add("A", "ACTION1", "B", "NULL")
        # No WIN/LEVEL_UP edges -> no goal node
        result = plan_next(g, "A", ("ACTION1",))
        assert result is None

    def test_plan_next_goal_action_not_available_returns_none(self) -> None:
        """Path found but first action not in available set -> None."""
        g = TransitionGraph()
        g.add("A", "ACTION1", "B", "CHANGED")
        g.add("B", "ACTION2", "C", "WIN")
        # Path from A: ACTION1 -> B -> ACTION2 -> C(WIN goal)
        # But ACTION1 is not in available -> None
        result = plan_next(g, "A", ("ACTION2",))
        assert result is None

    def test_plan_next_action6_in_path_returns_none(self) -> None:
        """Plan whose first step is ACTION6 defers to coord probing -> None."""
        g = TransitionGraph()
        g.add("A", "ACTION6", "B", "WIN")
        # B is a goal (incoming WIN edge); path first step is ACTION6 -> None
        result = plan_next(g, "A", ("ACTION6",))
        assert result is None

    def test_plan_next_finds_goal_when_available(self) -> None:
        """When there is a path and the action is available, return it."""
        g = TransitionGraph()
        g.add("A", "ACTION3", "B", "CHANGED")
        g.add("B", "ACTION2", "C", "WIN")
        # C has an incoming WIN edge, so it is a goal.
        # BFS from A: path = [ACTION3, ACTION2]; first = ACTION3
        result = plan_next(g, "A", ("ACTION1", "ACTION2", "ACTION3"))
        assert result is not None
        assert result.name == "ACTION3"

    def test_plan_next_toward_frontier_no_path_returns_none(self) -> None:
        """Empty graph -> no frontier -> returns None."""
        g = TransitionGraph()
        result = plan_next_toward_frontier(g, "A", ("ACTION1",))
        assert result is None

    def test_plan_next_toward_frontier_navigates_to_other_frontier_when_at_frontier(
        self,
    ) -> None:
        """When at a frontier node, the planner navigates toward OTHER frontier nodes.

        A is the current node (tried ACTION1 → already a frontier).
        B is reachable via ACTION1 and still has untried actions (ACTION1, ACTION3,
        etc.) because only ACTION2 has been tried.  The planner finds B as a
        reachable frontier and returns ACTION1 to start navigating there.

        This replaces the old test that expected None — the previous behaviour was
        based on BFS returning [] when the current node matched the frontier
        predicate.  The refactored ``is_useful_frontier`` explicitly excludes
        ``current_hash`` so BFS always navigates *away* from the current position,
        allowing it to find reachable frontier states like B.
        """
        g = TransitionGraph()
        g.add("A", "ACTION1", "B", "NULL")
        g.add("B", "ACTION2", "C", "NULL")
        # B is a frontier (tried: {ACTION2}; all_action_names contains more actions)
        # The planner should return ACTION1 (path A → B)
        result = plan_next_toward_frontier(g, "A", ("ACTION1",))
        assert result is not None
        assert result.name == "ACTION1"

    def test_plan_next_toward_frontier_action6_skipped(self) -> None:
        """Frontier path starting with ACTION6 returns None."""
        g = TransitionGraph()
        g.add("A", "ACTION6", "B", "NULL")
        result = plan_next_toward_frontier(g, "A", ("ACTION6",))
        assert result is None

    def test_action_from_name_simple(self) -> None:
        a = action_from_name("ACTION1")
        assert a.name == "ACTION1"
        assert a.x is None and a.y is None

    def test_action_from_name_action6_with_coords(self) -> None:
        a = action_from_name("ACTION6", x=10, y=20)
        assert a.name == "ACTION6"
        assert a.x == 10 and a.y == 20

    def test_action_from_name_action6_missing_coords_raises(self) -> None:
        with pytest.raises(ValueError, match="requires x and y"):
            action_from_name("ACTION6")


# ---------------------------------------------------------------------------
# synthesist/agent.py — _translate fallback paths
# ---------------------------------------------------------------------------


class TestTranslate:
    def test_unknown_action_name_falls_back_to_reset(self) -> None:
        """_translate with an action name not in GameAction -> RESET."""
        # Build an Action-like object whose name is not a valid GameAction member.
        bad_action = object.__new__(Action)
        object.__setattr__(bad_action, "name", "BOGUS_ACTION_XYZ")
        object.__setattr__(bad_action, "x", None)
        object.__setattr__(bad_action, "y", None)

        frame = _frame(available=[0, 1, 2])
        result = _translate(bad_action, frame)
        assert result is GameAction.RESET

    def test_action_not_in_available_falls_back_to_first_available(self) -> None:
        """When the desired action is not in available_actions, fall back."""
        # ACTION7 (id=7) is not available; only ACTION1 (id=1) and ACTION2 (id=2) are.
        frame = _frame(available=[0, 1, 2])
        action = Action(name="ACTION7")
        result = _translate(action, frame)
        # Should fall back to the first non-RESET available action
        assert result.value in {1, 2}
        assert result is not GameAction.RESET

    def test_action_not_in_available_only_reset_falls_back_to_reset(self) -> None:
        """If no non-RESET action is available, fall back to RESET."""
        frame = _frame(available=[0])  # only RESET
        action = Action(name="ACTION1")
        result = _translate(action, frame)
        assert result is GameAction.RESET

    def test_action6_missing_coords_falls_back_to_reset(self) -> None:
        """ACTION6 without coords -> RESET."""
        # Build a malformed ACTION6 Action (bypass frozen dataclass validation)
        bad_action = object.__new__(Action)
        object.__setattr__(bad_action, "name", "ACTION6")
        object.__setattr__(bad_action, "x", None)
        object.__setattr__(bad_action, "y", None)

        frame = _frame(available=[0, 6])  # ACTION6 is available
        result = _translate(bad_action, frame)
        assert result is GameAction.RESET

    def test_translate_valid_action(self) -> None:
        """Happy path: valid action that is available."""
        action = Action(name="ACTION1")
        frame = _frame(available=[0, 1, 2, 3])
        result = _translate(action, frame)
        assert result is GameAction.ACTION1

    def test_translate_action6_with_coords(self) -> None:
        """ACTION6 with coords: should call set_data and return ACTION6."""
        action = Action(name="ACTION6", x=5, y=10)
        frame = _frame(available=[0, 6])
        result = _translate(action, frame)
        assert result is GameAction.ACTION6


# ---------------------------------------------------------------------------
# synthesist/brain.py — uncovered branches
# ---------------------------------------------------------------------------


class TestBrainUncoveredPaths:
    def test_near_deadline_triggers_reset(self) -> None:
        """Budget near deadline -> brain returns RESET immediately."""
        # Safety margin > deadline -> near_deadline() is True from the start
        cfg = Config(
            deadline_seconds=1.0,
            safety_margin_seconds=9999.0,
            max_actions_per_level=500,
        )
        brain = SynthesistBrain(cfg)
        # Prime the brain with an initial NOT_FINISHED observation
        brain.decide(_obs())
        # Now decide again — near_deadline is already True
        action = brain.decide(_obs())
        assert action.name == "RESET"

    def test_replay_path_followed_when_sequence_cached(self) -> None:
        """Brain follows cached solution on replay after LEVEL_UP."""
        cfg = Config(max_actions_per_level=500, seed=0)
        brain = SynthesistBrain(cfg)

        # Manually install a winning sequence for level 0
        brain._solution_cache.record_action(simple("ACTION1"))
        brain._solution_cache.record_action(simple("ACTION2"))
        brain._solution_cache.commit_level(0)
        brain._solution_cache.start_replay(0)

        # Feed an observation where replay should kick in
        obs = _obs(available=("ACTION1", "ACTION2", "ACTION3"))
        actions_replayed = []
        for _ in range(3):
            a = brain.decide(obs)
            actions_replayed.append(a.name)
            if not brain._solution_cache.is_replaying(0):
                break

        # The first actions should be the cached sequence
        assert "ACTION1" in actions_replayed or "ACTION2" in actions_replayed

    def test_replay_exhausted_falls_through(self) -> None:
        """When replay is exhausted the brain falls through to probing."""
        cfg = Config(max_actions_per_level=500, seed=0)
        brain = SynthesistBrain(cfg)

        # Short 1-action sequence; will exhaust after first step
        brain._solution_cache.record_action(simple("ACTION1"))
        brain._solution_cache.commit_level(0)
        brain._solution_cache.start_replay(0)

        obs = _obs(available=("ACTION1", "ACTION2", "ACTION3"))
        # First decide: replay ACTION1
        brain.decide(obs)
        # Second decide: replay exhausted -> falls through to probing
        action = brain.decide(obs)
        # Should NOT be restricted to just ACTION1; it can pick any available
        assert action.name in {"ACTION1", "ACTION2", "ACTION3"}

    def test_empty_grid_skips_segmentation(self) -> None:
        """Empty grid observation skips connected_components; objects = []."""
        cfg = Config(max_actions_per_level=500)
        brain = SynthesistBrain(cfg)

        # First observation: normal grid to prime _last_obs
        brain.decide(_obs())

        # Second observation: empty grid
        obs_empty = Observation(
            grid=empty_grid(),
            state="NOT_FINISHED",
            levels_completed=0,
            available=("ACTION1", "ACTION2"),
        )
        action = brain.decide(obs_empty)
        assert action.name in {"ACTION1", "ACTION2", "RESET"}
        assert brain._objects == []

    def test_win_effect_resets_failed_attempts(self) -> None:
        """WIN effect causes _failed_attempts to reset to 0."""
        cfg = Config(max_actions_per_level=500)
        brain = SynthesistBrain(cfg)

        # Accumulate some failed attempts
        brain._failed_attempts = 3
        # Prime last_obs
        brain.decide(_obs(levels_completed=0))

        # Feed WIN state observation to _update_model
        obs_win = _obs(state="WIN", levels_completed=0)
        brain._update_model(obs_win)
        assert brain._failed_attempts == 0

    def test_ultimate_fallback_action_non_action6(self) -> None:
        """When all probing paths are exhausted, still returns a valid action."""
        cfg = Config(max_actions_per_level=500, k_coords=0)
        brain = SynthesistBrain(cfg)

        # Exhaust all simple probes in the current context manually
        brain.decide(_obs(available=("ACTION1", "ACTION2")))

        obs = _obs(available=("ACTION1", "ACTION2"))
        action = brain.decide(obs)
        assert action.name in {"ACTION1", "ACTION2", "RESET"}

    def test_update_model_skips_when_no_last_obs(self) -> None:
        """_update_model does nothing when _last_obs is None."""
        cfg = Config()
        brain = SynthesistBrain(cfg)
        assert brain._last_obs is None
        obs = _obs()
        brain._update_model(obs)
        # After this, _last_obs is set but no edge was added to the graph
        assert brain._graph.edge_count() == 0


# ---------------------------------------------------------------------------
# synthesist/explore/curiosity.py — uncovered lines
# ---------------------------------------------------------------------------


class TestCuriosityUncoveredPaths:
    def _rng(self) -> random.Random:
        return random.Random(42)

    def test_action6_no_salient_coords_skipped(self) -> None:
        """When salient coords returns [] (empty grid), ACTION6 is skipped."""
        obs = Observation(
            grid=empty_grid(),
            state="NOT_FINISHED",
            levels_completed=0,
            available=("ACTION6",),
        )
        result = rank_actions(
            obs, ActionModel(), TransitionGraph(), "H", [], _empty_diff(), self._rng()
        )
        # ACTION6 skipped because no salient coords; falls back to reset()
        assert len(result) == 1
        assert result[0].name == "RESET"

    def test_action6_with_valid_grid_expands(self) -> None:
        """ACTION6 on a non-empty grid produces coordinate probes."""
        obs = Observation(
            grid=np.ones((8, 8), dtype=np.int32),
            state="NOT_FINISHED",
            levels_completed=0,
            available=("ACTION6",),
        )
        result = rank_actions(
            obs, ActionModel(), TransitionGraph(), "H", [], _empty_diff(), self._rng()
        )
        assert len(result) > 0
        for a in result:
            assert a.name == "ACTION6"
            assert a.x is not None and a.y is not None

    def test_known_edge_effect_score_used(self) -> None:
        """When an edge is known, the EFFECT_SCORE is used for ranking."""
        model = ActionModel()
        graph = TransitionGraph()
        graph.add("H", "ACTION1", "H2", "CHANGED")

        obs = Observation(
            grid=np.zeros((4, 4), dtype=np.int32),
            state="NOT_FINISHED",
            levels_completed=0,
            available=("ACTION1", "ACTION2"),
        )
        result = rank_actions(obs, model, graph, "H", [], _empty_diff(), self._rng())
        names = [a.name for a in result]
        # ACTION1 has a known edge (CHANGED=4.0); ACTION2 is unseen (3.0 baseline)
        # ACTION1 should score higher
        assert names[0] == "ACTION1"


# ---------------------------------------------------------------------------
# synthesist/plan/budget.py — deadline math edge cases
# ---------------------------------------------------------------------------


class TestBudgetDeadlineMath:
    def test_elapsed_increases_monotonically(self) -> None:
        """elapsed() always returns a non-negative, increasing value."""
        import time

        b = Budget(deadline_seconds=100)
        e1 = b.elapsed()
        time.sleep(0.005)
        e2 = b.elapsed()
        assert 0 <= e1 < e2

    def test_remaining_formula(self) -> None:
        """remaining() = deadline - elapsed, up to float precision."""
        b = Budget(deadline_seconds=1000)
        r = b.remaining()
        assert 0 < r <= 1000

    def test_safety_margin_boundary(self) -> None:
        """near_deadline exactly at boundary: remaining << safety_margin -> True."""
        # deadline=0.001s -> elapsed() already > 0 -> remaining < 0 -> near deadline
        b = Budget(deadline_seconds=0.001, safety_margin_seconds=0.001)
        assert b.near_deadline()

    def test_note_level_up_and_reset_level_are_equivalent(self) -> None:
        b1 = Budget(max_actions_per_level=5)
        b2 = Budget(max_actions_per_level=5)
        for _ in range(5):
            b1.note_action()
            b2.note_action()
        b1.note_level_up()
        b2.reset_level()
        assert b1.level_exhausted() == b2.level_exhausted()
        assert b1.level_action_count() == b2.level_action_count()


# ---------------------------------------------------------------------------
# synthesist/solutions/cache.py — replay exhaustion and pointer behaviour
# ---------------------------------------------------------------------------


class TestSolutionCacheReplayEdgeCases:
    def test_is_replaying_false_when_pointer_past_end(self) -> None:
        cache = SolutionCache()
        cache.record_action(simple("ACTION1"))
        cache.commit_level(0)
        cache.start_replay(0)
        # Drain the sequence
        cache.next_replay_action(0)
        # Pointer is now at 1 which >= len(seq) == 1 -> not replaying
        assert not cache.is_replaying(0)

    def test_next_replay_action_returns_first_when_not_started(self) -> None:
        """next_replay_action defaults pointer to 0 even without start_replay."""
        cache = SolutionCache()
        cache.record_action(simple("ACTION2"))
        cache.commit_level(0)
        # start_replay not called -> _replay_pointer.get(0, 0) == 0
        # So it returns seq[0] = ACTION2
        result = cache.next_replay_action(0)
        assert result is not None
        assert result.name == "ACTION2"

    def test_commit_level_empty_sequence(self) -> None:
        """Committing with an empty buffer stores an empty sequence."""
        cache = SolutionCache()
        cache.commit_level(0)
        seq = cache.best_known_sequence(0)
        assert seq is not None
        assert len(seq) == 0

    def test_multiple_levels_independent(self) -> None:
        cache = SolutionCache()
        cache.record_action(simple("ACTION1"))
        cache.commit_level(0)
        cache.record_action(simple("ACTION2"))
        cache.record_action(simple("ACTION3"))
        cache.commit_level(1)

        assert cache.best_known_sequence(0) is not None
        assert len(cache.best_known_sequence(0)) == 1  # type: ignore[arg-type]
        assert cache.best_known_sequence(1) is not None
        assert len(cache.best_known_sequence(1)) == 2  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# synthesist/perception/segment.py — edge cases
# ---------------------------------------------------------------------------


class TestSegmentEdgeCases:
    def test_estimate_background_single_value_grid(self) -> None:
        g = np.full((3, 3), 7, dtype=np.int32)
        assert estimate_background(g) == 7

    def test_estimate_background_tie_breaks_smaller_value(self) -> None:
        # Equal count of 2 and 3; smaller value wins
        g = np.array([[2, 3], [3, 2]], dtype=np.int32)
        assert estimate_background(g) == 2

    def test_connected_components_empty_grid(self) -> None:
        g = np.empty((0, 0), dtype=np.int32)
        result = connected_components(g, 0)
        assert result == []

    def test_connected_components_all_background(self) -> None:
        g = np.zeros((3, 3), dtype=np.int32)
        result = connected_components(g, 0)
        assert result == []

    def test_connected_components_single_object(self) -> None:
        g = np.array([[0, 0, 0], [0, 5, 0], [0, 0, 0]], dtype=np.int32)
        result = connected_components(g, 0)
        assert len(result) == 1
        assert result[0].color == 5
        assert result[0].size == 1

    def test_connected_components_two_separate_objects(self) -> None:
        g = np.array([[1, 0, 2], [0, 0, 0], [0, 0, 0]], dtype=np.int32)
        result = connected_components(g, 0)
        assert len(result) == 2
        colors = {obj.color for obj in result}
        assert colors == {1, 2}

    def test_connected_components_large_connected_object(self) -> None:
        g = np.ones((4, 4), dtype=np.int32) * 3
        g[0, 0] = 0  # background
        result = connected_components(g, 0)
        assert len(result) == 1
        assert result[0].size == 15


# ---------------------------------------------------------------------------
# synthesist/perception/diff.py — edge cases
# ---------------------------------------------------------------------------


class TestDiffEdgeCases:
    def test_grid_diff_mismatched_shapes_clips(self) -> None:
        prev = np.zeros((4, 4), dtype=np.int32)
        cur = np.zeros((3, 3), dtype=np.int32)
        cur[1, 1] = 5
        diff = grid_diff(prev, cur)
        assert (1, 1) in diff.cells

    def test_grid_diff_empty_prev_returns_empty(self) -> None:
        prev = np.empty((0, 0), dtype=np.int32)
        cur = np.ones((3, 3), dtype=np.int32)
        diff = grid_diff(prev, cur)
        assert diff.is_empty()

    def test_change_bbox_no_change_returns_none(self) -> None:
        diff = ChangedCells(cells=frozenset(), before={}, after={})
        assert change_bbox(diff) is None

    def test_change_bbox_single_cell(self) -> None:
        diff = ChangedCells(
            cells=frozenset([(2, 3)]),
            before={(2, 3): 0},
            after={(2, 3): 1},
        )
        bbox = change_bbox(diff)
        assert bbox == (2, 3, 2, 3)

    def test_classify_effect_win_overrides_all(self) -> None:
        prev = np.zeros((2, 2), dtype=np.int32)
        cur = np.ones((2, 2), dtype=np.int32)
        # Even though grid changed and level_up, WIN takes priority
        assert classify_effect(prev, cur, 0, 1, "WIN") == "WIN"

    def test_classify_effect_game_over(self) -> None:
        prev = np.zeros((2, 2), dtype=np.int32)
        cur = np.zeros((2, 2), dtype=np.int32)
        assert classify_effect(prev, cur, 0, 0, "GAME_OVER") == "GAME_OVER"

    def test_classify_effect_level_up(self) -> None:
        prev = np.zeros((2, 2), dtype=np.int32)
        cur = np.zeros((2, 2), dtype=np.int32)
        assert classify_effect(prev, cur, 0, 1, "NOT_FINISHED") == "LEVEL_UP"

    def test_classify_effect_changed(self) -> None:
        prev = np.zeros((2, 2), dtype=np.int32)
        cur = np.ones((2, 2), dtype=np.int32)
        assert classify_effect(prev, cur, 0, 0, "NOT_FINISHED") == "CHANGED"

    def test_classify_effect_null(self) -> None:
        prev = np.zeros((2, 2), dtype=np.int32)
        cur = np.zeros((2, 2), dtype=np.int32)
        assert classify_effect(prev, cur, 0, 0, "NOT_FINISHED") == "NULL"
