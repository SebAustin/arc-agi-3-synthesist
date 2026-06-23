"""Synthesist Brain — core decision engine.

This module has ZERO arcengine imports.  It operates exclusively on
``Observation`` and ``Action`` types defined in this package.

State machine (per ``decide`` call):
  1. NOT_PLAYED / GAME_OVER  → RESET  (reset attempt counters; keep cross-attempt memory)
  2. Update world model from (last_obs, last_action, current_obs)
  3. Replay cached winning sequence if available for current level
  4. Phase A — probe untried simple actions in this state-context
  5. Phase B — probe salient ACTION6 coordinates
  5.5 Advisor (optional, flag-gated) — consult LocalAdvisor if enabled
  6. Planning step A — BFS toward goal-adjacent frontier (plan_next)
  6.5 Planning step B — frontier-directed deepening (plan_next_toward_frontier)
  7. Curiosity fallback — top of ranked actions
  8. Budget guard — RESET if level exhausted or near deadline
"""

from __future__ import annotations

import logging
import random

import numpy as np

from synthesist.actions import Action, reset, simple
from synthesist.advisor.local_vlm import LocalAdvisor
from synthesist.config import Config
from synthesist.explore.coord_probe import salient_coordinates
from synthesist.explore.curiosity import rank_actions
from synthesist.explore.simple_probe import next_untried_simple
from synthesist.model.graph import TransitionGraph
from synthesist.model.hypotheses import ActionModel
from synthesist.model.state_hash import canonical_hash
from synthesist.observation import Observation
from synthesist.perception.diff import ChangedCells, classify_effect, grid_diff
from synthesist.perception.segment import Object, connected_components, estimate_background
from synthesist.plan.budget import Budget
from synthesist.plan.search import plan_next, plan_next_toward_frontier
from synthesist.solutions.cache import SolutionCache

logger = logging.getLogger(__name__)

# Actions tried in the current state-context during Phase A probing
_TriedSet = set[str]


class SynthesistBrain:
    """Per-game decision brain for the Synthesist agent.

    Instantiated once per game_id.  Maintains all per-game state:
    action model, transition graph, solution cache, budget, and the
    last observation/action pair for world-model updates.

    Args:
        config:  Tunable parameters (seed, budgets, k_coords, …).
        advisor: Optional ``LocalAdvisor`` instance for injection in tests.
                 When None (default) a fresh ``LocalAdvisor()`` stub is used.
    """

    def __init__(
        self,
        config: Config,
        advisor: LocalAdvisor | None = None,
    ) -> None:
        self._cfg = config
        self._rng = random.Random(config.seed)
        # Advisor: injected for tests; defaults to no-op stub
        self._advisor: LocalAdvisor = advisor if advisor is not None else LocalAdvisor()

        # Per-game world model
        self._action_model = ActionModel()
        self._graph = TransitionGraph()
        self._solution_cache = SolutionCache()
        self._budget = Budget(
            max_actions_per_level=config.max_actions_per_level,
            deadline_seconds=config.deadline_seconds,
            safety_margin_seconds=config.safety_margin_seconds,
        )

        # Per-call bookkeeping
        self._last_obs: Observation | None = None
        self._last_action: Action | None = None
        self._current_level: int = 0

        # Consecutive no-progress attempts (level-budget exhaustions / GAME_OVERs
        # with no level-up). Drives should_give_up(); reset to 0 on any level-up.
        self._failed_attempts: int = 0

        # Phase-A: actions tried in the current state-context (state-hash-keyed)
        self._tried_in_context: dict[str, _TriedSet] = {}

        # Phase-B: ACTION6 coords tried in the current state-context
        self._tried_coords: dict[str, set[tuple[int, int]]] = {}

        # Most recent segmented objects and change diff
        self._objects: list[Object] = []
        self._changed_cells: ChangedCells = ChangedCells(cells=frozenset(), before={}, after={})

        # Replay state
        self._replaying: bool = False

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def decide(self, obs: Observation) -> Action:
        """Choose the next action given the current observation.

        Args:
            obs: Latest environment observation.

        Returns:
            The chosen ``Action``.  Guaranteed to be in ``obs.available``
            unless ``obs.available`` is empty (returns RESET in that case).
        """
        # Guard: empty available set
        if not obs.available:
            logger.warning("No available actions; returning RESET")
            self._last_obs = obs
            self._last_action = reset()
            return reset()

        # ── Step 1: terminal / restart states ──────────────────────────
        if obs.state in ("NOT_PLAYED", "GAME_OVER"):
            if obs.state == "GAME_OVER":
                self._failed_attempts += 1
            logger.debug("State=%s → RESET", obs.state)
            self._on_reset(obs)
            return reset()

        # ── Step 2: update world model ──────────────────────────────────
        self._update_model(obs)

        # ── Step 8a: budget / deadline guard (checked early) ───────────
        if self._budget.near_deadline():
            logger.info("Near global deadline → RESET")
            action = reset()
            self._record(obs, action)
            return action

        if self._budget.level_exhausted():
            self._failed_attempts += 1
            logger.info(
                "Level budget exhausted → RESET (failed_attempts=%d)", self._failed_attempts
            )
            action = reset()
            self._on_reset(obs)
            return action

        # Current state hash
        current_hash = canonical_hash(obs.grid) if not obs.is_empty_grid() else "empty"

        # ── Step 3: replay cached winning sequence ──────────────────────
        if self._solution_cache.is_replaying(self._current_level):
            replay_action = self._solution_cache.next_replay_action(self._current_level)
            if replay_action is not None and replay_action.name in obs.available:
                logger.debug("Replay action: %s", replay_action.name)
                self._record(obs, replay_action)
                return replay_action
            else:
                # Replay done or action unavailable — fall through
                logger.debug("Replay exhausted or action unavailable")

        # ── Step 4: Phase A — simple probe ─────────────────────────────
        tried = self._tried_in_context.setdefault(current_hash, set())
        next_simple = next_untried_simple(obs.available, tried)
        if next_simple is not None:
            action = simple(next_simple)
            tried.add(next_simple)
            logger.debug("Phase A simple probe: %s", next_simple)
            self._record(obs, action)
            return action

        # ── Step 5: Phase B — ACTION6 coordinate probe ─────────────────
        if "ACTION6" in obs.available:
            coords = salient_coordinates(
                obs.grid, self._objects, self._changed_cells, k=self._cfg.k_coords
            )
            tried_coords = self._tried_coords.setdefault(current_hash, set())
            for x, y in coords:
                if (x, y) not in tried_coords:
                    from synthesist.actions import complex_action

                    action = complex_action(x, y)
                    tried_coords.add((x, y))
                    logger.debug("Phase B coord probe: ACTION6 x=%d y=%d", x, y)
                    self._record(obs, action)
                    return action

        # ── Step 5.5: Advisor (flag-gated, default OFF) ────────────────
        if self._cfg.advisor_enabled:
            advisor_action = self._consult_advisor(obs)
            if advisor_action is not None:
                self._record(obs, advisor_action)
                return advisor_action

        # ── Step 6: Planning A — BFS toward goal-adjacent frontier ──────
        plan_action = plan_next(self._graph, current_hash, obs.available)
        if plan_action is not None and plan_action.name in obs.available:
            logger.debug("Plan action: %s", plan_action.name)
            self._record(obs, plan_action)
            return plan_action

        # ── Step 6.5: Planning B — frontier-directed deepening ──────────
        frontier_action = plan_next_toward_frontier(
            self._graph,
            current_hash,
            obs.available,
            action_model=self._action_model,
        )
        if frontier_action is not None and frontier_action.name in obs.available:
            logger.debug("Frontier plan action: %s", frontier_action.name)
            self._record(obs, frontier_action)
            return frontier_action

        # ── Step 7: Curiosity fallback ──────────────────────────────────
        ranked = rank_actions(
            obs,
            self._action_model,
            self._graph,
            current_hash,
            self._objects,
            self._changed_cells,
            self._rng,
            k=self._cfg.k_coords,
        )
        for candidate in ranked:
            if candidate.name in obs.available:
                logger.debug("Curiosity action: %s", candidate.name)
                self._record(obs, candidate)
                return candidate

        # Ultimate fallback — return first available non-RESET action or RESET
        for name in obs.available:
            if name != "RESET":
                action = simple(name) if name != "ACTION6" else reset()
                self._record(obs, action)
                return action

        self._record(obs, reset())
        return reset()

    def should_give_up(self) -> bool:
        """Whether to abandon this game to conserve the shared global budget.

        Consumed by ``Synthesist.is_done`` so the framework loop exits and the
        game's thread ends, freeing wall-clock for games still winnable. Triggers
        when the global deadline is near, or after ``max_failed_attempts``
        consecutive no-progress attempts (level-budget exhaustions / GAME_OVERs).
        Never fires while the agent is making progress (the counter resets on
        every level-up).

        Returns:
            True if the agent should stop playing this game.
        """
        if self._budget.near_deadline():
            return True
        return self._failed_attempts >= self._cfg.max_failed_attempts

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _on_reset(self, obs: Observation) -> None:
        """Handle NOT_PLAYED / GAME_OVER: reset attempt counters, keep memory."""
        self._solution_cache.reset_attempt()
        self._budget.reset_level()
        self._last_obs = obs
        self._last_action = reset()
        self._replaying = False

    def _update_model(self, obs: Observation) -> None:
        """Update action model, graph, solution cache, and budget from the new obs."""
        if self._last_obs is None or self._last_action is None:
            self._last_obs = obs
            return

        prev_obs = self._last_obs
        action_name = self._last_action.name

        # Compute diff
        prev_grid = prev_obs.grid
        cur_grid = obs.grid

        if not isinstance(prev_grid, np.ndarray):
            prev_grid = np.array(prev_grid, dtype=np.int32)
        if not isinstance(cur_grid, np.ndarray):
            cur_grid = np.array(cur_grid, dtype=np.int32)

        self._changed_cells = grid_diff(prev_grid, cur_grid)

        # Segment current grid
        if not obs.is_empty_grid():
            bg = estimate_background(obs.grid)
            self._objects = connected_components(obs.grid, bg)
        else:
            self._objects = []

        # Classify effect
        effect = classify_effect(
            prev_grid,
            cur_grid,
            prev_obs.levels_completed,
            obs.levels_completed,
            obs.state,
        )

        # Record into action model
        self._action_model.record(action_name, effect)

        # Record into graph
        prev_hash = canonical_hash(prev_grid) if prev_grid.size > 0 else "empty"
        cur_hash = canonical_hash(cur_grid) if cur_grid.size > 0 else "empty"
        self._graph.add(prev_hash, action_name, cur_hash, effect)

        # Level-up / WIN handling
        if effect in ("LEVEL_UP", "WIN"):
            self._failed_attempts = 0  # progress made — reset the give-up counter
            self._solution_cache.commit_level(self._current_level)
            if effect == "LEVEL_UP":
                self._current_level = obs.levels_completed
                self._budget.note_level_up()
                # Start replaying new level if we have a cached sequence
                if self._solution_cache.best_known_sequence(self._current_level):
                    self._solution_cache.start_replay(self._current_level)
            logger.info("Effect=%s levels=%d", effect, obs.levels_completed)

        logger.debug(
            "effect=%s action=%s levels=%d",
            effect,
            action_name,
            obs.levels_completed,
        )

    def _consult_advisor(self, obs: Observation) -> Action | None:
        """Safely consult the LocalAdvisor and validate its proposal.

        Hard safety guarantees:
        - Any exception from ``advisor.propose`` is caught; brain falls through.
        - None return from advisor → fall through.
        - Proposed action name not in ``obs.available`` → log and fall through.
        - The advisor can NEVER crash the brain or emit an unavailable action.

        Args:
            obs: Current environment observation.

        Returns:
            Validated ``Action`` if the advisor proposes one, else None.
        """
        try:
            proposal = self._advisor.propose(obs)
        except Exception:
            logger.warning("Advisor raised an exception; falling through", exc_info=True)
            return None

        if proposal is None:
            return None

        if proposal.name not in obs.available:
            logger.warning(
                "Advisor proposed unavailable action %r (available: %s); falling through",
                proposal.name,
                obs.available,
            )
            return None

        logger.debug("Advisor proposal accepted: %s", proposal.name)
        return proposal

    def _record(self, obs: Observation, action: Action) -> None:
        """Store obs/action for the next world-model update."""
        self._last_obs = obs
        self._last_action = action
        self._budget.note_action()
        self._solution_cache.record_action(action)
