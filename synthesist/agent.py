"""Synthesist adapter — bridges the arcengine Agent ABC and the core brain.

This is the ONLY module that imports ``arcengine``/``arc_agi`` types.
All logic lives in ``synthesist.brain`` which is pure Python + numpy.
"""

from __future__ import annotations

import logging
from typing import Any, cast

# arcengine imports — only here
from arcengine import FrameData, GameAction, GameState

from synthesist.advisor.local_vlm import LocalAdvisor
from synthesist.brain import SynthesistBrain
from synthesist.config import Config
from synthesist.observation import make_observation

logger = logging.getLogger(__name__)


def _get_agent_base() -> type:
    """Lazily import the Agent ABC from the vendored framework.

    Falls back to a minimal shim when the vendored package is not on sys.path
    (e.g. in pure offline / unit-test mode).

    Returns:
        Agent base class (real or shim).
    """
    try:
        from agents.agent import Agent

        return cast("type", Agent)
    except ImportError:
        pass

    # Minimal shim for offline / CI environments
    from abc import ABC, abstractmethod

    class _AgentShim(ABC):
        """Minimal Agent shim when the competition framework is not installed."""

        MAX_ACTIONS: int = 80
        action_counter: int = 0
        arc_env: Any = None

        def __init__(
            self,
            card_id: str,
            game_id: str,
            agent_name: str,
            ROOT_URL: str,
            record: bool,  # noqa: ARG002
            arc_env: Any,
            tags: list[str] | None = None,
        ) -> None:
            self.card_id = card_id
            self.game_id = game_id
            self.agent_name = agent_name
            self.ROOT_URL = ROOT_URL
            self.arc_env = arc_env
            self.tags = tags or []
            self.frames: list[FrameData] = [FrameData(levels_completed=0, win_levels=0)]
            self.action_counter = 0

        @abstractmethod
        def is_done(self, frames: list[FrameData], latest_frame: FrameData) -> bool: ...

        @abstractmethod
        def choose_action(self, frames: list[FrameData], latest_frame: FrameData) -> GameAction: ...

        def cleanup(self, scorecard: Any = None) -> None:  # noqa: ARG002,B027
            """No-op cleanup for offline shim (intentionally non-abstract)."""

    return _AgentShim


def _build_observation(frame: FrameData) -> Any:
    """Convert ``FrameData`` to a brain-compatible ``Observation``.

    Args:
        frame: Latest ``FrameData`` from the environment.

    Returns:
        ``Observation`` with numpy grid, state name, level count, and
        normalised action-name tuple.
    """
    return make_observation(
        raw_frame=frame.frame,
        state_name=(frame.state.name if hasattr(frame.state, "name") else str(frame.state)),
        levels_completed=frame.levels_completed,
        available_int_ids=list(frame.available_actions),
    )


def _translate(internal_action: Any, frame: FrameData) -> GameAction:
    """Convert an internal ``Action`` to a ``GameAction``.

    If the requested action is not available falls back to the first
    available non-RESET action, then to RESET.

    Args:
        internal_action: ``Action`` returned by the brain.
        frame:           Current ``FrameData`` for availability checking.

    Returns:
        A ``GameAction`` whose integer id is in ``frame.available_actions``.
    """
    available_ids: set[int] = set(frame.available_actions)

    try:
        game_action = GameAction[internal_action.name]
    except KeyError:
        logger.error("Unknown action name %r; falling back to RESET", internal_action.name)
        return GameAction.RESET

    if game_action.value not in available_ids:
        logger.warning(
            "Action %s (id=%d) not in available_actions=%s; falling back",
            internal_action.name,
            game_action.value,
            sorted(available_ids),
        )
        for ga in GameAction:
            if ga is not GameAction.RESET and ga.value in available_ids:
                return ga
        return GameAction.RESET

    if game_action is GameAction.ACTION6:
        if internal_action.x is None or internal_action.y is None:
            logger.error("ACTION6 missing coords; falling back to RESET")
            return GameAction.RESET
        game_action.set_data({"x": internal_action.x, "y": internal_action.y})

    return game_action


def _build_advisor(config: Config) -> LocalAdvisor:
    """Construct the correct advisor for the given config.

    When ``advisor_enabled`` is True AND ``advisor_model_id`` is set, a
    ``ModelAdvisor`` backed by a transformers generator is returned.  In all
    other cases — including the default ``Config()`` — the no-op
    ``LocalAdvisor()`` stub is returned, ensuring zero behaviour change on
    the model-free submission path.

    The transformers/torch imports happen lazily inside
    ``make_transformers_generator`` so this function is safe to call without
    the ``[advisor]`` extra installed.

    Args:
        config: Runtime configuration.

    Returns:
        A ``LocalAdvisor`` instance (real model or no-op stub).
    """
    if not config.advisor_enabled or config.advisor_model_id is None:
        return LocalAdvisor()

    try:
        from synthesist.advisor.model_advisor import ModelAdvisor, make_transformers_generator

        gen = make_transformers_generator(
            config.advisor_model_id,
            max_new_tokens=config.advisor_max_new_tokens,
        )
        logger.info("ModelAdvisor constructed with model %r", config.advisor_model_id)
        return ModelAdvisor(gen, config)
    except Exception:
        logger.warning(
            "Failed to build ModelAdvisor for %r; falling back to no-op stub",
            config.advisor_model_id,
            exc_info=True,
        )
        return LocalAdvisor()


def _make_synthesist_class(agent_base: type) -> type:
    """Construct the Synthesist class dynamically against the resolved base.

    Args:
        agent_base: The Agent ABC (real or shim).

    Returns:
        ``Synthesist`` class ready for instantiation.
    """

    class Synthesist(agent_base):  # type: ignore[misc]
        """Synthesist ARC-AGI-3 agent — offline, model-free, programmatic.

        Subclasses the framework ``Agent`` ABC.  The core decision engine
        lives in ``SynthesistBrain`` which has no arcengine dependency.

        One ``Synthesist`` instance is created per game_id by the Swarm;
        it is NOT shared across games.

        Args:
            card_id:    Competition card identifier.
            game_id:    Game identifier string.
            agent_name: Human-readable agent label.
            ROOT_URL:   Base URL of the ARC environment.
            record:     Whether to enable action recording.
            arc_env:    Wrapped environment handle.
            tags:       Optional list of tagging strings.
            config:     Optional ``Config`` override (defaults to ``Config()``).
        """

        MAX_ACTIONS: int = 80  # Framework loop guard

        def __init__(
            self,
            card_id: str,
            game_id: str,
            agent_name: str,
            ROOT_URL: str,
            record: bool,
            arc_env: Any,
            tags: list[str] | None = None,
            config: Config | None = None,
        ) -> None:
            agent_base.__init__(  # type: ignore[misc]
                self,
                card_id=card_id,
                game_id=game_id,
                agent_name=agent_name,
                ROOT_URL=ROOT_URL,
                record=record,
                arc_env=arc_env,
                tags=tags,
            )
            self._config = config or Config()
            self._brain = SynthesistBrain(self._config, _build_advisor(self._config))
            # The framework loops `while not is_done and action_counter <= MAX_ACTIONS`.
            # The class default (80) caps the WHOLE >=6-level game far too low; the
            # per-level budget + global deadline govern, this is only a safety ceiling.
            self.MAX_ACTIONS = self._config.max_actions_per_game
            logger.info(
                "Synthesist initialised for game_id=%s seed=%d max_actions=%d",
                game_id,
                self._config.seed,
                self.MAX_ACTIONS,
            )

        # ──────────────────────────────────────────────────────────────
        # Agent ABC contract
        # ──────────────────────────────────────────────────────────────

        def is_done(
            self,
            frames: list[FrameData],  # noqa: ARG002
            latest_frame: FrameData,
        ) -> bool:
            """Return True on WIN, or when the brain decides to abandon the game.

            GAME_OVER alone is NOT terminal — the agent retries via RESET. But the
            brain may signal give-up (global deadline near, or repeated no-progress
            attempts) so the framework loop exits and this game's thread frees
            shared wall-clock for games still winnable.

            Args:
                frames:       Full frame history (unused).
                latest_frame: Most recent snapshot.

            Returns:
                True iff the game is WON or the brain says to abandon it.
            """
            return latest_frame.state is GameState.WIN or self._brain.should_give_up()

        def choose_action(
            self,
            frames: list[FrameData],  # noqa: ARG002
            latest_frame: FrameData,
        ) -> GameAction:
            """Delegate to the brain and translate the result to a ``GameAction``.

            Steps:
            1. Build ``Observation`` from ``latest_frame``.
            2. Call ``self._brain.decide(obs)`` → internal ``Action``.
            3. Translate to ``GameAction``; attach coordinates for ACTION6.
            4. Attach a short reasoning string.

            Args:
                frames:       Full frame history (unused by brain).
                latest_frame: Most recent environment snapshot.

            Returns:
                A ``GameAction`` present in ``latest_frame.available_actions``.
            """
            try:
                obs = _build_observation(latest_frame)
                internal_action = self._brain.decide(obs)
                game_action = _translate(internal_action, latest_frame)
                # The framework attaches reasoning dynamically to the GameAction
                # enum member (see random_agent.py); arcengine doesn't declare it.
                game_action.reasoning = f"synthesist:{internal_action.name}"  # type: ignore[attr-defined]
                return game_action
            except Exception:
                # Fail-soft: never let an untrusted/malformed frame crash the
                # framework loop and forfeit the game — fall back to RESET.
                logger.exception("choose_action failed; falling back to RESET")
                return GameAction.RESET

    # Give the dynamic class a stable __name__ for introspection / registration
    Synthesist.__name__ = "Synthesist"
    Synthesist.__qualname__ = "Synthesist"
    return Synthesist


# Build and export the class at module import time
Synthesist: type = _make_synthesist_class(_get_agent_base())
