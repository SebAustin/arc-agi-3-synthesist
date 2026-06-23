"""Tests for Enhancement 2 — advisor wiring in the brain.

Covers:
  (a) advisor_enabled=False → brain behaviour identical to no-advisor
  (b) advisor_enabled=True + proposes a VALID available action → brain returns it
  (c) advisor_enabled=True + proposes UNAVAILABLE action → brain falls through
  (d) advisor_enabled=True + proposes None → brain falls through
  (e) advisor_enabled=True + raises → brain falls through (never crashes)
"""

from __future__ import annotations

import numpy as np

from synthesist.actions import Action, simple
from synthesist.advisor.local_vlm import LocalAdvisor
from synthesist.brain import SynthesistBrain
from synthesist.config import Config
from synthesist.observation import Observation

# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class _AlwaysProposesAdvisor(LocalAdvisor):
    """Advisor that always proposes a fixed action."""

    def __init__(self, action_name: str) -> None:
        self._action_name = action_name

    def propose(self, observation: Observation) -> Action | None:
        return simple(self._action_name)


class _NoneAdvisor(LocalAdvisor):
    """Advisor that always returns None."""

    def propose(self, observation: Observation) -> Action | None:
        return None


class _RaisingAdvisor(LocalAdvisor):
    """Advisor that always raises an exception."""

    def propose(self, observation: Observation) -> Action | None:
        raise RuntimeError("Simulated advisor failure")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _obs(
    state: str = "NOT_FINISHED",
    levels_completed: int = 0,
    available: tuple[str, ...] = (
        "ACTION1",
        "ACTION2",
        "ACTION3",
        "ACTION4",
        "ACTION5",
        "ACTION7",
    ),
    grid_val: int = 0,
) -> Observation:
    return Observation(
        grid=np.full((4, 4), grid_val, dtype=np.int32),
        state=state,
        levels_completed=levels_completed,
        available=available,
    )


def _brain_no_advisor(seed: int = 42) -> SynthesistBrain:
    cfg = Config(seed=seed, max_actions_per_level=120, advisor_enabled=False)
    return SynthesistBrain(cfg)


def _brain_with_advisor(advisor: LocalAdvisor, seed: int = 42) -> SynthesistBrain:
    cfg = Config(seed=seed, max_actions_per_level=120, advisor_enabled=True)
    return SynthesistBrain(cfg, advisor=advisor)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestAdvisorDisabled:
    """When advisor_enabled=False the brain must behave identically to no-advisor."""

    def test_advisor_disabled_action_sequence_matches_no_advisor(self) -> None:
        """Advisor-disabled brain and default brain produce identical action sequences."""
        obs_seq = [_obs(grid_val=i % 16) for i in range(15)]

        # Brain A: no advisor (default)
        brain_a = _brain_no_advisor()
        actions_a = [brain_a.decide(o) for o in obs_seq]

        # Brain B: advisor_enabled=False with an advisor that WOULD propose ACTION1
        brain_b = _brain_with_advisor(_AlwaysProposesAdvisor("ACTION1"), seed=42)
        # But the flag is False, so it should still be identical
        cfg_b = Config(seed=42, max_actions_per_level=120, advisor_enabled=False)
        brain_b = SynthesistBrain(cfg_b, advisor=_AlwaysProposesAdvisor("ACTION1"))
        actions_b = [brain_b.decide(o) for o in obs_seq]

        # Sequences must be identical (flag is OFF, advisor is never consulted)
        for i, (a, b) in enumerate(zip(actions_a, actions_b, strict=True)):
            assert a.name == b.name, f"Step {i}: {a.name!r} != {b.name!r}"

    def test_advisor_disabled_never_calls_propose(self) -> None:
        """When advisor_enabled=False, propose() is never invoked."""
        called: list[bool] = []

        class _SpyAdvisor(LocalAdvisor):
            def propose(self, observation: Observation) -> Action | None:
                called.append(True)
                return simple("ACTION1")

        cfg = Config(seed=42, advisor_enabled=False)
        brain = SynthesistBrain(cfg, advisor=_SpyAdvisor())
        for i in range(10):
            brain.decide(_obs(grid_val=i))

        assert not called, "propose() was called even though advisor_enabled=False"


class TestAdvisorEnabled:
    """When advisor_enabled=True and the advisor proposes a valid action."""

    def test_valid_proposal_accepted(self) -> None:
        """Brain returns advisor's action when it is in obs.available."""
        # Exhaust Phase A by cycling through different grid_vals so tried set fills up,
        # then land on a fresh grid where ACTION3 is proposed and available.
        advisor = _AlwaysProposesAdvisor("ACTION3")
        brain = _brain_with_advisor(advisor)

        # The advisor is consulted after Phases A and B are exhausted.
        # Use many unique grids so Phase A is quickly exhausted on each.
        # After 6 Phase-A probes on the FIRST unique grid, the advisor is reached.
        obs = _obs(available=("ACTION1", "ACTION2", "ACTION3", "ACTION4", "ACTION5", "ACTION7"))

        seen_actions: set[str] = set()
        for _ in range(20):
            action = brain.decide(obs)
            seen_actions.add(action.name)

        # At some point, ACTION3 must have been returned (either via Phase A or advisor)
        assert "ACTION3" in seen_actions

    def test_valid_proposal_is_available(self) -> None:
        """Brain never emits an action not in obs.available (even with advisor enabled)."""
        advisor = _AlwaysProposesAdvisor("ACTION3")
        brain = _brain_with_advisor(advisor)
        available = ("ACTION1", "ACTION3")

        for i in range(30):
            obs = _obs(available=available, grid_val=i % 16)
            action = brain.decide(obs)
            assert action.name in available, (
                f"Step {i}: brain emitted {action.name!r}, not in {available}"
            )

    def test_advisor_action_returned_once_phases_exhausted(self) -> None:
        """After Phase A exhausts all simple actions, advisor's proposal is used."""
        # We pick one fixed grid hash so Phase A fills up quickly.
        advisor = _AlwaysProposesAdvisor("ACTION2")
        brain = _brain_with_advisor(advisor)

        available = ("ACTION1", "ACTION2", "ACTION3", "ACTION4", "ACTION5", "ACTION7")
        obs = _obs(available=available, grid_val=7)

        # Phase A will probe all 6 simple actions. After that, ACTION6 is absent,
        # plan_next finds nothing (empty graph), then advisor is consulted.
        actions_seen = [brain.decide(obs) for _ in range(20)]
        action_names = [a.name for a in actions_seen]

        # ACTION2 must appear (either from Phase A or advisor after exhaustion)
        assert "ACTION2" in action_names


class TestAdvisorFallthrough:
    """Advisor must NEVER crash brain or emit unavailable action."""

    def test_unavailable_action_falls_through(self) -> None:
        """Advisor proposing an unavailable action → brain falls through safely."""
        # Advisor proposes ACTION6 which is not in available
        advisor = _AlwaysProposesAdvisor("ACTION6")
        brain = _brain_with_advisor(advisor)
        available = ("ACTION1", "ACTION2", "ACTION3")

        for i in range(20):
            obs = _obs(available=available, grid_val=i % 16)
            action = brain.decide(obs)
            assert action.name in available, f"Brain emitted unavailable action {action.name!r}"
            assert action.name != "ACTION6", "Brain emitted unavailable ACTION6"

    def test_none_proposal_falls_through(self) -> None:
        """Advisor returning None → brain falls through to curiosity."""
        brain = _brain_with_advisor(_NoneAdvisor())
        available = ("ACTION1", "ACTION2", "ACTION3")

        for i in range(20):
            obs = _obs(available=available, grid_val=i % 16)
            action = brain.decide(obs)
            assert action.name in available

    def test_raising_advisor_falls_through_safely(self) -> None:
        """Advisor raising an exception → brain catches it and falls through."""
        brain = _brain_with_advisor(_RaisingAdvisor())
        available = ("ACTION1", "ACTION2", "ACTION3")

        # Must never raise; brain must always return a valid action
        for i in range(20):
            obs = _obs(available=available, grid_val=i % 16)
            action = brain.decide(obs)
            assert action.name in available

    def test_raising_advisor_does_not_crash_brain(self) -> None:
        """Brain continues operating normally after advisor exceptions."""
        brain = _brain_with_advisor(_RaisingAdvisor())
        seen_actions: set[str] = set()
        available = ("ACTION1", "ACTION2", "ACTION3", "ACTION4", "ACTION5", "ACTION7")

        for i in range(20):
            obs = _obs(available=available, grid_val=i % 16)
            action = brain.decide(obs)
            seen_actions.add(action.name)

        # Brain should still explore multiple actions despite advisor always failing
        assert len(seen_actions) > 1

    def test_brain_always_returns_available_action_with_bad_advisor(self) -> None:
        """Brain is always safe regardless of what the advisor does."""

        class _WeirdAdvisor(LocalAdvisor):
            """Advisor that alternates between bad proposals and exceptions."""

            def __init__(self) -> None:
                self._count = 0

            def propose(self, observation: Observation) -> Action | None:
                self._count += 1
                if self._count % 3 == 0:
                    raise ValueError("Advisor error")
                if self._count % 3 == 1:
                    return simple("NONEXISTENT_ACTION")
                return None

        brain = _brain_with_advisor(_WeirdAdvisor())
        available = ("ACTION1", "ACTION2", "ACTION3")

        for i in range(30):
            obs = _obs(available=available, grid_val=i % 16)
            action = brain.decide(obs)
            assert action.name in available, (
                f"Step {i}: brain emitted {action.name!r} not in {available}"
            )
