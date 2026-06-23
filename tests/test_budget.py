"""Tests for plan.budget — Budget action and deadline guards."""

from __future__ import annotations

import time

from synthesist.plan.budget import Budget


class TestBudget:
    def test_initially_not_exhausted(self) -> None:
        b = Budget(max_actions_per_level=10)
        assert not b.level_exhausted()

    def test_exhausted_after_max_actions(self) -> None:
        b = Budget(max_actions_per_level=3)
        b.note_action()
        b.note_action()
        b.note_action()
        assert b.level_exhausted()

    def test_not_exhausted_before_max(self) -> None:
        b = Budget(max_actions_per_level=5)
        b.note_action()
        b.note_action()
        assert not b.level_exhausted()

    def test_note_level_up_resets_counter(self) -> None:
        b = Budget(max_actions_per_level=2)
        b.note_action()
        b.note_action()
        assert b.level_exhausted()
        b.note_level_up()
        assert not b.level_exhausted()

    def test_reset_level_also_resets_counter(self) -> None:
        b = Budget(max_actions_per_level=1)
        b.note_action()
        assert b.level_exhausted()
        b.reset_level()
        assert not b.level_exhausted()

    def test_near_deadline_false_initially(self) -> None:
        # Generous deadline — should not be near it at start
        b = Budget(deadline_seconds=10_000, safety_margin_seconds=5)
        assert not b.near_deadline()

    def test_near_deadline_true_when_expired(self) -> None:
        # Safety margin larger than deadline → immediately near
        b = Budget(deadline_seconds=0.001, safety_margin_seconds=9999)
        assert b.near_deadline()

    def test_remaining_decreases_over_time(self) -> None:
        b = Budget(deadline_seconds=100)
        r1 = b.remaining()
        time.sleep(0.01)
        r2 = b.remaining()
        assert r2 < r1

    def test_level_action_count(self) -> None:
        b = Budget(max_actions_per_level=10)
        assert b.level_action_count() == 0
        b.note_action()
        b.note_action()
        assert b.level_action_count() == 2
