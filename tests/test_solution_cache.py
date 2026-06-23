"""Tests for solutions.cache — SolutionCache winning sequence storage."""

from __future__ import annotations

from synthesist.actions import simple
from synthesist.solutions.cache import SolutionCache


class TestSolutionCache:
    def test_best_known_sequence_returns_none_initially(self) -> None:
        cache = SolutionCache()
        assert cache.best_known_sequence(0) is None

    def test_commit_stores_sequence(self) -> None:
        cache = SolutionCache()
        cache.record_action(simple("ACTION1"))
        cache.record_action(simple("ACTION2"))
        cache.commit_level(0)
        seq = cache.best_known_sequence(0)
        assert seq is not None
        assert len(seq) == 2
        assert seq[0].name == "ACTION1"

    def test_shorter_sequence_replaces_longer(self) -> None:
        cache = SolutionCache()
        # Record a 3-action sequence first
        cache.record_action(simple("ACTION1"))
        cache.record_action(simple("ACTION2"))
        cache.record_action(simple("ACTION3"))
        cache.commit_level(0)

        # Then a 2-action sequence
        cache.record_action(simple("ACTION1"))
        cache.record_action(simple("ACTION2"))
        cache.commit_level(0)

        seq = cache.best_known_sequence(0)
        assert seq is not None
        assert len(seq) == 2

    def test_longer_sequence_does_not_replace_shorter(self) -> None:
        cache = SolutionCache()
        cache.record_action(simple("ACTION1"))
        cache.commit_level(0)

        cache.record_action(simple("ACTION1"))
        cache.record_action(simple("ACTION2"))
        cache.commit_level(0)

        seq = cache.best_known_sequence(0)
        assert seq is not None
        assert len(seq) == 1

    def test_reset_attempt_clears_buffer(self) -> None:
        cache = SolutionCache()
        cache.record_action(simple("ACTION1"))
        cache.reset_attempt()
        cache.record_action(simple("ACTION2"))
        cache.commit_level(0)

        seq = cache.best_known_sequence(0)
        assert seq is not None
        assert len(seq) == 1
        assert seq[0].name == "ACTION2"

    def test_replay_not_replaying_initially(self) -> None:
        cache = SolutionCache()
        assert not cache.is_replaying(0)

    def test_replay_returns_actions_in_order(self) -> None:
        cache = SolutionCache()
        cache.record_action(simple("ACTION1"))
        cache.record_action(simple("ACTION3"))
        cache.commit_level(0)
        cache.start_replay(0)
        assert cache.is_replaying(0)
        a1 = cache.next_replay_action(0)
        assert a1 is not None
        assert a1.name == "ACTION1"
        a2 = cache.next_replay_action(0)
        assert a2 is not None
        assert a2.name == "ACTION3"

    def test_replay_exhausted_returns_none(self) -> None:
        cache = SolutionCache()
        cache.record_action(simple("ACTION1"))
        cache.commit_level(0)
        cache.start_replay(0)
        cache.next_replay_action(0)
        assert not cache.is_replaying(0)
        assert cache.next_replay_action(0) is None

    def test_next_replay_action_returns_none_when_no_sequence(self) -> None:
        cache = SolutionCache()
        assert cache.next_replay_action(99) is None
