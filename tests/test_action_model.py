"""Tests for model.hypotheses — ActionModel effect tracking."""

from __future__ import annotations

from synthesist.model.hypotheses import ActionModel


class TestActionModel:
    def test_effect_class_unknown_returns_null(self) -> None:
        m = ActionModel()
        assert m.effect_class("ACTION1") == "NULL"

    def test_record_and_effect_class(self) -> None:
        m = ActionModel()
        m.record("ACTION1", "CHANGED")
        m.record("ACTION1", "CHANGED")
        assert m.effect_class("ACTION1") == "CHANGED"

    def test_is_confirmed_noop_false_when_no_observations(self) -> None:
        m = ActionModel()
        assert not m.is_confirmed_noop("ACTION1")

    def test_is_confirmed_noop_false_with_only_one_null(self) -> None:
        m = ActionModel()
        m.record("ACTION1", "NULL")
        assert not m.is_confirmed_noop("ACTION1")

    def test_is_confirmed_noop_true_after_multiple_nulls(self) -> None:
        m = ActionModel()
        m.record("ACTION1", "NULL")
        m.record("ACTION1", "NULL")
        assert m.is_confirmed_noop("ACTION1")

    def test_is_confirmed_noop_false_when_mixed(self) -> None:
        m = ActionModel()
        m.record("ACTION1", "NULL")
        m.record("ACTION1", "CHANGED")
        assert not m.is_confirmed_noop("ACTION1")

    def test_has_goal_signal_false_initially(self) -> None:
        m = ActionModel()
        assert not m.has_goal_signal("ACTION1")

    def test_has_goal_signal_true_after_level_up(self) -> None:
        m = ActionModel()
        m.record("ACTION2", "LEVEL_UP")
        assert m.has_goal_signal("ACTION2")

    def test_has_goal_signal_true_after_win(self) -> None:
        m = ActionModel()
        m.record("ACTION3", "WIN")
        assert m.has_goal_signal("ACTION3")

    def test_productive_actions_filters_nulls(self) -> None:
        m = ActionModel()
        m.record("ACTION1", "NULL")
        m.record("ACTION1", "NULL")
        m.record("ACTION2", "CHANGED")
        result = m.productive_actions(("ACTION1", "ACTION2"))
        assert "ACTION1" not in result
        assert "ACTION2" in result

    def test_total_observations_counts_correctly(self) -> None:
        m = ActionModel()
        m.record("ACTION4", "NULL")
        m.record("ACTION4", "CHANGED")
        m.record("ACTION4", "NULL")
        assert m.total_observations("ACTION4") == 3

    def test_all_recorded_returns_seen_actions(self) -> None:
        m = ActionModel()
        m.record("ACTION1", "NULL")
        m.record("ACTION5", "CHANGED")
        assert m.all_recorded() == {"ACTION1", "ACTION5"}
