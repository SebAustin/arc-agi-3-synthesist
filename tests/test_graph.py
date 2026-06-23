"""Tests for model.graph — TransitionGraph BFS and bookkeeping."""

from __future__ import annotations

from synthesist.model.graph import TransitionGraph


class TestTransitionGraph:
    def test_add_and_is_known(self) -> None:
        g = TransitionGraph()
        g.add("A", "ACTION1", "B", "CHANGED")
        assert g.is_known("A", "ACTION1")
        assert not g.is_known("A", "ACTION2")

    def test_visit_count_increments(self) -> None:
        g = TransitionGraph()
        g.add("A", "ACTION1", "B", "CHANGED")
        g.add("A", "ACTION1", "C", "CHANGED")
        edge = g.get_edge("A", "ACTION1")
        assert edge is not None
        assert edge.count == 2

    def test_get_edge_returns_none_for_unknown(self) -> None:
        g = TransitionGraph()
        assert g.get_edge("X", "ACTION1") is None

    def test_frontier_returns_untried_actions(self) -> None:
        g = TransitionGraph()
        g.add("A", "ACTION1", "B", "CHANGED")
        frontier = g.frontier("A", ("ACTION1", "ACTION2", "ACTION3"))
        assert "ACTION1" not in frontier
        assert "ACTION2" in frontier
        assert "ACTION3" in frontier

    def test_frontier_excludes_reset(self) -> None:
        g = TransitionGraph()
        frontier = g.frontier("A", ("RESET", "ACTION1"))
        assert "RESET" not in frontier

    def test_bfs_finds_direct_path(self) -> None:
        g = TransitionGraph()
        g.add("A", "ACTION1", "B", "CHANGED")
        path = g.bfs("A", lambda h: h == "B")
        assert path == ["ACTION1"]

    def test_bfs_finds_multi_hop_path(self) -> None:
        g = TransitionGraph()
        g.add("A", "ACTION1", "B", "CHANGED")
        g.add("B", "ACTION2", "C", "LEVEL_UP")
        path = g.bfs("A", lambda h: h == "C")
        assert path == ["ACTION1", "ACTION2"]

    def test_bfs_returns_none_when_no_path(self) -> None:
        g = TransitionGraph()
        g.add("A", "ACTION1", "B", "NULL")
        path = g.bfs("A", lambda h: h == "Z")
        assert path is None

    def test_bfs_returns_empty_when_already_at_goal(self) -> None:
        g = TransitionGraph()
        path = g.bfs("A", lambda h: h == "A")
        assert path == []

    def test_bfs_avoids_cycles(self) -> None:
        g = TransitionGraph()
        g.add("A", "ACTION1", "B", "CHANGED")
        g.add("B", "ACTION1", "A", "CHANGED")
        # No goal reachable — should terminate not loop
        path = g.bfs("A", lambda h: h == "Z")
        assert path is None

    def test_node_count_and_edge_count(self) -> None:
        g = TransitionGraph()
        g.add("A", "ACTION1", "B", "NULL")
        g.add("A", "ACTION2", "C", "CHANGED")
        g.add("B", "ACTION1", "C", "NULL")
        assert g.node_count() == 2
        assert g.edge_count() == 3

    def test_known_effects(self) -> None:
        g = TransitionGraph()
        g.add("A", "ACTION1", "B", "CHANGED")
        g.add("A", "ACTION1", "C", "NULL")  # updates count, but also effect
        effects = g.known_effects()
        # Effect from last add is "NULL"
        assert "ACTION1" in effects
