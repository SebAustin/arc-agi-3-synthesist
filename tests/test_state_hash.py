"""Tests for model.state_hash — canonical and coarse grid hashing."""

from __future__ import annotations

import numpy as np

from synthesist.model.state_hash import canonical_hash, coarse_hash


class TestCanonicalHash:
    def test_deterministic(self) -> None:
        g = np.array([[1, 2], [3, 4]], dtype=np.int32)
        assert canonical_hash(g) == canonical_hash(g)

    def test_different_values_different_hash(self) -> None:
        g1 = np.zeros((3, 3), dtype=np.int32)
        g2 = np.ones((3, 3), dtype=np.int32)
        assert canonical_hash(g1) != canonical_hash(g2)

    def test_different_shape_different_hash(self) -> None:
        g1 = np.array([[1, 2, 3]], dtype=np.int32)
        g2 = np.array([[1, 2], [3, 0]], dtype=np.int32)
        assert canonical_hash(g1) != canonical_hash(g2)

    def test_empty_grid_returns_fixed_string(self) -> None:
        g = np.empty((0, 0), dtype=np.int32)
        h = canonical_hash(g)
        assert isinstance(h, str)
        assert len(h) == 64  # SHA-256 hex

    def test_returns_hex_string(self) -> None:
        g = np.array([[5]], dtype=np.int32)
        h = canonical_hash(g)
        assert len(h) == 64
        int(h, 16)  # Should not raise

    def test_row_col_transposition_different(self) -> None:
        g1 = np.array([[0, 1], [0, 0]], dtype=np.int32)
        g2 = np.array([[0, 0], [1, 0]], dtype=np.int32)
        assert canonical_hash(g1) != canonical_hash(g2)


class TestCoarseHash:
    def test_deterministic(self) -> None:
        g = np.eye(8, dtype=np.int32)
        assert coarse_hash(g) == coarse_hash(g)

    def test_different_from_canonical(self) -> None:
        g = np.ones((4, 4), dtype=np.int32)
        assert coarse_hash(g) != canonical_hash(g)

    def test_empty_grid(self) -> None:
        g = np.empty((0, 0), dtype=np.int32)
        h = coarse_hash(g)
        assert isinstance(h, str)
        assert len(h) == 64

    def test_similar_grids_may_collide(self) -> None:
        # Grids that differ only in one cell within a zone may hash the same
        g1 = np.zeros((8, 8), dtype=np.int32)
        g2 = np.zeros((8, 8), dtype=np.int32)
        g2[0, 0] = 1  # minority in its zone; may be same coarse hash
        # We can't assert equality — just check it doesn't crash
        coarse_hash(g1)
        coarse_hash(g2)
