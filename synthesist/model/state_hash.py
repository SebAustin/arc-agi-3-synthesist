"""Stable grid hashing for state identity in the transition graph.

Pure functions — no side effects, no arcengine imports.
"""

from __future__ import annotations

import hashlib

import numpy as np


def canonical_hash(grid: np.ndarray) -> str:
    """Return a stable SHA-256 hex digest of the grid.

    The grid is serialised as a little-endian int32 byte string so the hash
    is deterministic across platforms and Python restarts.

    Args:
        grid: 2-D integer numpy array of any shape.

    Returns:
        64-character lowercase hex string.
    """
    if grid.size == 0:
        return hashlib.sha256(b"empty").hexdigest()
    # Ensure consistent dtype before hashing
    data = grid.astype(np.int32).tobytes()
    # Include shape to distinguish e.g. [[1,2],[3,4]] from [[1,2,3,4]]
    shape_bytes = f"{grid.shape[0]}x{grid.shape[1]}:".encode()
    return hashlib.sha256(shape_bytes + data).hexdigest()


def coarse_hash(grid: np.ndarray, block: int = 4) -> str:
    """Return a coarser hash by max-pooling the grid into ``block``-sized zones.

    Useful for merging near-duplicate states when slight noise exists.

    Args:
        grid:  2-D integer array.
        block: Pool window size in cells (default 4 → 16×16 zones on a 64×64 grid).

    Returns:
        64-character lowercase hex string of the downsampled grid.
    """
    if grid.size == 0:
        return hashlib.sha256(b"empty-coarse").hexdigest()

    h, w = grid.shape
    # Compute zone shape
    zh = (h + block - 1) // block
    zw = (w + block - 1) // block

    zones = np.zeros((zh, zw), dtype=np.int32)
    for zr in range(zh):
        for zc in range(zw):
            patch = grid[zr * block : (zr + 1) * block, zc * block : (zc + 1) * block]
            # Use the most-common value (mode) for a stable coarse representation
            if patch.size > 0:
                vals, counts = np.unique(patch, return_counts=True)
                zones[zr, zc] = int(vals[np.argmax(counts)])

    data = zones.tobytes()
    shape_bytes = f"{zh}x{zw}:".encode()
    return hashlib.sha256(b"coarse:" + shape_bytes + data).hexdigest()
