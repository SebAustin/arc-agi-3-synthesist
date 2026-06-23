"""Grid encoding and action parsing for the local-model advisor.

This module is PURE — no torch, no transformers, no model loading.
It is safe to import anywhere in the pipeline without side effects.

Grid encoding strategy
----------------------
ARC-AGI-3 grids are up to 64x64 cells with integer values in [0, 15].
A raw dump would be up to 4096 tokens — far too large.  We instead encode
a compact summary:

  1. Shape line: ``GRID HxW`` (e.g. ``GRID 10x12``).
  2. Color histogram: up to 16 color counts, skipping zero-count colors,
     formatted as ``COLORS {0:12, 3:5, 7:1, ...}``.
  3. Object catalogue: the top-N (by area) connected-component bounding boxes
     and their dominant color — ``OBJ color=C area=A bbox=(r0,c0,r1,c1)``.
     Objects are found via a fast flood-fill; at most MAX_OBJECTS are listed.
  4. Run-length encoding of each row, only for small grids (<=16x16); omitted
     for larger grids to keep the prompt short.

The total prompt is kept to roughly 200–400 tokens regardless of grid size.

Action vocabulary (see synthesist.actions)
-------------------------------------------
  RESET       — abandon current level attempt and restart
  ACTION1–5   — simple context-free actions (no coordinates)
  ACTION7     — simple context-free action (no coordinates)
  ACTION6 x y — coordinate action; x = column, y = row, both in [0, 63]

Model instruction
-----------------
The model must reply with ONLY a JSON object — no prose, no markdown:
  {"action": "ACTIONk"}
  {"action": "ACTION6", "x": <col>, "y": <row>}
  {"action": "RESET"}
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

import numpy as np

from synthesist.actions import Action, complex_action, reset, simple

# ─── Encoding constants ───────────────────────────────────────────────────────

MAX_OBJECTS = 8  # Object catalogue limit
SMALL_GRID_THRESHOLD = 16  # Use per-row RLE only for grids ≤ this in both dims

# ─── build_prompt ─────────────────────────────────────────────────────────────


def build_prompt(
    obs: Any,
    recent_effect_summary: str | None = None,
) -> str:
    """Render a token-bounded prompt describing the current grid and available actions.

    The prompt is structured so that a language model can produce a valid
    action without seeing raw grid contents.  It is intentionally compact:
    grid dimensions + histogram + top-N object bounding boxes + optional row
    RLE for small grids.  A raw 64x64 dump is never emitted.

    Args:
        obs: ``Observation`` instance (duck-typed to avoid a circular import;
             requires ``.grid``, ``.available``, ``.state``, and
             ``.levels_completed`` attributes).
        recent_effect_summary: Optional short string describing the effect of
            the most recent action (e.g. "LEVEL_UP", "NO_CHANGE"), appended as
            context.  May be None.

    Returns:
        Prompt string ready to send to the language model.
    """
    grid: np.ndarray = obs.grid
    available: tuple[str, ...] = obs.available
    state: str = obs.state
    levels_completed: int = obs.levels_completed

    lines: list[str] = []

    # ── Header ────────────────────────────────────────────────────────────────
    lines.append("You are an ARC-AGI-3 puzzle agent.")
    lines.append(f"State: {state}  Levels completed: {levels_completed}")

    if recent_effect_summary:
        lines.append(f"Last effect: {recent_effect_summary}")

    lines.append("")

    # ── Grid summary ──────────────────────────────────────────────────────────
    if grid.size == 0:
        lines.append("GRID: empty")
    else:
        h, w = int(grid.shape[0]), int(grid.shape[1])
        lines.append(f"GRID {h}x{w}")

        # Color histogram
        hist = Counter(int(v) for v in grid.flat)
        hist_str = ", ".join(f"{c}:{n}" for c, n in sorted(hist.items()))
        lines.append(f"COLORS {{{hist_str}}}")

        # Object catalogue (bounding boxes of connected components)
        objects = _find_objects(grid)
        if objects:
            lines.append(f"TOP OBJECTS (≤{MAX_OBJECTS}):")
            for obj in objects[:MAX_OBJECTS]:
                color, area, r0, c0, r1, c1 = obj
                lines.append(f"  OBJ color={color} area={area} bbox=({r0},{c0},{r1},{c1})")

        # Per-row RLE for small grids only
        if h <= SMALL_GRID_THRESHOLD and w <= SMALL_GRID_THRESHOLD:
            lines.append("ROWS (RLE):")
            for r in range(h):
                lines.append(f"  {r}: {_rle_row(grid[r])}")

    lines.append("")

    # ── Available actions ─────────────────────────────────────────────────────
    lines.append("Available actions:")
    for name in available:
        if name == "ACTION6":
            lines.append("  ACTION6 x y  — interact at grid cell (x=col, y=row), both in [0,63]")
        elif name == "RESET":
            lines.append("  RESET         — abandon attempt and restart level")
        else:
            lines.append(f"  {name}         — simple action (no coordinates)")

    lines.append("")

    # ── Instruction ───────────────────────────────────────────────────────────
    lines.append("Reply with ONLY a JSON object — no markdown, no prose, no explanation:")
    lines.append('  Simple:      {"action": "ACTIONk"}')
    lines.append('  Coordinate:  {"action": "ACTION6", "x": <col_0_to_63>, "y": <row_0_to_63>}')
    lines.append('  Reset:       {"action": "RESET"}')
    lines.append("Your reply must be exactly one JSON object and nothing else.")

    return "\n".join(lines)


# ─── parse_action ─────────────────────────────────────────────────────────────


def parse_action(text: str, available: tuple[str, ...]) -> Action | None:
    """Extract and validate an Action from raw model output.

    Robustly handles:
    - Bare JSON objects
    - JSON wrapped in markdown fences (```json ... ```)
    - JSON embedded in prose
    - Missing or extra fields
    - Out-of-range coordinates
    - Action names not in ``available``
    - Completely unparseable output

    Never raises.  Returns None on any failure.

    Args:
        text:      Raw string produced by the language model.
        available: Tuple of action name strings that are currently valid.

    Returns:
        A validated ``Action`` if parsing and validation succeed, else None.
    """
    try:
        return _extract_action(text, available)
    except Exception:  # noqa: BLE001
        return None


# ─── Internal helpers ─────────────────────────────────────────────────────────


def _extract_action(text: str, available: tuple[str, ...]) -> Action | None:
    """Inner extraction logic; caller wraps in try/except."""
    if not text or not text.strip():
        return None

    data = _find_first_json_object(text)
    if data is None:
        return None

    action_name = data.get("action")
    if not isinstance(action_name, str):
        return None

    action_name = action_name.strip().upper()

    if action_name not in available:
        return None

    if action_name == "ACTION6":
        x = data.get("x")
        y = data.get("y")
        if x is None or y is None:
            return None
        try:
            xi = int(x)
            yi = int(y)
        except (TypeError, ValueError):
            return None
        if not (0 <= xi <= 63 and 0 <= yi <= 63):
            return None
        return complex_action(xi, yi)

    if action_name == "RESET":
        return reset()

    return simple(action_name)


def _find_first_json_object(text: str) -> dict[str, Any] | None:
    """Extract the first JSON object ``{...}`` from arbitrary text.

    Handles markdown fences, prose wrapping, and multiple candidates.

    Args:
        text: Arbitrary model output string.

    Returns:
        Parsed dict, or None if no valid JSON object is found.
    """
    # Strip markdown code fences first
    text = re.sub(r"```(?:json)?\s*", "", text)
    text = re.sub(r"```", "", text)

    # Find all { ... } substrings and try to parse each
    for match in re.finditer(r"\{[^{}]*\}", text):
        candidate = match.group(0)
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    # Fallback: try the whole stripped text as JSON
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    return None


def _rle_row(row: np.ndarray) -> str:
    """Run-length encode a 1-D integer array into a compact string.

    Example: [0,0,0,3,3,1] → "0×3 3×2 1×1"

    Args:
        row: 1-D numpy array of non-negative integers.

    Returns:
        RLE string representation.
    """
    if row.size == 0:
        return ""

    parts: list[str] = []
    current = int(row[0])
    count = 1
    for val in row[1:]:
        v = int(val)
        if v == current:
            count += 1
        else:
            parts.append(f"{current}x{count}")
            current = v
            count = 1
    parts.append(f"{current}x{count}")
    return " ".join(parts)


def _find_objects(grid: np.ndarray) -> list[tuple[int, int, int, int, int, int]]:
    """Find connected-component objects in the grid via flood fill.

    Objects are sorted by area (largest first) and capped at MAX_OBJECTS.
    The background color is the most frequent value; all other connected
    components are returned.

    Args:
        grid: 2-D int32 numpy array.

    Returns:
        List of (color, area, r0, c0, r1, c1) tuples sorted by area desc.
    """
    if grid.size == 0:
        return []

    h, w = grid.shape
    hist = Counter(int(v) for v in grid.flat)
    bg_color = hist.most_common(1)[0][0]

    visited = np.zeros((h, w), dtype=bool)
    objects: list[tuple[int, int, int, int, int, int]] = []

    for start_r in range(h):
        for start_c in range(w):
            color = int(grid[start_r, start_c])
            if color == bg_color or visited[start_r, start_c]:
                continue

            # BFS flood fill
            queue = [(start_r, start_c)]
            visited[start_r, start_c] = True
            cells: list[tuple[int, int]] = []

            while queue:
                r, c = queue.pop()
                cells.append((r, c))
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if (
                        0 <= nr < h
                        and 0 <= nc < w
                        and not visited[nr, nc]
                        and int(grid[nr, nc]) == color
                    ):
                        visited[nr, nc] = True
                        queue.append((nr, nc))

            rows = [r for r, _ in cells]
            cols = [c for _, c in cells]
            area = len(cells)
            r0, c0 = min(rows), min(cols)
            r1, c1 = max(rows), max(cols)
            objects.append((color, area, r0, c0, r1, c1))

    objects.sort(key=lambda o: o[1], reverse=True)
    return objects
