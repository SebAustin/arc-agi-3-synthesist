#!/usr/bin/env python
"""Smoke test for the end-to-end transformers-backed advisor pipeline.

Loads Qwen/Qwen2.5-0.5B-Instruct (~1 GB, CPU-safe) via the
``synthesist[advisor]`` optional dependencies, runs ``ModelAdvisor.propose()``
on two synthetic observations, and prints:

  1. The rendered prompt (first 500 chars for brevity)
  2. The raw model output
  3. The parsed Action (or None)

This script is the ONLY place that actually imports torch/transformers.  The
core gate (ruff + mypy + pytest + offline_runner) NEVER imports them.

Usage
-----
  cd arc-agi-3-agent
  source .venv/bin/activate
  pip install -e ".[advisor]"    # installs transformers + torch + accelerate
  python scripts/advisor_smoke.py

Offline / Kaggle
-----------------
Set HF_HOME to your vendored weights directory before running, then pass
``local_files_only=True`` to ``make_transformers_generator``.

Exit codes
----------
  0  — at least one observation produced a non-None Action
  1  — all observations produced None (model output could not be parsed)
  2  — ImportError (torch/transformers not installed)
"""

from __future__ import annotations

import logging
import sys
from typing import Any

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("advisor_smoke")

# Model to use for the CPU smoke test (~1 GB download, no GPU required)
SMOKE_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

# Generous settings for slow CPU inference
MAX_NEW_TOKENS = 128
TIMEOUT_S = 300.0  # 5 minutes per call on CPU


def _make_synthetic_obs(label: str) -> Any:
    """Build a small synthetic observation for the smoke test."""
    from synthesist.observation import Observation

    if label == "simple":
        grid = np.array(
            [
                [0, 0, 0, 1, 0],
                [0, 2, 2, 2, 0],
                [0, 0, 0, 0, 0],
                [0, 3, 0, 3, 0],
                [0, 0, 0, 0, 0],
            ],
            dtype=np.int32,
        )
        return Observation(
            grid=grid,
            state="NOT_FINISHED",
            levels_completed=0,
            available=("ACTION1", "ACTION2", "ACTION3", "ACTION7"),
        )
    else:  # "coord"
        grid = np.zeros((8, 8), dtype=np.int32)
        grid[2:4, 3:5] = 5
        grid[6, 6] = 9
        return Observation(
            grid=grid,
            state="NOT_FINISHED",
            levels_completed=1,
            available=("ACTION1", "ACTION6", "RESET"),
        )


def main() -> int:
    try:
        from synthesist.advisor.model_advisor import ModelAdvisor, make_transformers_generator
        from synthesist.config import Config
    except ImportError as exc:
        print(f"[ERROR] Import failed: {exc}", file=sys.stderr)
        print(
            "[ERROR] Install with: pip install -e '.[advisor]'",
            file=sys.stderr,
        )
        return 2

    print(f"[INFO] Loading model {SMOKE_MODEL_ID!r} …")
    print("[INFO] This may download ~1 GB on first run and take several minutes on CPU.")
    print()

    try:
        generate = make_transformers_generator(
            SMOKE_MODEL_ID,
            max_new_tokens=MAX_NEW_TOKENS,
        )
    except ImportError as exc:
        print(f"[ERROR] torch/transformers not installed: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"[ERROR] Failed to load model: {exc}", file=sys.stderr)
        return 2

    cfg = Config(
        advisor_enabled=True,
        advisor_model_id=SMOKE_MODEL_ID,
        advisor_max_new_tokens=MAX_NEW_TOKENS,
        advisor_timeout_s=TIMEOUT_S,
    )
    advisor = ModelAdvisor(generate, cfg)

    observations = [
        ("simple (no coords)", _make_synthetic_obs("simple")),
        ("coord (ACTION6 available)", _make_synthetic_obs("coord")),
    ]

    any_action = False

    for label, obs in observations:
        print("=" * 70)
        print(f"Observation: {label}")
        print(f"  grid shape : {obs.grid.shape}")
        print(f"  available  : {obs.available}")

        from synthesist.advisor.encoding import build_prompt

        prompt = build_prompt(obs)
        print(f"\n--- Prompt (first 500 chars) ---\n{prompt[:500]}")
        if len(prompt) > 500:
            print(f"  ... [{len(prompt) - 500} more chars]")

        print("\n--- Calling advisor.propose() ---")
        action = advisor.propose(obs)

        # Also show raw model output by calling generate directly for transparency
        print("[INFO] Re-running generate() to capture raw output …")
        try:
            raw = generate(prompt)
            print(f"--- Raw model output ---\n{raw!r}")
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] generate() raised: {exc}")
            raw = ""

        print(f"\n--- Parsed Action ---\n{action!r}")
        if action is not None:
            any_action = True
        print()

    print("=" * 70)
    if any_action:
        print("[PASS] At least one observation yielded a parsed Action.")
        return 0
    else:
        print("[WARN] No observation yielded a parsed Action — model output could not be parsed.")
        print("[INFO] This may be expected for very small models (0.5B) on complex prompts.")
        print("[INFO] Production quality requires the 7B or 32B model on the RTX 6000.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
