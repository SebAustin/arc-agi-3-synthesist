"""Offline harness: run Synthesist and Random baseline over mock games.

Network is hard-disabled (socket.socket is monkeypatched to raise) to prove
no outbound connections occur on the offline path.

Usage:
    python -m harness.offline_runner
"""

from __future__ import annotations

import socket
import sys
import time
from typing import Any

from arcengine import FrameData, GameState

from harness.random_baseline import RandomBaseline
from harness.sim.mock_env import (
    ComboEnvironment,
    DecoySignalEnvironment,
    MockEnvironment,
    MultiRoomEnvironment,
    make_combo_env,
    make_multiroom_env,
    make_pinpoint_env,
    make_toggle_env,
)
from synthesist.agent import Synthesist
from synthesist.config import Config

# ---------------------------------------------------------------------------
# Network kill-switch
# ---------------------------------------------------------------------------


class _BlockedSocket:
    """Replacement for socket.socket that raises on any real network use."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise OSError("Network is disabled in offline harness")


def _install_network_block() -> None:
    """Monkeypatch socket.socket to block all outbound connections."""
    socket.socket = _BlockedSocket  # type: ignore[misc,assignment]


def _remove_network_block() -> None:
    """Restore the real socket.socket after the run."""
    socket.socket = socket._real_socket  # type: ignore[attr-defined]


# Store real socket before patching
socket._real_socket = socket.socket  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Synthesist runner over MockEnvironment / ComboEnvironment
# ---------------------------------------------------------------------------

# Protocol: all environments expose reset()/step()/game_name
_AnyEnv = MockEnvironment | ComboEnvironment | MultiRoomEnvironment | DecoySignalEnvironment


def _run_synthesist(env: _AnyEnv, max_actions: int = 300) -> dict[str, int | float]:
    """Run Synthesist against a mock game environment.

    The agent is instantiated with the offline shim (no real arc_env).

    Args:
        env:         Fresh mock environment instance (MockEnvironment or
                     ComboEnvironment).
        max_actions: Safety cap on total actions.

    Returns:
        Dict: levels_completed, total_actions, actions_to_first_win.
    """
    cfg = Config(seed=42, max_actions_per_level=120)
    agent = Synthesist(
        card_id="offline",
        game_id=env.game_name,
        agent_name="synthesist-offline",
        ROOT_URL="http://localhost",
        record=False,
        arc_env=None,
        config=cfg,
    )

    frame = env.reset()
    total_actions = 0
    actions_to_first_win: int | None = None

    for _ in range(max_actions):
        # Build the frame list expected by choose_action
        frames: list[FrameData] = [frame]

        if agent.is_done(frames, frame):
            break

        game_action = agent.choose_action(frames, frame)
        frame = env.step(game_action)
        total_actions += 1

        if frame.state is GameState.WIN and actions_to_first_win is None:
            actions_to_first_win = total_actions
            break

    return {
        "levels_completed": frame.levels_completed,
        "total_actions": total_actions,
        "actions_to_first_win": (
            actions_to_first_win if actions_to_first_win is not None else max_actions
        ),
    }


# ---------------------------------------------------------------------------
# Game suite
# ---------------------------------------------------------------------------

# Each entry: (display_name, factory_fn).
# All games are included in both Synthesist and Random runs.
_GAME_ENTRIES: list[tuple[str, Any]] = [
    ("toggle", make_toggle_env),
    ("pinpoint", make_pinpoint_env),
    ("combo", make_combo_env),
    ("multiroom", make_multiroom_env),
]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    """Run the offline evaluation harness and print a comparison table."""
    _install_network_block()

    print("\n" + "=" * 70)
    print("Synthesist vs Random — Offline Harness")
    print("=" * 70)
    print(f"{'Game':<12} {'Agent':<12} {'Levels':>6} {'Actions':>8} {'ActsToWin':>10}")
    print("-" * 70)

    synthesist_levels: list[int] = []
    random_levels: list[int] = []
    synthesist_wins: list[int] = []
    random_wins: list[int] = []

    for game_name, factory in _GAME_ENTRIES:
        # --- Synthesist ---
        env_s = factory()
        t0 = time.monotonic()
        s_result = _run_synthesist(env_s)
        s_elapsed = time.monotonic() - t0

        synthesist_levels.append(s_result["levels_completed"])
        synthesist_wins.append(int(s_result["actions_to_first_win"]))

        print(
            f"{game_name:<12} {'Synthesist':<12}"
            f" {s_result['levels_completed']:>6}"
            f" {s_result['total_actions']:>8}"
            f" {s_result['actions_to_first_win']:>10}"
            f"  ({s_elapsed * 1000:.1f} ms)"
        )

        # --- Random ---
        env_r = factory()
        rng_baseline = RandomBaseline(env_r, seed=99)
        t0 = time.monotonic()
        r_result = rng_baseline.run(max_actions=300)
        r_elapsed = time.monotonic() - t0

        random_levels.append(r_result["levels_completed"])
        random_wins.append(int(r_result["actions_to_first_win"]))

        print(
            f"{game_name:<12} {'Random':<12}"
            f" {r_result['levels_completed']:>6}"
            f" {r_result['total_actions']:>8}"
            f" {r_result['actions_to_first_win']:>10}"
            f"  ({r_elapsed * 1000:.1f} ms)"
        )
        print()

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    total_s_levels = sum(synthesist_levels)
    total_r_levels = sum(random_levels)
    mean_s_wins = sum(synthesist_wins) / max(len(synthesist_wins), 1)
    mean_r_wins = sum(random_wins) / max(len(random_wins), 1)

    print("=" * 70)
    print("SUMMARY")
    print(f"  Synthesist total levels : {total_s_levels}")
    print(f"  Random     total levels : {total_r_levels}")
    print(f"  Synthesist mean actions to first WIN : {mean_s_wins:.1f}")
    print(f"  Random     mean actions to first WIN : {mean_r_wins:.1f}")
    print()

    # SC-4 assertion: Synthesist must complete STRICTLY MORE levels than Random
    levels_pass = total_s_levels >= total_r_levels + 1
    # SC-4 assertion: Synthesist uses <= mean actions to first WIN
    wins_pass = mean_s_wins <= mean_r_wins

    if levels_pass:
        print(f"  [PASS] Synthesist ({total_s_levels}) >= Random ({total_r_levels}) + 1 on levels")
    else:
        print(f"  [FAIL] Synthesist ({total_s_levels}) < Random ({total_r_levels}) + 1 on levels")

    if wins_pass:
        print("  [PASS] Synthesist <= Random on mean actions to first WIN")
    else:
        print(
            f"  [FAIL] Synthesist ({mean_s_wins:.1f}) > Random ({mean_r_wins:.1f}) on mean acts to WIN"
        )

    print("=" * 70 + "\n")

    _remove_network_block()

    if not (levels_pass and wins_pass):
        sys.exit(1)


if __name__ == "__main__":
    main()
