"""Tests for the offline guarantee: the socket kill-switch blocks real sockets,
and Synthesist completes a run end-to-end without opening any network connections.
"""

from __future__ import annotations

import socket
from typing import Any
from unittest.mock import patch

import pytest
from arcengine import FrameData, GameState

from harness.sim.mock_env import make_toggle_env
from synthesist.agent import Synthesist
from synthesist.config import Config

# ---------------------------------------------------------------------------
# 1. Sanity check: monkeypatching socket.socket raises on instantiation
# ---------------------------------------------------------------------------


def test_network_kill_switch_blocks_connect() -> None:
    """Verify that monkeypatching socket.socket raises on any instantiation."""
    real_socket = socket.socket

    class _Blocked:
        def __init__(self, *args: object, **kwargs: object) -> None:
            raise OSError("Network blocked")

    socket.socket = _Blocked  # type: ignore[misc,assignment]

    try:
        with pytest.raises(OSError, match="Network blocked"):
            socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    finally:
        socket.socket = real_socket  # type: ignore[misc,assignment]


def test_normal_socket_works_after_restore() -> None:
    """Verify the real socket is restored properly after patching."""
    real_socket = socket.socket

    class _Blocked:
        def __init__(self, *args: object, **kwargs: object) -> None:
            raise OSError("Network blocked")

    socket.socket = _Blocked  # type: ignore[misc,assignment]
    socket.socket = real_socket  # type: ignore[misc,assignment]

    # Should not raise — we restored the real class
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.close()


# ---------------------------------------------------------------------------
# 2. Substantive test: Synthesist runs end-to-end with kill-switch active
#    and zero real sockets are created.
# ---------------------------------------------------------------------------


class _BlockedSocket:
    """socket.socket replacement that raises immediately.

    Instantiation is counted so the test can assert no socket was created.
    """

    creation_count: int = 0

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        _BlockedSocket.creation_count += 1
        raise OSError("Network is disabled in test (kill-switch active)")


def test_synthesist_runs_without_network() -> None:
    """Synthesist completes a full run against a mock game with sockets blocked.

    Assertions:
    - The run completes (agent takes at least one action) — no exception escapes.
    - Zero real sockets were created during the run.
    - The final frame is either WIN or a valid non-error state.
    """
    _BlockedSocket.creation_count = 0

    env = make_toggle_env()
    cfg = Config(seed=42, max_actions_per_level=60)

    with patch.object(socket, "socket", _BlockedSocket):
        agent = Synthesist(
            card_id="test-kill",
            game_id="toggle",
            agent_name="synthesist-test",
            ROOT_URL="http://localhost",
            record=False,
            arc_env=None,
            config=cfg,
        )

        frame = env.reset()
        total_actions = 0
        max_actions = 100

        for _ in range(max_actions):
            frames: list[FrameData] = [frame]
            if agent.is_done(frames, frame):
                break
            game_action = agent.choose_action(frames, frame)
            frame = env.step(game_action)
            total_actions += 1
            if frame.state is GameState.WIN:
                break

    # The agent must have acted (not instantly aborted)
    assert total_actions > 0, "Synthesist took no actions — agent did not run"

    # No real sockets were created
    assert _BlockedSocket.creation_count == 0, (
        f"Synthesist created {_BlockedSocket.creation_count} real socket(s) "
        "while the kill-switch was active — offline guarantee violated"
    )

    # The run reached a terminal or ongoing valid state (not a crash default)
    assert frame.state in (
        GameState.WIN,
        GameState.NOT_FINISHED,
        GameState.NOT_PLAYED,
        GameState.GAME_OVER,
    ), f"Unexpected final state: {frame.state}"


def test_synthesist_wins_toggle_under_kill_switch() -> None:
    """Synthesist wins the toggle game while sockets are blocked.

    Validates that the agent's probe-and-learn strategy works correctly
    without any network access.
    """
    _BlockedSocket.creation_count = 0
    env = make_toggle_env()
    cfg = Config(seed=42, max_actions_per_level=60)

    final_frame: FrameData | None = None

    with patch.object(socket, "socket", _BlockedSocket):
        agent = Synthesist(
            card_id="test-kill-win",
            game_id="toggle",
            agent_name="synthesist-test",
            ROOT_URL="http://localhost",
            record=False,
            arc_env=None,
            config=cfg,
        )

        frame = env.reset()

        for _ in range(200):
            frames: list[FrameData] = [frame]
            if agent.is_done(frames, frame):
                break
            game_action = agent.choose_action(frames, frame)
            frame = env.step(game_action)
            if frame.state is GameState.WIN:
                final_frame = frame
                break

    assert final_frame is not None, "Synthesist did not WIN the toggle game"
    assert final_frame.state is GameState.WIN
    # Confirm no sockets were opened
    assert _BlockedSocket.creation_count == 0, (
        f"Socket created during run: count={_BlockedSocket.creation_count}"
    )
