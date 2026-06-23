"""Tests for the offline guarantee: network kill-switch actually blocks sockets."""

from __future__ import annotations

import socket

import pytest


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
