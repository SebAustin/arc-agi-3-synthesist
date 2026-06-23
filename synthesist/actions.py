"""Internal action type for the Synthesist brain.

The brain and all core modules work exclusively with this type.  The adapter
layer (``synthesist/agent.py``) is the only place that converts between
``Action`` and ``arcengine.GameAction``.
"""

from __future__ import annotations

from dataclasses import dataclass

# Ordered tuple of simple actions — the brain probes in this fixed order.
SIMPLE_ACTIONS: tuple[str, ...] = (
    "ACTION1",
    "ACTION2",
    "ACTION3",
    "ACTION4",
    "ACTION5",
    "ACTION7",
)

COMPLEX_ACTION: str = "ACTION6"

ALL_ACTION_NAMES: frozenset[str] = frozenset(("RESET",) + SIMPLE_ACTIONS + (COMPLEX_ACTION,))


@dataclass(frozen=True)
class Action:
    """An action the brain can emit.

    Attributes:
        name: One of RESET, ACTION1–ACTION7.
        x:    Column coordinate for ACTION6 (None for all others).
        y:    Row coordinate for ACTION6 (None for all others).

    Coordinate convention (ACTION6 only):
        x = column index (0-based, matches game x-axis).
        y = row    index (0-based, matches game y-axis).
        Frame grid access: ``grid[y][x]``.
    """

    name: str
    x: int | None = None
    y: int | None = None

    def __post_init__(self) -> None:
        if self.name not in ALL_ACTION_NAMES:
            raise ValueError(f"Unknown action name: {self.name!r}")
        if self.name == COMPLEX_ACTION:
            if self.x is None or self.y is None:
                raise ValueError("ACTION6 requires x and y coordinates")
            if not (0 <= self.x <= 63 and 0 <= self.y <= 63):
                raise ValueError(f"ACTION6 coords out of range: x={self.x}, y={self.y}")
        else:
            if self.x is not None or self.y is not None:
                raise ValueError(f"Non-ACTION6 actions must not carry coordinates: {self.name}")


def reset() -> Action:
    """Return the RESET action."""
    return Action(name="RESET")


def simple(name: str) -> Action:
    """Return a simple action by name.

    Args:
        name: One of ACTION1–ACTION5, ACTION7.

    Returns:
        An immutable ``Action`` with no coordinates.
    """
    if name not in SIMPLE_ACTIONS:
        raise ValueError(f"{name!r} is not a recognised simple action")
    return Action(name=name)


def complex_action(x: int, y: int) -> Action:
    """Return an ACTION6 with grid coordinates.

    Args:
        x: Column index in [0, 63].
        y: Row index in [0, 63].

    Returns:
        An immutable ``Action`` carrying (x, y).
    """
    return Action(name=COMPLEX_ACTION, x=x, y=y)
