"""Simple-action probe policy: deterministically iterate untried simple actions.

Pure functions — no side effects, no arcengine imports.
"""

from __future__ import annotations

from synthesist.actions import SIMPLE_ACTIONS


def next_untried_simple(
    available: tuple[str, ...],
    tried_in_context: set[str],
) -> str | None:
    """Return the next untried simple action in canonical order.

    Canonical order is fixed to ``SIMPLE_ACTIONS`` so probing is deterministic
    regardless of how ``available`` is ordered.

    Args:
        available:          Action names currently available in the environment.
        tried_in_context:   Names already tried in the current state-context.

    Returns:
        The next simple action name to try, or None if all have been tried.
    """
    available_set = set(available)
    for name in SIMPLE_ACTIONS:
        if name in available_set and name not in tried_in_context:
            return name
    return None
