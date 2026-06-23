"""Configuration dataclass for all Synthesist tunables.

All values can be overridden at construction time; defaults follow the
specification (REQUIREMENTS.md, FR-18, FR-19, FR-25, FR-10).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Config:
    """All tunables for the Synthesist brain and adapter.

    Attributes:
        seed:                  RNG seed for deterministic behaviour (default 42).
        k_coords:              Maximum salient coordinates for ACTION6 (default 32).
        max_actions_per_level: Per-level budget before forcing RESET (default 120).
        max_actions_per_game:  Framework loop ceiling for the whole game across
                               all levels (default 2000). A game has >=6 levels;
                               80 (the framework default) is far too low. The
                               per-level budget and global deadline do the real
                               governing — this is only a hard safety ceiling.
        max_failed_attempts:   Consecutive no-progress attempts (level-budget
                               exhaustions or GAME_OVERs without a level-up)
                               after which the agent abandons the game to free
                               global wall-clock for other games (default 4).
        deadline_seconds:      Global wall-clock budget in seconds (default 32 400 = 9 h).
        safety_margin_seconds: Seconds before deadline to start terminating (default 300).
        advisor_enabled:       Whether the local-model advisor is active (default False).
    """

    seed: int = 42
    k_coords: int = 32
    max_actions_per_level: int = 120
    max_actions_per_game: int = 2000
    max_failed_attempts: int = 4
    deadline_seconds: float = 32_400.0
    safety_margin_seconds: float = 300.0
    advisor_enabled: bool = False
