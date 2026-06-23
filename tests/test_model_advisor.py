"""Tests for synthesist.advisor.model_advisor.ModelAdvisor.

Uses a FakeGenerator (a plain Callable) to avoid any torch/transformers dependency.
The make_transformers_generator factory is NOT tested here — it is covered by the
separate advisor_smoke.py script (real model, GPU/CPU inference path).

Covers:
  - propose() returns a valid Action when the generator emits valid JSON
  - propose() returns None when the generator emits garbage
  - propose() returns None when the generator raises
  - propose() returns None when parsed action is not in obs.available
  - propose() returns None when inference exceeds advisor_timeout_s
  - Determinism: identical inputs → identical outputs with deterministic generator
  - make_transformers_generator raises ImportError without torch (mocked)
"""

from __future__ import annotations

import time
from collections.abc import Callable
from unittest.mock import patch

import numpy as np
import pytest

from synthesist.actions import Action
from synthesist.advisor.model_advisor import ModelAdvisor, make_transformers_generator
from synthesist.config import Config
from synthesist.observation import Observation

# ─── Fixtures ─────────────────────────────────────────────────────────────────

ALL_ACTIONS: tuple[str, ...] = (
    "RESET",
    "ACTION1",
    "ACTION2",
    "ACTION3",
    "ACTION4",
    "ACTION5",
    "ACTION6",
    "ACTION7",
)

SIMPLE_ONLY: tuple[str, ...] = (
    "ACTION1",
    "ACTION2",
    "ACTION3",
    "ACTION4",
    "ACTION5",
    "ACTION7",
)


def _obs(
    available: tuple[str, ...] = ALL_ACTIONS,
    grid_val: int = 0,
) -> Observation:
    return Observation(
        grid=np.full((4, 4), grid_val, dtype=np.int32),
        state="NOT_FINISHED",
        levels_completed=0,
        available=available,
    )


def _cfg(timeout_s: float = 5.0, max_new_tokens: int = 64) -> Config:
    return Config(
        advisor_enabled=True,
        advisor_timeout_s=timeout_s,
        advisor_max_new_tokens=max_new_tokens,
    )


def _advisor(gen: Callable[[str], str], timeout_s: float = 5.0) -> ModelAdvisor:
    return ModelAdvisor(gen, _cfg(timeout_s=timeout_s))


# ─── FakeGenerator helpers ────────────────────────────────────────────────────


def _make_fixed_generator(reply: str) -> Callable[[str], str]:
    """Generator that always returns the same reply string."""
    return lambda _prompt: reply


def _make_raising_generator(exc: Exception) -> Callable[[str], str]:
    """Generator that always raises."""

    def _gen(_prompt: str) -> str:
        raise exc

    return _gen


def _make_slow_generator(delay_s: float, reply: str) -> Callable[[str], str]:
    """Generator that sleeps before returning."""

    def _gen(_prompt: str) -> str:
        time.sleep(delay_s)
        return reply

    return _gen


# ─── Tests ────────────────────────────────────────────────────────────────────


class TestModelAdvisorPropose:
    def test_valid_simple_action(self) -> None:
        gen = _make_fixed_generator('{"action": "ACTION1"}')
        advisor = _advisor(gen)
        result = advisor.propose(_obs(available=("ACTION1", "ACTION2")))
        assert result is not None
        assert result.name == "ACTION1"

    def test_valid_action6(self) -> None:
        gen = _make_fixed_generator('{"action": "ACTION6", "x": 15, "y": 20}')
        advisor = _advisor(gen)
        result = advisor.propose(_obs(available=("ACTION6",)))
        assert result is not None
        assert result.name == "ACTION6"
        assert result.x == 15
        assert result.y == 20

    def test_valid_reset(self) -> None:
        gen = _make_fixed_generator('{"action": "RESET"}')
        advisor = _advisor(gen)
        result = advisor.propose(_obs(available=("RESET",)))
        assert result is not None
        assert result.name == "RESET"

    def test_garbage_output_returns_none(self) -> None:
        gen = _make_fixed_generator("I dunno, maybe ACTION1?")
        advisor = _advisor(gen)
        result = advisor.propose(_obs())
        assert result is None

    def test_empty_output_returns_none(self) -> None:
        gen = _make_fixed_generator("")
        advisor = _advisor(gen)
        result = advisor.propose(_obs())
        assert result is None

    def test_generator_raises_returns_none(self) -> None:
        gen = _make_raising_generator(RuntimeError("model OOM"))
        advisor = _advisor(gen)
        # Must not raise
        result = advisor.propose(_obs())
        assert result is None

    def test_generator_raises_does_not_propagate(self) -> None:
        gen = _make_raising_generator(ValueError("bad token"))
        advisor = _advisor(gen)
        try:
            result = advisor.propose(_obs())
        except Exception as exc:  # noqa: BLE001
            pytest.fail(f"propose() propagated exception: {exc!r}")
        assert result is None

    def test_unavailable_action_returns_none(self) -> None:
        gen = _make_fixed_generator('{"action": "ACTION7"}')
        advisor = _advisor(gen)
        result = advisor.propose(_obs(available=("ACTION1", "ACTION2")))
        assert result is None

    def test_action_not_in_available_returns_none(self) -> None:
        gen = _make_fixed_generator('{"action": "ACTION5"}')
        advisor = _advisor(gen)
        result = advisor.propose(_obs(available=("ACTION1",)))
        assert result is None

    def test_timeout_exceeded_returns_none(self) -> None:
        # Generator takes 0.2s; timeout is 0.05s → should discard result
        gen = _make_slow_generator(0.2, '{"action": "ACTION1"}')
        advisor = _advisor(gen, timeout_s=0.05)
        result = advisor.propose(_obs(available=("ACTION1",)))
        assert result is None

    def test_within_timeout_accepts_result(self) -> None:
        # Generator fast; timeout generous
        gen = _make_fixed_generator('{"action": "ACTION2"}')
        advisor = _advisor(gen, timeout_s=5.0)
        result = advisor.propose(_obs(available=("ACTION2",)))
        assert result is not None
        assert result.name == "ACTION2"

    def test_deterministic_given_deterministic_generator(self) -> None:
        gen = _make_fixed_generator('{"action": "ACTION3"}')
        advisor = _advisor(gen)
        obs = _obs(available=("ACTION3",))
        results = [advisor.propose(obs) for _ in range(5)]
        names = [r.name if r is not None else None for r in results]
        assert all(n == "ACTION3" for n in names)

    def test_markdown_fenced_output_parsed(self) -> None:
        gen = _make_fixed_generator('```json\n{"action": "ACTION4"}\n```')
        advisor = _advisor(gen)
        result = advisor.propose(_obs(available=("ACTION4",)))
        assert result is not None
        assert result.name == "ACTION4"

    def test_prose_wrapped_json_parsed(self) -> None:
        gen = _make_fixed_generator('The best move is {"action": "ACTION5"}.')
        advisor = _advisor(gen)
        result = advisor.propose(_obs(available=("ACTION5",)))
        assert result is not None
        assert result.name == "ACTION5"

    def test_returns_action_instance_or_none(self) -> None:
        gen = _make_fixed_generator('{"action": "ACTION1"}')
        advisor = _advisor(gen)
        result = advisor.propose(_obs(available=("ACTION1",)))
        assert result is None or isinstance(result, Action)

    def test_action6_out_of_range_returns_none(self) -> None:
        gen = _make_fixed_generator('{"action": "ACTION6", "x": 100, "y": 0}')
        advisor = _advisor(gen)
        result = advisor.propose(_obs(available=("ACTION6",)))
        assert result is None

    def test_action6_missing_coords_returns_none(self) -> None:
        gen = _make_fixed_generator('{"action": "ACTION6"}')
        advisor = _advisor(gen)
        result = advisor.propose(_obs(available=("ACTION6",)))
        assert result is None

    def test_never_raises_on_various_outputs(self) -> None:
        """propose must never raise regardless of model output."""
        bad_outputs = [
            "```json\n{broken",
            '{"action": null}',
            '{"action": 42}',
            "{}" * 100,
            "\x00\xff",
            "true",
            "[]",
        ]
        for bad in bad_outputs:
            gen = _make_fixed_generator(bad)
            advisor = _advisor(gen)
            try:
                result = advisor.propose(_obs())
                assert result is None or isinstance(result, Action)
            except Exception as exc:  # noqa: BLE001
                pytest.fail(f"propose() raised {exc!r} on output {bad!r}")


# ─── make_transformers_generator ImportError test ─────────────────────────────


class TestMakeTransformersGeneratorImportError:
    def test_raises_import_error_without_torch(self) -> None:
        """When torch is not installed, make_transformers_generator raises ImportError."""
        with (
            patch.dict("sys.modules", {"torch": None, "transformers": None}),
            pytest.raises(ImportError, match="advisor"),
        ):
            make_transformers_generator("some/model")
