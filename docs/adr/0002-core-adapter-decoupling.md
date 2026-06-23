# ADR-0002 — Core/Adapter Decoupling

**Status:** Accepted  
**Date:** 2026-06-23

---

## Context

The ARC-AGI-3 competition framework (`arcengine`, `arc_agi`, `agents`) ships
as Kaggle wheels and is not available in all development environments. The
framework introduces:

- `FrameData` — the environment observation type.
- `GameAction` — an enum of available actions (with mutable `set_data` for
  ACTION6 coordinates, a shared-state pattern the framework itself uses).
- `GameState` — enum for game lifecycle states.
- `Agent` ABC — the base class `Synthesist` must subclass.
- `Swarm` — thread-based multi-game runner.

Several framework modules (`agents/templates/`, `agents/tracing.py`) pull in
`langchain`, `openai`, `agentops`, and `langsmith` — all network-capable and
unavailable at Kaggle evaluation time (SECURITY.md M-3).

If the core decision logic imported `arcengine` types directly:
- Every unit test would require the full competition package installed.
- CI pipelines not targeting Kaggle would need framework wheels.
- Swapping or mocking the framework for offline testing would require patching
  deeply nested imports.
- The security surface would be harder to audit (any framework module touching
  `arcengine` could transitively pull in network clients).

---

## Decision

The agent is split into two strictly separated layers:

**Core** (`synthesist/` minus `agent.py`):
- Operates exclusively on `Observation` (plain dataclass) and `Action` (frozen
  dataclass), both defined in `synthesist/observation.py` and
  `synthesist/actions.py`.
- Imports only Python stdlib and NumPy. Zero `arcengine` / `arc_agi` / `agents`
  imports anywhere in the core.
- Fully unit-testable by constructing `Observation` and `Action` objects
  directly in tests without installing competition packages.

**Adapter** (`synthesist/agent.py`):
- The **only** module that imports `arcengine` (`FrameData`, `GameAction`,
  `GameState`) and the `agents.agent.Agent` ABC.
- Contains three translation functions:
  - `_get_agent_base()` — lazy import of the Agent ABC with a minimal shim
    fallback when the framework is absent (enabling offline CI).
  - `_build_observation(frame: FrameData) -> Observation` — converts the
    framework type to the core type, including input validation via
    `make_observation` (grid sanitization happens here).
  - `_translate(internal_action, frame) -> GameAction` — maps `Action` back
    to `GameAction`, performs availability check, attaches ACTION6 coordinates.
- Wraps `choose_action` in a fail-soft `try/except` so any
  malformed frame or internal error falls back to `GameAction.RESET` rather
  than crashing the Swarm thread (SECURITY.md H-1).

The `Synthesist` class is built dynamically via `_make_synthesist_class()` so
the ABC resolution (real framework or shim) happens at module import time and
the resulting class has a stable `__name__` for framework introspection.

---

## Consequences

**Positive:**
- 228 of 229 tests run without `arcengine` installed (the one exception
  is `test_integration.py` which exercises the full adapter path).
- The security audit (`SECURITY.md`) can confirm "zero network-capable imports
  in the core" by grepping a small, well-scoped set of files.
- The Phase-3 advisor stub (`advisor/local_vlm.py`) also operates on core
  types only — it can be developed and tested independently.
- The offline harness (`harness/offline_runner.py`) exercises the full adapter
  path against real `FrameData` objects (produced by `MockEnvironment`) while
  keeping the brain testable in isolation.

**Negative / trade-offs:**
- Two representations of the same concept (`Action` vs `GameAction`) must be
  kept in sync if the framework's action schema changes.
- The `_ID_TO_NAME` mapping in `observation.py` (int action ID → name string)
  is hardcoded from the spec rather than derived from `GameAction`. If the
  framework adds a new action ID this map must be updated manually.
- The `_make_synthesist_class` dynamic construction pattern makes static type
  checkers issue `type: ignore` suppressions at the class definition site;
  these are isolated to `agent.py` and do not affect the core.
