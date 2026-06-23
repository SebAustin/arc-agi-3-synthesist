# Architecture — Synthesist ARC-AGI-3 Agent

## Overview

Synthesist has two distinct layers:

- **Core** (`synthesist/` minus `agent.py`): pure Python + NumPy, zero
  framework dependencies, fully unit-testable offline.
- **Adapter** (`synthesist/agent.py`): the single module that imports
  `arcengine` and `arc_agi` types, bridges the framework contract, and
  delegates all logic to the core.

This separation is a deliberate design decision — see
[docs/adr/0002-core-adapter-decoupling.md](docs/adr/0002-core-adapter-decoupling.md).

---

## Component diagram

```
┌──────────────────────────────────────────────────────────────────────┐
│  ARC-AGI-3 Framework (vendored third_party/ARC-AGI-3-Agents/)        │
│                                                                       │
│  Swarm ──── creates one ────► Synthesist(Agent)                      │
│                                  synthesist/agent.py                 │
│  FrameData ─────────────────────────────────────────────────────►    │
└──────────────────────────────────────────────────────────────────────┘
                                       │
                          _build_observation()
                                       │
                               ┌───────▼──────────┐
                               │  Observation      │
                               │  (numpy grid,     │
                               │   state str,      │
                               │   levels_int,     │
                               │   available tuple)│
                               └───────┬───────────┘
                                       │
                             SynthesistBrain.decide()
                               synthesist/brain.py
                                       │
          ┌──────────────────┬─────────┼──────────────────┬──────────────┐
          │                  │         │                  │              │
   ┌──────▼──────┐  ┌────────▼───┐  ┌─▼────────────┐  ┌─▼────────┐  ┌─▼──────────┐
   │ Perception  │  │ Explore    │  │ World Model  │  │ Plan     │  │ Solutions  │
   │             │  │            │  │              │  │          │  │            │
   │ diff.py     │  │simple_probe│  │ graph.py     │  │search.py │  │ cache.py   │
   │ segment.py  │  │coord_probe │  │ (TransitionG)│  │(BFS)     │  │(SolutionC) │
   │ track.py    │  │curiosity   │  │ hypotheses.py│  │budget.py │  │            │
   └─────────────┘  └────────────┘  │ (ActionModel)│  └──────────┘  └────────────┘
                                     │ state_hash   │
                                     └──────────────┘
                                       │
                               ┌───────▼───────┐
                               │ Action        │
                               │ (frozen dc)   │
                               └───────┬───────┘
                                       │ _translate()
                               ┌───────▼───────┐
                               │ GameAction    │ ──► returned to framework
                               │ (arcengine)   │
                               └───────────────┘
                                       │
                    ┌──────────────────▼──────────────────────────┐
                    │  Advisor (stub, never called unless enabled) │
                    │  synthesist/advisor/local_vlm.py            │
                    │  LocalAdvisor.propose() → always None       │
                    └─────────────────────────────────────────────┘
```

---

## The 8-step decision state machine (`synthesist/brain.py`)

`SynthesistBrain.decide(obs: Observation) -> Action` runs on every
`choose_action` call. Steps execute in order; the first step that yields an
action returns immediately.

| Step | Condition | Action |
|------|-----------|--------|
| 1 | `obs.state` is `NOT_PLAYED` or `GAME_OVER` | `RESET`; increment `_failed_attempts` on `GAME_OVER` |
| 2 | Always | Update world model: `grid_diff` → `connected_components` → `classify_effect` → `ActionModel.record` + `TransitionGraph.add` |
| 8a | `Budget.near_deadline()` or `Budget.level_exhausted()` | `RESET`; increment `_failed_attempts` on exhaustion |
| 3 | `SolutionCache.is_replaying(level)` | Next action from cached winning sequence |
| 4 | Untried simple action exists in current state-context | Probe next untried ACTION1–5/7 |
| 5 | `ACTION6` available, untried salient coord exists | Probe next salient (x, y) coord |
| 6 | BFS finds path to LEVEL_UP/WIN frontier | First action on shortest path |
| 7 | Always | Curiosity fallback: top of `rank_actions()` result |

Step 8 (budget guard) is checked early (after step 2) to avoid burning actions
unnecessarily. Steps 3–7 fire in order only after the guard passes.

**Give-up policy:** `SynthesistBrain.should_give_up()` returns `True` when
`Budget.near_deadline()` is True, or when `_failed_attempts >=
Config.max_failed_attempts` (default 4). `_failed_attempts` resets to 0 on
every LEVEL_UP or WIN. The adapter's `is_done()` checks this in addition to
checking `GameState.WIN`.

---

## Data flow: FrameData to GameAction

```
arcengine.FrameData
 ├── .frame: list[list[list[int]]]   # history of 2-D grids; last is current
 ├── .state: GameState               # enum: NOT_PLAYED | NOT_FINISHED | WIN | GAME_OVER
 ├── .levels_completed: int          # monotonically non-decreasing
 └── .available_actions: list[int]  # integer IDs of legal actions

        │  agent._build_observation()
        │  observation.make_observation()
        │    • grid_from_raw() — rectangularise ragged input
        │    • sanitize_grid() — crop to 64×64, clamp cells to [0,15]
        │    • map int IDs to name strings via hardcoded _ID_TO_NAME
        ▼

synthesist.observation.Observation
 ├── .grid: np.ndarray (int32, shape H×W)
 ├── .state: str  ("NOT_PLAYED" | "NOT_FINISHED" | "WIN" | "GAME_OVER")
 ├── .levels_completed: int
 └── .available: tuple[str, ...]  ("ACTION1", "ACTION6", …)

        │  SynthesistBrain.decide(obs)
        ▼

synthesist.actions.Action   (frozen dataclass)
 ├── .name: str   ("RESET" | "ACTION1"–"ACTION7")
 ├── .x: int | None   (ACTION6 only, column index [0,63])
 └── .y: int | None   (ACTION6 only, row index [0,63])

        │  agent._translate(internal_action, frame)
        │    • GameAction[name] lookup
        │    • availability check → fallback to first available
        │    • ACTION6: GameAction.set_data({"x": …, "y": …})
        ▼

arcengine.GameAction   (enum)   →   returned to Swarm
```

---

## Perception subsystem

### Grid diff (`synthesist/perception/diff.py`)

`grid_diff(prev, cur) -> ChangedCells` compares two grids cell-by-cell over
their overlapping region and returns `ChangedCells` (frozenset of changed
`(row, col)` pairs + before/after value dicts).

`classify_effect(prev_grid, cur_grid, prev_levels, cur_levels, cur_state) -> str`
classifies the last action's observable effect in priority order:
`WIN > GAME_OVER > LEVEL_UP > CHANGED > NULL`.

### Segmentation (`synthesist/perception/segment.py`)

`estimate_background(grid)` returns the most-common cell value (modal).
`connected_components(grid, background)` runs a 4-connected BFS flood-fill to
extract `Object` instances (color, cells frozenset, centroid, bbox, size).

### State hashing (`synthesist/model/state_hash.py`)

`canonical_hash(grid)` computes a SHA-256 hex digest over the shape prefix +
little-endian int32 bytes, producing a stable 64-character node identity for
the transition graph. A `coarse_hash` (block max-pooling) is also available
for near-duplicate merging.

---

## World model

### TransitionGraph (`synthesist/model/graph.py`)

Directed graph where nodes are state hashes and edges are
`(from_hash, action_key) -> Edge(to_hash, effect, count)`.

Key methods:
- `add(from_hash, action_key, to_hash, effect)` — record one transition
- `frontier(from_hash, available)` — untried action names from this state
- `bfs(from_hash, goal_predicate)` — BFS path to goal; used by `plan/search.py`
- `known_effects()` — aggregate effect distribution across all states

### ActionModel (`synthesist/model/hypotheses.py`)

Per-action `Counter` of observed effects. Tracks `_goal_signals` (actions that
ever produced LEVEL_UP or WIN). Used by `explore/curiosity.py` to score and
rank actions.

Key methods:
- `is_confirmed_noop(action_key)` — True if all 2+ observations were NULL
- `has_goal_signal(action_key)` — True if ever produced LEVEL_UP/WIN
- `productive_actions(available)` — filter to actions with any non-null effect

### SolutionCache (`synthesist/solutions/cache.py`)

In-RAM, per-game cache of winning action sequences keyed by level index.

Key methods:
- `record_action(action)` — append to current attempt buffer
- `commit_level(level_index)` — store if shorter than existing (on LEVEL_UP/WIN)
- `best_known_sequence(level_index) -> list[Action] | None` — FR-14 interface
- `start_replay(level_index)` / `next_replay_action(level_index)` — replay

---

## ACTION6 saliency approach (`synthesist/explore/coord_probe.py`)

Instead of brute-forcing all 4 096 grid cells, `salient_coordinates()` returns
up to `k` (default 32) `(x, y)` candidate pairs in priority order:

1. Object centroids from connected-component segmentation
2. Corners and centre of the change bounding box
3. Bounding-box corners of each object
4. Coarse zone-centre grid (every 16 cells) for global coverage

All coordinates are clipped to [0, 63] and deduplicated. The function is pure
(no side effects) and directly testable.

---

## Planning (`synthesist/plan/search.py`)

`plan_next(graph, current_hash, available)` runs BFS over the known
`TransitionGraph` from `current_hash`. The goal predicate checks whether any
edge leading to a node has effect `LEVEL_UP` or `WIN`. Returns the first action
on the shortest such path, or `None` if none found.

ACTION6 is never returned by `plan_next` (coordinates are not encoded in graph
edges); the caller falls back to coord probing in that case.

---

## Budget and deadline (`synthesist/plan/budget.py`)

`Budget` maintains:
- `_level_actions`: counter reset on `note_level_up()` / `reset_level()`
- `_start_time`: monotonic clock captured at construction

`level_exhausted()` → True when `_level_actions >= max_actions_per_level` (default 120).
`near_deadline()` → True when `remaining() <= safety_margin_seconds` (default 300 s).

Config defaults: `deadline_seconds=32_400` (9 h), `safety_margin_seconds=300`.

---

## Phase-3 advisor extension point

`synthesist/advisor/local_vlm.py` defines `LocalAdvisor` with a single method:

```python
def propose(self, observation: Observation) -> Action | None:
    return None  # always defers in this build
```

To activate in a future phase: set `Config.advisor_enabled = True`, subclass
`LocalAdvisor`, override `propose` with a real local-model call, and wire it
into `SynthesistBrain.decide()` between Step 5 (Phase B) and Step 6 (BFS
planning), guarded by `self._cfg.advisor_enabled`.

---

## Harness

```
harness/
├── offline_runner.py   # python -m harness.offline_runner
│                         Network kill-switch (socket.socket → raises OSError)
│                         Runs Synthesist + RandomBaseline on 3 mock games
│                         Asserts: Synthesist levels >= Random + 1
│                                  Synthesist mean actions to WIN <= Random
├── random_baseline.py  # Uniform-random agent for comparison
└── sim/mock_env.py     # MockEnvironment (scriptable via Transition DSL)
                        # ComboEnvironment (state-machine game)
                        # Built-in games: toggle, pinpoint, combo
```

**MockEnvironment** produces real `arcengine.FrameData` objects from a
`dict[level_index -> list[Transition]]` script. `Transition` fields include
`action_id`, `next_state`, `grid`, `levels_delta`, `target_x`/`target_y`
(for ACTION6 coordinate matching), and `trigger_any` (wildcard).

**ComboEnvironment** is a custom state-machine for the "combo" game (ACTION3
then ACTION1 in sequence) that cannot be expressed by the linear script DSL.

---

## Kaggle notebook

`notebook/submission.ipynb` (source: `notebook/submission.py` in Jupytext
percent format) has five cells:

| Cell | Purpose |
|------|---------|
| 0 | `DRY_RUN` flag (True = offline mock, False = real Swarm) |
| 1 | Offline wheel install via `pip install --no-index --find-links` (Kaggle path only) |
| 2 | `sys.path` setup for vendored framework + Synthesist code |
| 3 | Disable tracing / AgentOps (set env vars so framework makes no outbound calls) |
| 4 | DRY-RUN: run Synthesist on MockEnvironment with network blocked |
| 5 | Kaggle: import Synthesist, build Swarm, call `swarm.main()` |
