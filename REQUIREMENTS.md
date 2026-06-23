# Synthesist — Requirements Brief
## ARC Prize 2026 / ARC-AGI-3 (Kaggle)

_Analyst: requirements-analyst agent — 2026-06-23_

---

## 1. Problem Statement and Goal

ARC-AGI-3 presents a Kaggle competition in which an autonomous agent must play a suite
of hidden interactive "games". Each game exposes a sequence of levels of rising difficulty;
the agent receives a visual frame (a JSON grid up to 64×64 with integer cell values 0–15),
available-action metadata, and a game state signal, and it must emit one action per turn
without any prior knowledge of the game's rules or semantics.

**Synthesist** is a model-free, programmatic agent whose job is to discover each game's
mechanics through structured exploration, build a lightweight per-game world model from
observed transitions, plan action sequences toward WIN, and cache winning sequences for
replay — all within the 9-hour Kaggle evaluation budget, with no network access, no cloud
inference, and no per-game hardcoding. The measure of success is completing more levels
in fewer actions than a purely random baseline across the 110 private evaluation games.

---

## 2. Functional Requirements

### 2.1 Agent Contract

| # | Requirement |
|---|-------------|
| FR-01 | Synthesist MUST subclass the `Agent` ABC from `agents.agent` and implement both `is_done(frames, latest_frame) -> bool` and `choose_action(frames, latest_frame) -> GameAction` with signatures exactly matching the ABC. |
| FR-02 | `choose_action` MUST return only actions present in `latest_frame.available_actions`; if the desired action is absent, the agent MUST fall back to the highest-priority available action. |
| FR-03 | When `latest_frame.state` is `NOT_PLAYED` or `GAME_OVER`, `choose_action` MUST return `GameAction.RESET` as the first action (consistent with the framework contract observed in `random_agent.py`). |
| FR-04 | `is_done` MUST return `True` when `latest_frame.state` is `WIN`. The agent MUST NOT terminate on `GAME_OVER` alone; it MUST issue RESET and continue playing toward further levels. |
| FR-05 | The agent MUST detect `levels_completed` increments in successive frames and treat each increment as the start of a new level-exploration phase rather than resetting world-model state accumulated for that game. |

### 2.2 Exploration and Effect Discovery

| # | Requirement |
|---|-------------|
| FR-06 | At the start of each new game or new level, the agent MUST execute a structured exploration policy over the available simple actions (ACTION1–ACTION5, ACTION7) before committing to a plan. |
| FR-07 | The agent MUST record each `(state_before, action, state_after)` triple as a transition and store it in a per-game-per-level transition table for the duration of the run. |
| FR-08 | The agent MUST infer which simple actions cause detectable frame deltas (non-identical grids) and which do not, and MUST prefer delta-producing actions over null-effect actions during planning. |
| FR-09 | The agent MUST classify ACTION7 empirically per game (effect observed or null) rather than assuming any fixed semantics. |

### 2.3 ACTION6 Coordinate Selection

| # | Requirement |
|---|-------------|
| FR-10 | When ACTION6 is in `available_actions`, the agent MUST select `(x, y)` coordinates from a bounded candidate set derived from salient cell targets (e.g., unique values, boundary cells, changed cells since last frame). The candidate set per decision MUST NOT exceed `K` candidates where `K <= 32` (not 4096 brute-force). The default value of `K` MUST be configurable. |
| FR-11 | The saliency extraction function MUST accept a `FrameData` grid and return a list of `(x, y)` coordinate pairs. It MUST be a pure function (no side effects) and individually testable. |

### 2.4 Per-Game World Model

| # | Requirement |
|---|-------------|
| FR-12 | The agent MUST maintain a per-game world model object that accumulates: observed grid states (hashed), transition outcomes, level-completion events, and candidate winning action sequences. |
| FR-13 | The world model MUST be scoped to the current Swarm session; it MUST NOT persist to disk between Kaggle notebook executions (stateless across runs). |
| FR-14 | The world model MUST expose a method `best_known_sequence(level: int) -> list[GameAction] | None` that returns the shortest winning action sequence observed for a given level, or `None` if none exists yet. |

### 2.5 Planning

| # | Requirement |
|---|-------------|
| FR-15 | When the world model holds a known winning sequence for the current level, the agent MUST replay it as the primary plan before falling back to exploration. |
| FR-16 | When no winning sequence is known, the agent MUST apply a heuristic planner that prefers actions producing largest frame delta (measured by grid cell diff count) as a proxy for progress. |
| FR-17 | The planner MUST detect repeated identical frame states (cycle detection) within a level and diversify the action choice when a cycle of length <= 5 is detected. |

### 2.6 Budget Discipline

| # | Requirement |
|---|-------------|
| FR-18 | The agent MUST respect a configurable per-level action budget (`MAX_ACTIONS_PER_LEVEL`, default 120). When the budget is reached without WIN on the current level, the agent MUST issue RESET and resume from the last known level checkpoint. |
| FR-19 | The agent MUST check wall-clock elapsed time before each `choose_action` call and, when within a configurable safety margin of the global deadline (`GLOBAL_DEADLINE_SECONDS`, default 32 400 s = 9 h), MUST call `is_done` to return `True` immediately, preventing timeout disqualification. |
| FR-20 | The agent class MUST expose `MAX_ACTIONS` (inherited from `Agent` ABC, default remains 80 for the framework loop guard) as well as the Synthesist-level `MAX_ACTIONS_PER_LEVEL` constant, which is a separate, higher-level concept controlling per-level exploration depth. |

### 2.7 Offline Guarantee

| # | Requirement |
|---|-------------|
| FR-21 | The agent submission path MUST make zero outbound network calls. All imports, model weights (if any), and game data MUST be available within the Kaggle notebook environment without internet. |
| FR-22 | The local-model advisor hook MUST be present as a typed interface/protocol but MUST default to `OFF` (the hook is a no-op unless explicitly enabled via a feature flag). Enabling the advisor MUST NOT be required for the agent to function or score. |

### 2.8 General Constraints

| # | Requirement |
|---|-------------|
| FR-23 | The agent MUST NOT contain any conditional logic keyed on a specific `game_id` string or any hard-coded game-specific rule. All game knowledge MUST be discovered at runtime. |
| FR-24 | `choose_action` MUST complete in under 10 ms on CPU for the core programmatic path (exploration policy + saliency + world-model lookup). The 10 ms limit excludes any optional model-advisor call. |
| FR-25 | All random choices MUST be seeded from a configurable `SEED` constant (default 42) so that runs are deterministic and reproducible given the same game sequence and frame inputs. |

### 2.9 Offline Mock Simulator

| # | Requirement |
|---|-------------|
| FR-26 | A self-contained `MockEnvironment` class MUST be provided that produces syntactically valid `FrameData` objects (grids up to 64×64, integer values 0–15, valid `GameState`, monotonically non-decreasing `levels_completed`) without requiring the live ARC API. |
| FR-27 | `MockEnvironment` MUST accept configurable scripts (lists of pre-defined transition outcomes) so that deterministic test scenarios can be replayed in CI without network access. |

### 2.10 Kaggle Notebook

| # | Requirement |
|---|-------------|
| FR-28 | A Kaggle notebook (`synthesist_submission.ipynb`) MUST be deliverable that, when executed offline with the competition datasets mounted, imports Synthesist, instantiates a `Swarm`, and calls `swarm.main()` to completion within the 9-hour runtime limit. |
| FR-29 | The notebook MUST install only packages available on Kaggle (pip-installable from cached wheels) or vendored in the submission directory. It MUST NOT call `pip install` against PyPI during evaluation. |

---

## 3. Non-Functional Requirements

| # | Requirement |
|---|-------------|
| NFR-01 | **Offline at evaluation.** No socket, HTTP, or DNS call is permitted on the Kaggle submission path. Tested by running the full harness with `PYTHONHTTPSVERIFY=0` disabled and network namespace restricted. |
| NFR-02 | **9-hour budget.** Total Kaggle notebook wall-clock time (all games, all threads) MUST be <= 32 400 s. The agent MUST self-terminate with clean `cleanup()` before this limit is reached. |
| NFR-03 | **Deterministic and seedable.** Given identical `SEED`, game sequence, and frame inputs, the agent MUST produce the same action sequence on repeated runs. |
| NFR-04 | **Core action latency.** The programmatic `choose_action` path MUST complete in < 10 ms (p99, CPU, single thread) as measured on the mock simulator. |
| NFR-05 | **Module size.** No single source file exceeds 400 lines. Logic is split into focused modules: `perception`, `world_model`, `planner`, `explorer`, `advisor` (stub). |
| NFR-06 | **License.** All original Synthesist source code (excluding vendored third-party files) MUST be MIT-licensed. The complete system MUST be releasable under CC-BY-4.0 as required by ARC Prize winners' terms. |
| NFR-07 | **Code quality.** `ruff check` and `ruff format --check` MUST exit 0 on the entire `synthesist/` source tree. `mypy --strict` (or equivalent type checking) MUST exit 0 excluding vendored files. |
| NFR-08 | **Reproducibility.** A `pyproject.toml` (or `requirements.txt`) with pinned dependency versions MUST be committed. The environment MUST be fully reconstructible from this file. |
| NFR-09 | **Test coverage.** `pytest --cov=synthesist --cov-fail-under=80` MUST pass. Coverage MUST include perception, world-model, planner, explorer, and mock simulator modules. |
| NFR-10 | **Python version.** Python >= 3.12 is required. No Python 3.11 or earlier compatibility shims. |

---

## 4. Non-Goals (Explicitly Out of Scope for This Run)

| # | Non-Goal |
|---|----------|
| NG-01 | **Solving AGI.** Synthesist is a competition agent, not a general intelligence research artifact. |
| NG-02 | **Cloud LLM at evaluation time.** No OpenAI, Anthropic, or other external API call is permitted on the submission path. |
| NG-03 | **Training a policy.** Synthesist does not train any neural network weights during the competition run. Weights (if any) are pre-trained offline. |
| NG-04 | **Local-model advisor (this run).** The advisor hook is an interface-only stub. No local model is loaded, quantized, or run during Phase 0 / Milestone-1. |
| NG-05 | **UI or visualization.** No dashboard, replay viewer, or interactive interface is built. Logging to stdout/file is sufficient for observability. |
| NG-06 | **Per-game tuning.** No game-id-specific parameters are shipped. The 25 public games serve only as a distribution proxy for offline validation. |
| NG-07 | **World-model planner depth beyond heuristic.** Deep search (MCTS, A*, LLM lookahead) is deferred to post-Milestone-1 work. |
| NG-08 | **GPU advisor integration.** RTX 6000 path is available infrastructure but is not activated this run. |
| NG-09 | **Persistence across Kaggle sessions.** The world model is ephemeral; there is no checkpoint/restore mechanism to disk. |

---

## 5. Measurable Success Criteria

Each criterion has a clear PASS/FAIL signal. The `solution-verifier` runs these in order.

### SC-1 — Static Code Quality

| Check | Command | Pass Condition |
|-------|---------|----------------|
| Lint | `ruff check synthesist/` | exit code 0, zero violations |
| Format | `ruff format --check synthesist/` | exit code 0 |
| Type check | `mypy --strict synthesist/` | exit code 0, zero errors |

### SC-2 — Unit and Integration Tests

| Check | Command | Pass Condition |
|-------|---------|----------------|
| Test suite | `pytest tests/ -m "not e2e"` | exit code 0, zero failures |
| Coverage | `pytest --cov=synthesist --cov-fail-under=80` | coverage report >= 80% |
| Perception module | tests covering grid hashing, saliency extraction, frame-delta computation | all pass |
| World-model module | tests covering transition insertion, `best_known_sequence` retrieval, cycle detection | all pass |
| Planner module | tests covering heuristic ranking, replay mode, diversification on cycle | all pass |

### SC-3 — Action Contract Compliance

| Check | Method | Pass Condition |
|-------|--------|----------------|
| Never emits unavailable action | Mock simulator with restricted `available_actions` set | Zero violations across 1 000 synthetic steps |
| RESET on NOT_PLAYED | Unit test | `choose_action` returns `GameAction.RESET` for `NOT_PLAYED` state |
| RESET on GAME_OVER | Unit test | `choose_action` returns `GameAction.RESET` for `GAME_OVER` state |
| ACTION6 candidate bound | Unit test on `saliency.extract(frame)` | `len(candidates) <= K` (default 32) for any valid `FrameData` |

### SC-4 — Offline Harness (Beats Random Baseline)

Run Synthesist and Random agent each against the mock simulator over 25 scripted game
scenarios (or public games if available locally). Both runs MUST have networking disabled
(`PYTHONHTTPSVERIFY=0`, outbound blocked via mock or network namespace).

| Metric | Measurement | Pass Condition |
|--------|-------------|----------------|
| Levels completed | `sum(levels_completed)` across all games | Synthesist >= Random + 1 level (statistically non-trivial improvement) |
| Total actions to first WIN | Mean actions per game to first WIN (games where both agents win) | Synthesist mean <= Random mean |
| Zero network calls | Inspect mock/patch `socket.connect` during full run | No real outbound connection observed |
| No unavailable action emitted | Count actions not in `available_actions` | Zero violations |

### SC-5 — Latency

| Check | Method | Pass Condition |
|-------|--------|----------------|
| Core `choose_action` p99 latency | Time 1 000 calls on mock frames, CPU-only, `timeit` | p99 < 10 ms |

### SC-6 — Budget Compliance

| Check | Method | Pass Condition |
|-------|--------|----------------|
| Global deadline guard | Set `GLOBAL_DEADLINE_SECONDS=60`, run mock simulator for 120 s wall-clock | Agent calls `cleanup()` and `is_done` returns `True` before 60 s expires |
| Per-level budget | Set `MAX_ACTIONS_PER_LEVEL=10`, run mock game with no WIN | Agent issues RESET after exactly 10 level actions |

### SC-7 — Kaggle Notebook Execution

| Check | Method | Pass Condition |
|-------|--------|----------------|
| Notebook runs to completion | Execute `synthesist_submission.ipynb` with `jupyter nbconvert --to notebook --execute` | Exit code 0, final cell produces scorecard output |
| No pip install during run | Inspect notebook cells | Zero `pip install` calls referencing PyPI |
| Offline-only | Run notebook with `--NetworkManager.enabled=False` or equivalent | Notebook completes without network error |

---

## 6. Acceptance Scope: This Run vs Deferred

### In Scope — Milestone-1 (due 2026-06-30)

- Agent contract implementation (FR-01 to FR-05)
- Exploration policy for simple actions (FR-06 to FR-09)
- Saliency-based ACTION6 with bounded K (FR-10 to FR-11)
- Per-game world model with transition table and sequence cache (FR-12 to FR-15)
- Heuristic planner with frame-delta ranking and cycle detection (FR-16 to FR-17)
- Per-level and global budget guards (FR-18 to FR-20)
- Offline guarantee and no-op advisor stub (FR-21 to FR-22)
- General constraints: no game-id hardcoding, determinism, latency (FR-23 to FR-25)
- Mock simulator (FR-26 to FR-27)
- Kaggle notebook (FR-28 to FR-29)
- All success criteria SC-1 through SC-7

### Deferred — Post-Milestone-1 (toward 2026-11-02)

| Feature | Rationale |
|---------|-----------|
| World-model planner depth: MCTS / A* search | NG-07; complexity risk before first submission |
| GPU advisor (local model) activation | NG-04, NG-08; interface-only this run |
| Cross-level world-model transfer (generalizing across games) | Research risk; deferred |
| Persistence / checkpointing across Kaggle sessions | NG-09 |
| Fine-grained ACTION6 search (>32 candidates) with local model guidance | Requires advisor activation |
| Efficiency optimization (reducing actions/level beyond heuristic) | Priority only after reliable completion |
