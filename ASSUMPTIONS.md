# Synthesist — Assumptions Register
## ARC Prize 2026 / ARC-AGI-3 (Kaggle)

_Analyst: requirements-analyst agent — 2026-06-23_

Each assumption records: what was assumed, why it was assumed, and how to override it if the assumption turns out to be wrong.

---

## A-01 — Per-Level Efficiency Cap = 1.0

| Field | Detail |
|-------|--------|
| **Assumed** | `min(human_actions / agent_actions, 1.0) ** 2` means the per-level score is bounded at 1.0. |
| **Why** | The competition brief states this formula. The methodology page reportedly shows 1.15 in one location, which is internally inconsistent with a `min(..., 1.0)` cap. |
| **Impact** | Low. Using 1.0 as the cap produces a conservative score estimate. If the cap is actually higher than 1.0, the agent could score above 1.0 per level by being faster than human reference, which only helps us. |
| **Override** | Confirm against the live scorer's response for a benchmark game once the API is accessible. If the effective cap differs, update the budget guards in `planner.py` accordingly. No code logic depends on this constant being exactly 1.0 today. |

---

## A-02 — PyPI Package API Parity With Kaggle Wheels

| Field | Detail |
|-------|--------|
| **Assumed** | `arcengine==0.9.3` and `arc-agi==0.9.9` available on PyPI expose the same public API (`FrameData`, `GameAction`, `GameState`, `EnvironmentWrapper`, `Arcade`) as the wheel versions installed in the Kaggle evaluation environment. |
| **Why** | Local development requires installable packages. The project's `pyproject.toml` already pins `arc-agi>=0.9.1`, and the README changelog indicates 0.9.3 introduced breaking field renames (`score` -> `levels_completed`, `win_score` -> `win_levels`). |
| **Impact** | High if wrong. Any API mismatch will cause `AttributeError` or `ValidationError` at evaluation time. |
| **Override** | Before final submission, run `python -c "import arcengine, arc_agi; print(arcengine.__version__, arc_agi.__version__)"` inside a Kaggle notebook (internet-enabled session) and compare against the versions used locally. Pin exact matching versions in `pyproject.toml`. |

---

## A-03 — ACTION7 Semantics Are Empirical Per Game

| Field | Detail |
|-------|--------|
| **Assumed** | ACTION7 may behave as an "undo", "secondary action", or produce a null effect depending on the game; no single semantic is universal. |
| **Why** | The framework added ACTION7 in v0.9.2 with no stated semantics. The ARC-AGI-3 design principle is that action semantics are unknown and must be discovered. |
| **Impact** | Medium. If ACTION7 were universally "undo", the explorer could use it for state recovery. Since we assume unknown semantics, the explorer treats it identically to ACTION1–ACTION5 and discovers its effect empirically. |
| **Override** | If competition documentation is released that specifies ACTION7 semantics, update `explorer.py` to encode that knowledge as a prior (while preserving the empirical path as a fallback). |

---

## A-04 — Public Game Set as Distribution Proxy

| Field | Detail |
|-------|--------|
| **Assumed** | The 25 publicly available games are drawn from the same distribution as the 110 private evaluation games (55 public LB + 55 private LB). No private game has mechanics structurally different from anything seen in the public set. |
| **Why** | Standard Kaggle competition practice; the public set is a disclosed subset of the full evaluation set. |
| **Impact** | Medium. If private games introduce qualitatively new mechanic classes (e.g., ACTION6-only games with no simple-action progress signal), the heuristic planner may underperform. |
| **Override** | Not directly overridable pre-competition. Mitigate by ensuring the planner degrades gracefully to random exploration when no useful signal is detected within K steps, rather than stalling. |

---

## A-05 — Python >= 3.12, CPU-First Build

| Field | Detail |
|-------|--------|
| **Assumed** | The development and Kaggle evaluation environment runs Python 3.12 or higher. The agent is built and validated on CPU; GPU (RTX 6000) is available on Kaggle but not required this run. |
| **Why** | The upstream `pyproject.toml` specifies `requires-python = ">=3.12"`. The `.python-version` file in the repo pins a specific 3.12.x patch. |
| **Impact** | Low for CPU assumption (Phase 0 is programmatic). Medium if the Kaggle kernel defaults to an older Python. |
| **Override** | Check the Kaggle kernel Python version in the notebook header. If < 3.12, pin the runtime to 3.12 using Kaggle's Python version selector or a `!python --version` guard cell at the top of the notebook. |

---

## A-06 — Mock Simulator Faithfully Mimics Frame/Action Schema

| Field | Detail |
|-------|--------|
| **Assumed** | `MockEnvironment` (to be built) produces `FrameData` objects that are structurally identical to what the real `EnvironmentWrapper.step()` returns: same field names, same value ranges (grids 0–15, `GameState` enum, `levels_completed` non-decreasing, `available_actions` as a list of `GameAction`). |
| **Why** | The mock is a dev aid; it must not introduce structural differences that mask bugs visible only against the real environment. |
| **Impact** | High if wrong. A mock that permits values the real env rejects will allow tests to pass while hiding runtime bugs. |
| **Override** | Validate the mock against the real environment by running an integration test that sends the same action sequence to both and asserts structural equivalence of outputs. Do this at least once before Milestone-1 submission. |

---

## A-07 — Swarm Runs One Agent Instance Per Game (Not Per Level)

| Field | Detail |
|-------|--------|
| **Assumed** | The `Swarm` class creates one `Agent` instance per `game_id` and that instance handles all levels within the game (levels increment via `levels_completed` within a single agent lifetime). |
| **Why** | Reading `swarm.py`: the Swarm creates one agent per game and threads them. Reading `agent.py`: the main loop continues until `is_done` returns True; `levels_completed` increments within that loop. |
| **Impact** | High for world-model design. The per-game world model must persist across level transitions within one agent run. |
| **Override** | If the competition environment resets agent state between levels, the world model must be redesigned. Verify by logging `levels_completed` during a live run and confirming the value increments within a single agent loop iteration. |

---

## A-08 — `available_actions` Is Populated On Every Non-Initial Frame

| Field | Detail |
|-------|--------|
| **Assumed** | `latest_frame.available_actions` is a non-empty list on every frame received after the initial `RESET`, and always includes at least one non-RESET action when state is `NOT_FINISHED`. |
| **Why** | `FrameData` has an `available_actions` field added in v0.9.2. The initial frame constructed in `Agent.__init__` has `levels_completed=0` and no `available_actions`. |
| **Impact** | Medium. If `available_actions` can be empty or `None` mid-game, the fallback logic in `choose_action` must handle that case gracefully. |
| **Override** | Add a defensive check: if `available_actions` is empty or None on a non-initial frame, log a warning and fall back to the full `GameAction` enum minus RESET. |

---

## A-09 — ACTION6 Coordinate Domain Is [0, 63] Inclusive on Both Axes

| Field | Detail |
|-------|--------|
| **Assumed** | Valid ACTION6 coordinates are integers in the range [0, 63] on both x and y axes, matching the maximum grid dimension of 64×64 (zero-indexed). |
| **Why** | The existing test in `test_core.py` validates that `x=-1` and `y=64` both raise exceptions for ACTION6, confirming the valid range is [0, 63]. |
| **Impact** | Low; well-established by existing tests. |
| **Override** | No override needed unless the grid dimension specification changes in a future arcengine release. |

---

## A-10 — Default `K` (ACTION6 Candidate Bound) = 32

| Field | Detail |
|-------|--------|
| **Assumed** | Bounding ACTION6 candidate coordinates to K=32 per decision captures sufficient signal from salient cells (changed cells, unique-value cells, boundary cells) while remaining far below the brute-force ceiling of 4096. |
| **Why** | 32 candidates covers the typical number of meaningful interactive points in a 64×64 grid without the latency cost of evaluating all cells. This is an initial conservative default. |
| **Impact** | Medium. If games require fine-grained grid targeting beyond 32 candidate points, win rates on ACTION6-heavy games may be suboptimal. |
| **Override** | Expose `SALIENCY_K` as a configurable constant in `synthesist/config.py`. Tune by measuring win rates on the public game set with K=16, 32, 64 and selecting the best-performing value before final submission. |

---

## A-11 — Global Deadline Safety Margin = 300 Seconds

| Field | Detail |
|-------|--------|
| **Assumed** | The agent checks `elapsed >= (GLOBAL_DEADLINE_SECONDS - 300)` as its shutdown trigger, reserving 5 minutes for cleanup and scorecard close operations. |
| **Why** | Kaggle's 9-hour hard limit is unforgiving. A 5-minute margin provides buffer for `cleanup()`, `close_scorecard()`, and any thread join latency in `Swarm.main()`. |
| **Impact** | Low. A margin that is too large wastes game time; a margin that is too small risks timeout disqualification. 5 minutes is conservative. |
| **Override** | Expose `DEADLINE_MARGIN_SECONDS` in `synthesist/config.py`. Reduce if profiling shows cleanup is consistently under 60 seconds. |

---

## A-12 — MIT License Is Compatible With CC-BY-4.0 Winner Requirement

| Field | Detail |
|-------|--------|
| **Assumed** | Releasing Synthesist under MIT satisfies the competition's CC-BY-4.0 open-source requirement for winners, because MIT is a permissive license compatible with CC-BY-4.0 attribution requirements. |
| **Why** | CC-BY-4.0 requires attribution but does not restrict commercial use or impose copyleft. MIT is similarly permissive and widely accepted as compatible. |
| **Impact** | Low. |
| **Override** | If the competition terms specifically require CC-BY-4.0 as the license (not just compatible), dual-license the source under MIT AND CC-BY-4.0. Confirm with the ARC Prize legal/rules team before final submission. |
