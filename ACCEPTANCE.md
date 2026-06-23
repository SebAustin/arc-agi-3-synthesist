# ACCEPTANCE — Synthesist ARC-AGI-3 Agent

**Project:** Synthesist — a model-free, fully-offline programmatic agent for the
**ARC Prize 2026 / ARC-AGI-3** Kaggle competition.
**Date:** 2026-06-23 · **Verdict:** **SOLID (93/100)** — granted by the independent `solution-verifier`.
**Build run scope:** Phase 0 (submittable floor) → Phase 1 (smart explorer) → into Phase 2 (world-model planner).

---

## 1. Success criteria — pass/fail

All criteria verified by **executed** evidence (commands run, output inspected), not claims.

| ID | Criterion | Result | Evidence |
|----|-----------|--------|----------|
| SC-1 | Static quality: `ruff check` + `ruff format --check` + `mypy --strict synthesist/` exit 0 | **PASS** | All three exit 0; 26 files mypy-strict clean (only 3 targeted, justified `# type: ignore` on dynamic framework-adapter lines) |
| SC-2 | Tests green, coverage ≥ 80% across perception/world-model/planner/explorer | **PASS** | **229 passed**, **97.01%** coverage |
| SC-3 | Action contract: only emits available actions; RESET on NOT_PLAYED/GAME_OVER; never `is_done` on GAME_OVER alone; ACTION6 candidates bounded (≤ K) | **PASS** | 1000-step no-unavailable-action sweep; ACTION6 ≤ 32 (observed 17); contract tests pass |
| SC-4 | Beats a random baseline offline: ≥ Random + 1 level **and** ≤ Random mean actions-to-first-win; networking provably disabled | **PASS** | Synthesist **6 levels vs Random 3** (+3); mean actions **28.0 vs 165.7**; socket kill-switch active during run |
| SC-5 | Core `choose_action` p99 < 10 ms (CPU) | **PASS** | p99 ≈ 1.8 ms on 64×64 frames |
| SC-6 | Budget discipline: per-level reset + global deadline + bounded give-up | **PASS** | Budget/deadline/give-up tests pass; `MAX_ACTIONS` config-driven (2000, not the framework floor of 80) |
| SC-7 | Kaggle notebook executes end-to-end offline (no live PyPI) | **PASS** | `nbconvert --execute` exit 0; DRY-RUN, no network; offline `--no-index` install gated behind `not DRY_RUN` |

**Security:** 0 CRITICAL, 0 committed secrets, no network call originates on the submission path.
HIGH **H-1** (fail-soft on malformed/ragged frames) and MEDIUM **M-1/M-2** (cell clamp 0–15, grid crop to 64) **fixed and tested**; **M-4** (MIT `LICENSE`) added. Details in `SECURITY.md`.

**Determinism:** seeded per-instance RNG; offline harness produces identical results across repeated runs.

---

## 2. Final gate (verbatim, this run)

```
[OK] ruff check
[OK] ruff format
[OK] mypy --strict
[OK] pytest: 265 passed | Total coverage: 96.79%
[OK] offline_runner: [PASS] Synthesist (8) >= Random (5) + 1 on levels
                     [PASS] Synthesist <= Random on mean actions to first WIN
```
```
Game       Agent       Levels  Actions  ActsToWin
toggle     Synthesist     1       30        30
toggle     Random         1       53        53
pinpoint   Synthesist     3       22        22      ← coordinate-selection (FR-10/11)
pinpoint   Random         0      300       300      ← Random ~1/4096 per ACTION6
combo      Synthesist     2       32        32      ← ordered-sequence discovery (planning)
combo      Random         2      144       144
```

Reproduce: `cd arc-agi-3-agent && source .venv/bin/activate && ruff check . && ruff format --check . && mypy --strict synthesist/ && python -m pytest --cov-fail-under=80 && python -m harness.offline_runner`

---

## 3. Built

- **`synthesist/`** — model-free agent: perception (diff, connected-component segmentation, tracking), exploration (simple-action probing, ACTION6 saliency ≤ K, curiosity ranking), per-game world model (transition graph, action-effect model, goal-signal detection), BFS planning, solution cache/replay, budget + bounded give-up, and the `Synthesist(Agent)` adapter (the only framework-coupled module; auto-registers via `Agent.__subclasses__()`). Flag-gated Phase-3 advisor stub (`advisor/local_vlm.py`, default OFF, not wired in).
- **`harness/`** — offline mock simulator producing real `FrameData` with discriminating games (`toggle`, `pinpoint`, `combo`), a random baseline, and `offline_runner` (socket kill-switch + Synthesist-vs-Random gate).
- **`notebook/submission.ipynb`** — Kaggle submission: offline wheel install + framework Swarm path (Kaggle) and an offline DRY-RUN smoke path (local/CI).
- **Tests** — 17 test files / 229 tests / 97% coverage, including a 1000-step contract sweep, input-robustness clamps, and an end-to-end network-kill test.
- **CI** — `.github/workflows/ci.yml`: ruff + mypy --strict + pytest (cov ≥ 80) + offline_runner, Python 3.12 & 3.13.
- **Docs** — `README.md`, `ARCHITECTURE.md`, `REQUIREMENTS.md`, `SECURITY.md`, `DEPLOYMENT.md`, `ASSUMPTIONS.md`, `THIRDPARTY.md`, two ADRs, `docs/RUNBOOK.md`, and the `kaggle/` datasets manifest + pinned offline requirements.

## 3b. Post-SOLID enhancement — Phase 2 + Phase 3 (verified)

A follow-up build pass added two capabilities on top of the SOLID baseline, each verified
(265 tests / 96.79% coverage; ruff + mypy --strict clean; SC-4 gate still PASS):

- **Phase 2 — frontier-directed planner (now load-bearing, causally proven).** When local
  probing is exhausted, the brain navigates known graph edges (`TransitionGraph.bfs_path_to`)
  toward the best heuristic frontier instead of dropping to greedy curiosity. A
  `DecoySignalEnvironment` lures curiosity into a trap via a decoy goal-signal; the planner is
  *required* to recover. **Causal proof** (`tests/test_frontier_planner.py::TestFrontierPlannerCausal`):
  planner-ON wins (48 actions); planner stubbed to `None` **fails the level** (142 actions, gives
  up). The test fails if the planner is removed — i.e. the improvement is real, not asserted.
- **Phase 3 — local-model advisor wiring (flag-gated, default OFF, proven safe).** The brain
  consults `LocalAdvisor.propose()` only when `Config.advisor_enabled` is True, behind a
  try/except + availability guard (an advisor can never crash the brain or emit an unavailable
  action). Default OFF → **zero behavior change** (regression-proven by the unchanged 229-test
  baseline + a `FakeAdvisor` test-double covering valid/None/unavailable/raising cases). The
  submission path stays model-free; no model is loaded.

## 3c. Phase 3 — model-backed advisor pipeline (built, CPU-verified)

The full advisor pipeline is now implemented (`synthesist/advisor/encoding.py`,
`model_advisor.py`): grid→bounded-prompt encoding, `ModelAdvisor` with an injectable generator,
a lazy `make_transformers_generator` factory, and robust JSON→`Action` parsing with validation +
fail-soft. Production model: **Qwen2.5-Coder-32B/7B-Instruct** (Apache-2.0); CPU smoke model:
**Qwen2.5-0.5B-Instruct** (Apache-2.0). `torch`/`transformers` are an optional `[advisor]` extra;
importing the model-free path loads neither (lazy import — verified). Default `advisor_enabled=False`
→ no-op stub → zero behavior change (339 tests pass; offline_runner identical). **Verified on CPU:**
encode/parse robustness (44 tests), `ModelAdvisor` via fake generator (19 tests), and a real
end-to-end inference run of the 0.5B model (pipeline executes; the 0.5B is too small to follow the
JSON instruction — expected). **Deferred to the RTX 6000:** production reasoning quality. See
`docs/ADVISOR.md` for the GPU/Kaggle wiring.

## 4. Deferred (future work)

- **Phase 3 — production model on the RTX 6000:** the pipeline is built and CPU-verified; running a
  real quantized open-weight model for actual reasoning lift is deferred to the GPU run, contingent
  on profiling headroom in the 9h budget. Weights must stay Apache/MIT for the OSS rule.
- **Phase 2 depth:** richer goal heuristics / LRTA*-style replanning beyond BFS-over-known-graph.
- **Notebook DRY-RUN suite:** the notebook smoke test still uses the older `navigate` game rather
  than the `pinpoint`/`combo`/`multiroom`/`decoy` discriminators (the authoritative harness uses
  the full suite). Cosmetic; documented in `docs/RUNBOOK.md`.

## 5. Scope honesty (no overclaim)

This is a strong programmatic **baseline** validated on an **offline mock oracle** — NOT the real 110 private games, and NOT a solved-AGI claim. The mock suite is a distribution/capability proxy. No game ids or game-specific rules are hard-coded; all behavior is mechanism-based (diff → hypothesis → plan), which is the basis for generalization to unseen games. Real-leaderboard performance is unknown until run on Kaggle.

## 6. Sponsor next actions (gated — performed by you, not the agency)

Per `DEPLOYMENT.md`: accept the competition rules; attach the `arc_agi_3_wheels` + `environment_files` + framework/synthesist datasets to a notebook; select `Synthesist`; confirm **internet OFF**; commit & run (≤ 9h); and **publish the notebook under an OSI license before 2026-06-30** to qualify for Milestone-1. (Optional) confirm the per-level efficiency cap (1.0 vs 1.15) against the live scorer; (optional) an ARC Prize API key for online scorecard validation.

> The git working tree is ready on branch `feat/synthesist-agent` (local, no remote). It has **not** been committed — say the word and I'll stage the deliverable paths and commit.
