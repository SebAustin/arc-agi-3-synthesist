# ADR-0001 — Model-Free Programmatic Agent for Milestone-1

**Status:** Accepted  
**Date:** 2026-06-23

---

## Context

ARC-AGI-3 requires an agent to play 110 hidden games in a Kaggle notebook
environment with:

- **No internet access** at evaluation time (Kaggle's no-internet kernel mode).
- **No PyPI** — only pre-cached wheels may be installed.
- **9-hour wall-clock budget** shared across all games.
- **Unknown game mechanics** — rules and action semantics are different for
  every game and must be discovered at runtime.
- **CPU-only** for Milestone-1 (RTX 6000 available as future infrastructure
  but not activated).

A local-LLM or VLM approach (e.g., loading a quantized Llama/Gemma model)
would require:
- Large model weights shipped as a Kaggle dataset (hundreds of MB to GB).
- GPU memory or significant CPU inference latency per step.
- Prompt engineering tuned to visual grid reasoning that is itself unknown.
- Additional risk surface: model load failures, OOM, and latency overruns.

A brute-force search approach (MCTS, A*) would require either a ground-truth
model (unavailable for unseen games) or many expensive rollouts, risking budget
exhaustion on any single game.

---

## Decision

Implement a **model-free programmatic agent** for Milestone-1:

1. Structured exploration of available simple actions (ACTION1–ACTION5,
   ACTION7) in per-state contexts, treating each as empirically unknown.
2. Saliency-based ACTION6 coordinate selection (bounded to K=32 candidates)
   derived from connected-component segmentation, change diffs, and coarse
   zone coverage — no brute-force grid search.
3. A lightweight per-game transition graph (`TransitionGraph`) and action
   effect model (`ActionModel`) built from observed `(state, action, state')`
   triples.
4. BFS planning over the known graph toward LEVEL_UP/WIN frontier states.
5. Winning sequence caching and replay to minimize actions on repeated levels.
6. Per-level budget (120 actions) and global deadline guard (9 h − 5 min
   margin) with a give-up policy to free wall-clock for winnable games.

The local-model advisor interface (`synthesist/advisor/local_vlm.py`) is
present as a typed no-op stub, wired behind `Config.advisor_enabled = False`,
so it can be activated in Phase 3 without reshaping the brain.

---

## Consequences

**Positive:**
- Zero model weights, zero GPU requirement, zero model-load risk for Milestone-1.
- All decisions complete in < 10 ms on CPU (p99 target, core path).
- Fully deterministic given a fixed seed; reproducible in CI.
- Simple to audit for offline compliance (`SECURITY.md`).
- Establishes a scored baseline: beats random by at least 1 level on the mock
  suite; can only improve with Phase-3 advisor or deeper search.

**Negative / trade-offs:**
- Cannot generalize beyond what the heuristic exploration discovers.
  Games requiring long action sequences or deep ordering (e.g., multi-step
  combos not hit within the budget) may remain unsolved.
- BFS planning is shallow — no MCTS, no lookahead beyond the known graph.
- ACTION6 salient coordinate selection may miss fine-grained targets if
  K=32 does not include the winning cell for unusual grid layouts.

**Upgrade path:**
1. Activate `LocalAdvisor` (Phase 3): subclass, load weights, wire between
   Phase B and BFS in `brain.py`, guarded by `Config.advisor_enabled`.
2. Replace BFS with MCTS or A* once the graph is dense enough to support
   accurate value estimates (post-Milestone-1).
3. Increase K or add a model-guided coordinate selector for ACTION6.
