# SECURITY.md — Synthesist ARC-AGI-3 Agent

**Audit date:** 2026-06-23 · **Scope:** `synthesist/` + `harness/` submission path, with risk callouts on the vendored `third_party/ARC-AGI-3-Agents/` framework.

## Executive summary

**No CRITICAL issues. No committed secrets. No network call on the submission path.**
The core decision engine (`synthesist/`) was verified by static grep and runtime
module-tracing to import **zero** HTTP/RPC clients, make **no** environment reads, and
contain **no** `eval`/`exec`/`pickle`/`subprocess`/file-I/O. The offline guarantee is
backed by a `socket` kill-switch in `harness/offline_runner.py` and asserted by
`tests/test_network_kill.py`.

The main residual risk was **input robustness** on untrusted game frames — now
remediated at the trust boundary (see H-1 / M-1 / M-2 below, all **FIXED**).

Severity counts (original): CRITICAL 0 · HIGH 1 · MEDIUM 4 · LOW 5 · INFO 3.
Status: **all HIGH and actionable MEDIUM findings remediated**; remaining items are LOW / defense-in-depth.

## Trust boundaries

1. **Untrusted game frames.** `FrameData.frame` / `.available_actions` / `.state` are
   external data. Entry point: `synthesist/agent.py` → `observation.make_observation` →
   brain. Now validated/clamped at this boundary.
2. **The vendored framework.** `third_party/.../agents/agent.py` reads `ARC_API_KEY`
   from env and decorates `main()` with networked tracing. The submission path does
   **not** use that networked runner; `Synthesist` only subclasses the `Agent` ABC.
3. **Data stores.** All in-RAM, ephemeral per game instance (`SolutionCache`,
   `TransitionGraph`, `ActionModel`). No disk persistence.
4. **Sensitive data.** Only `ARC_API_KEY` (dev-only), env-sourced, never committed.

## STRIDE table

| STRIDE | Applicability (offline notebook agent) | Status |
|---|---|---|
| Spoofing | Low — no auth surface offline | Clean |
| Tampering | Medium — untrusted frames are the only mutable external input | H-1, M-1, M-2 **FIXED** |
| Repudiation | N/A — single process; `logging` present | Clean |
| Information disclosure | Low — no secrets on path, no outbound channel | Clean |
| Denial of service | Medium — malformed frame could crash a game thread; unbounded grid could inflate latency | H-1, M-2 **FIXED**; loops bounded (N-2) |
| Elevation of privilege | N/A — no eval/exec/pickle/subprocess/deserialization | Clean |

## Findings

### H-1 (HIGH) — Malformed/ragged grid crashed `choose_action` — **FIXED**
A non-rectangular frame raised `ValueError` out of `choose_action`, aborting that game
and forfeiting its remaining levels. **Remediation applied:** `grid_from_raw`
(`synthesist/observation.py`) now rectangularises ragged input (pad/truncate to modal
width); `choose_action` (`synthesist/agent.py`) wraps observation-build + decide in a
fail-soft `try/except` returning `GameAction.RESET`. Covered by
`tests/test_input_robustness.py`.

### M-1 (MEDIUM) — Cell values outside 0–15 accepted silently — **FIXED**
`make_observation` now clamps cells into `[0, 15]` via `sanitize_grid`, preventing
world-model corruption / hash aliasing from out-of-range values.

### M-2 (MEDIUM) — No grid-size cap (oversized grids accepted) — **FIXED**
`sanitize_grid` crops grids to `MAX_GRID_DIM=64` before perception, bounding per-step
latency (NFR-04). `salient_coordinates` was already bounded (≤`k`, clipped to [0,63]).

### M-3 (MEDIUM) — Heavy network-capable deps must stay off the submission path — **MITIGATED**
`pyproject.toml` isolates `arc-agi`/`arcengine` under the optional `framework` extra;
`numpy` is the only hard runtime dep. The submission notebook imports **only**
`synthesist` + `arcengine` + `numpy`, never `arc_agi`, `agents.templates.*`, or
`agents.tracing`. Enforced by the offline hardening checklist below.

### M-4 (MEDIUM) — Open-source obligation: missing `LICENSE` — **FIXED**
Added top-level `LICENSE` (MIT). `README.md` produced by the documentation phase. Any
future advisor weights must be Apache-2.0 / MIT for the CC-BY-4.0 winner terms.

### L-1 (LOW) — `GameAction.set_data` mutates a shared enum member
`synthesist/agent.py` attaches coords to the `GameAction.ACTION6` enum member — the
framework's own idiom (see `random_agent.py`). Synchronous read by the framework makes
this safe in practice; flagged as a latent concurrency note for the parallel Swarm.

### L-2 (LOW) — Brain ultimate-fallback could call `simple("ACTION6")` — **MITIGATED**
The `choose_action` fail-soft wrapper (H-1 fix) now contains any such error → RESET.

### L-3 (LOW) — `.gitignore` referenced a missing pin doc — **FIXED**
Added `THIRDPARTY.md` pinning the framework commit `10213de…`.

### L-5 (LOW) — Kill-switch only patches `socket.socket` (defense-in-depth)
Adequate as evidence (core makes no calls). The authoritative guarantee is Kaggle's
no-internet kernel mode; optionally also patch `socket.create_connection`.

### INFO (positive controls)
- **N-1:** No `synthesist/` module *originates* a network call or env read
  (grep-verified across all modules); importing `synthesist.agent` does not import
  `arc_agi`, `agents`, `openai`, `httpx`, `requests`, or any tracing module. The
  stdlib `socket`/`ssl` modules appear only transitively (pulled by numpy) as
  imports — no client is instantiated and no `connect()` is made on the core path.
- **N-2:** RNG seeded per-instance (`random.Random(config.seed)`); ACTION6 candidates
  bounded (≤32, clipped to [0,63]); action budget + per-game ceiling + give-up + 9h
  deadline bound all loops and wall-clock. No infinite loop / unbounded memory.
- **N-3:** No hard-coded secrets (grep for `sk-`, `ghp_`, `AKIA`, `xox*`, bearer/secret
  — none). `.env` gitignored; only `.env.example` placeholder tracked.

## Offline submission hardening checklist
- [ ] Run the final notebook in Kaggle **no-internet** kernel mode (authoritative guarantee).
- [ ] Notebook imports **only** `synthesist` + `arcengine` + `numpy` (never `arc_agi`,
      `agents.templates.*`, `agents.tracing`, `openai`, `langchain`, `agentops`, `langsmith`).
- [ ] Confirm `advisor_enabled=False` (default) — no model load path exercised.
- [x] `choose_action` returns RESET on any internal exception (H-1).
- [x] Clamp cell values to 0–15 and cap grid dims at 64 in `make_observation` (M-1/M-2).
- [x] Add `LICENSE` (MIT) + `THIRDPARTY.md` (M-4, L-3).
- [ ] Verify no `pip install` against PyPI in any notebook cell (offline `--no-index`).
- [x] `tests/test_network_kill.py` + offline harness run in CI as the offline regression gate.
