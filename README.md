# Synthesist

Synthesist is a model-free, fully-offline programmatic agent for the
**ARC Prize 2026 / ARC-AGI-3** Kaggle competition. It plays hidden interactive
"games" — each a multi-level puzzle delivered as a JSON grid — by discovering
each game's mechanics at runtime through structured exploration, building a
per-game world model from observed transitions, planning toward WIN with BFS,
and caching winning sequences for replay. No internet, no cloud inference, no
game-specific hardcoding. The sole runtime dependency beyond the competition
framework is NumPy.

## Competition framing

| Item | Value |
|------|-------|
| Competition | ARC Prize 2026 / ARC-AGI-3 on Kaggle |
| Evaluation | 110 hidden games, scored on level completion + squared action-efficiency vs a human baseline |
| Key constraint | **No internet at test time.** Every weight, wheel, and decision must be on-box. |
| Budget | 9 hours wall-clock (32 400 s) |
| Scoring | `sum over levels of min(human_actions / agent_actions, 1.0)^2` |
| Milestone-1 deadline | Publish notebook under OSI licence before 2026-06-30 |

## Quickstart

**Prerequisites:** Python >= 3.12, `uv` or `pip`.

```bash
# 1. Clone and enter the repo
cd "/Users/sebastienhenry/Documents/AWS Activate Program/arc-agi-3-agent"

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Install the package with dev + framework extras
pip install -e ".[dev,framework]"

# 4. Run the full test suite (229 tests, 97% coverage)
python -m pytest

# 5. Run the offline evaluation harness
#    (Synthesist vs Random baseline over 3 mock games, network hard-blocked)
python -m harness.offline_runner
```

Expected harness output (both assertions must print `[PASS]`):

```
[PASS] Synthesist (N) >= Random (M) + 1 on levels
[PASS] Synthesist <= Random on mean actions to first WIN
```

## Architecture in brief

```
FrameData (arcengine)
    │
    ▼
synthesist/agent.py  ← ONLY file that imports arcengine/arc_agi
  _build_observation()
    │
    ▼
synthesist/observation.py  →  Observation (numpy grid, state str,
  make_observation()            levels_completed, available tuple)
    │
    ▼
synthesist/brain.py  SynthesistBrain.decide()  [8-step state machine]
  ├─ Step 1: NOT_PLAYED / GAME_OVER  → RESET
  ├─ Step 2: update world model (diff + segment + classify_effect)
  ├─ Step 3: replay cached winning sequence  (SolutionCache)
  ├─ Step 4: Phase A — probe untried simple actions (ACTION1–5, 7)
  ├─ Step 5: Phase B — probe salient ACTION6 coordinates (≤ K=32)
  ├─ Step 6: BFS plan toward LEVEL_UP/WIN frontier (TransitionGraph)
  ├─ Step 7: curiosity fallback — ranked actions (ActionModel + RNG)
  └─ Step 8: budget guard — RESET if level exhausted or near deadline
    │
    ▼
Action (internal frozen dataclass)
    │  _translate()
    ▼
GameAction (arcengine enum)  →  returned to framework
```

```
Perception modules            World-model modules
  perception/diff.py            model/graph.py       TransitionGraph
  perception/segment.py         model/hypotheses.py  ActionModel
  perception/track.py           model/state_hash.py  canonical_hash
  explore/coord_probe.py
  explore/simple_probe.py     Solutions / Budget
  explore/curiosity.py          solutions/cache.py   SolutionCache
                                plan/budget.py       Budget
                                plan/search.py       plan_next (BFS)
```

## Framework integration

`Synthesist` subclasses the `Agent` ABC from `agents.agent` (vendored
ARC-AGI-3-Agents framework, commit `10213de`). The Swarm creates one
`Synthesist` instance per `game_id` and threads them. Auto-registration happens
via `Agent.__subclasses__()` when the notebook imports `synthesist.agent`.

The **core brain has zero framework dependencies** — it operates on plain Python
`Observation` + `Action` types. Only `synthesist/agent.py` touches
`arcengine`/`arc_agi` types. This means unit tests run without the competition
packages installed.

## Offline / Kaggle submission

The Kaggle submission is `notebook/submission.ipynb`. Set `DRY_RUN = True`
(default) to run against the offline `MockEnvironment`; set `DRY_RUN = False`
on Kaggle with the three competition datasets attached. The notebook installs
wheels from a pre-cached dataset using `pip install --no-index --find-links`,
making zero PyPI requests.

Full deployment steps: [DEPLOYMENT.md](DEPLOYMENT.md)

## Project layout

```
arc-agi-3-agent/
├── synthesist/              # Agent source (brain, config, perception …)
│   ├── agent.py             # Synthesist class — only arcengine-coupled file
│   ├── brain.py             # SynthesistBrain — 8-step decision engine
│   ├── config.py            # Config dataclass (all tunables)
│   ├── observation.py       # Observation dataclass + make_observation()
│   ├── actions.py           # Internal Action type + factory functions
│   ├── perception/          # diff, segment, track
│   ├── explore/             # simple_probe, coord_probe, curiosity
│   ├── model/               # graph, hypotheses, state_hash
│   ├── plan/                # search (BFS), budget
│   ├── solutions/           # cache (SolutionCache)
│   └── advisor/             # local_vlm.py — Phase-3 stub (no-op)
├── harness/                 # Offline evaluation harness
│   ├── offline_runner.py    # python -m harness.offline_runner
│   ├── random_baseline.py   # Random agent for comparison
│   └── sim/mock_env.py      # MockEnvironment + ComboEnvironment
├── tests/                   # 229 tests, 97% coverage
├── notebook/
│   ├── submission.ipynb     # Kaggle competition notebook
│   └── submission.py        # Jupytext percent-script source
├── kaggle/
│   ├── datasets.md          # Dataset manifest + creation instructions
│   └── requirements-offline.txt  # Pinned wheel versions
├── third_party/             # Vendored ARC-AGI-3-Agents (gitignored)
├── docs/
│   ├── adr/                 # Architecture Decision Records
│   └── RUNBOOK.md           # Operational runbook
├── ARCHITECTURE.md          # System design and data flow
├── DEPLOYMENT.md            # Kaggle submission runbook
├── REQUIREMENTS.md          # Functional + non-functional requirements
├── ASSUMPTIONS.md           # Assumption register
├── SECURITY.md              # Security audit + hardening checklist
├── THIRDPARTY.md            # Third-party attribution
└── pyproject.toml           # Package config, pinned deps, tool settings
```

## Scope statement

Synthesist is a **strong programmatic baseline**, not a solved-AGI claim. It
beats a random baseline by 6 levels to 3 on the offline mock suite and
demonstrates deterministic, offline-safe play. The Phase-3 GPU advisor
(`synthesist/advisor/local_vlm.py`) is an interface-only stub — no model is
loaded or run in this build.

## License

MIT — see `LICENSE`. The submission artefact additionally falls under
CC-BY-4.0 as required by ARC Prize winners' terms (see ASSUMPTIONS.md A-12).

## Further reading

- [ARCHITECTURE.md](ARCHITECTURE.md) — component design and data flow
- [docs/RUNBOOK.md](docs/RUNBOOK.md) — dev loop, operations, troubleshooting
- [DEPLOYMENT.md](DEPLOYMENT.md) — Kaggle submission checklist and runbook
- [SECURITY.md](SECURITY.md) — security audit and hardening checklist
- [REQUIREMENTS.md](REQUIREMENTS.md) — full functional and non-functional requirements
