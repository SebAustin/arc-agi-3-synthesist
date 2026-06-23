# Runbook — Synthesist ARC-AGI-3 Agent

## Development loop

### First-time setup

```bash
cd "/Users/sebastienhenry/Documents/AWS Activate Program/arc-agi-3-agent"
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,framework]"
```

`[dev]` installs `pytest`, `pytest-cov`, `ruff`, `mypy`.
`[framework]` installs `arc-agi>=0.9.6` and `arcengine>=0.9.3` so the adapter
path and integration tests run.

### Full local gate (run before every commit)

```bash
# 1. Lint
ruff check synthesist/

# 2. Format check
ruff format --check synthesist/

# 3. Type check
mypy --strict synthesist/

# 4. Tests + coverage
python -m pytest

# 5. Offline harness
python -m harness.offline_runner
```

All five commands must exit 0. The harness additionally prints `[PASS]` on
both assertions (levels and actions-to-WIN). If any command fails, see the
troubleshooting section below.

### Run a single test file

```bash
python -m pytest tests/test_brain.py -v
```

### Run a specific test

```bash
python -m pytest tests/test_coord_probe.py::test_salient_coordinates_bounded -v
```

---

## Config knobs

All tunables live in `synthesist/config.py` as fields of the `Config` dataclass.
Pass a `Config` override to `Synthesist(..., config=Config(...))` or to
`SynthesistBrain(config=Config(...))` in tests.

| Parameter | Default | Effect |
|-----------|---------|--------|
| `seed` | 42 | RNG seed for all random choices; controls determinism |
| `k_coords` | 32 | Max ACTION6 candidate coordinates per decision (FR-10) |
| `max_actions_per_level` | 120 | Per-level budget before forcing RESET (FR-18) |
| `max_actions_per_game` | 2000 | Framework loop safety ceiling (not the governing limit) |
| `max_failed_attempts` | 4 | Give-up threshold: consecutive no-progress attempts (GAME_OVERs / budget exhaustions without a level-up) |
| `deadline_seconds` | 32 400.0 | Global wall-clock budget in seconds (9 h) |
| `safety_margin_seconds` | 300.0 | Seconds before deadline to start terminating (5 min) |
| `advisor_enabled` | False | Phase-3 local-model advisor; no-op when False |

**Per-level budget behaviour:** when `_level_actions >= max_actions_per_level`
and the agent has not achieved WIN or LEVEL_UP, `Brain.decide()` issues RESET
and increments `_failed_attempts`. After `max_failed_attempts` consecutive such
events with no level-up, `should_give_up()` returns True and the agent exits
the game to free wall-clock for other games.

**Deadline behaviour:** `Budget.near_deadline()` checks
`remaining() <= safety_margin_seconds`. When True, `decide()` immediately
returns RESET and `is_done()` returns True via `should_give_up()`.

---

## Reading offline harness output

```
python -m harness.offline_runner
```

Output columns:

```
Game         Agent        Levels  Actions  ActsToWin   (ms)
toggle       Synthesist        2       14          14  (12.3 ms)
toggle       Random            1      300         300  (8.1 ms)
pinpoint     Synthesist        3       21          21  (15.0 ms)
pinpoint     Random            0      300         300  (9.2 ms)
combo        Synthesist        2       22          22  (11.1 ms)
combo        Random            0      300         300  (10.0 ms)
```

| Column | Meaning |
|--------|---------|
| `Levels` | `frame.levels_completed` at the end of the run |
| `Actions` | Total actions taken (capped at `max_actions=300` for the harness) |
| `ActsToWin` | Actions taken up to the first WIN, or 300 if no WIN |
| `(ms)` | Wall-clock time for this game/agent pair |

**Summary assertions:**

```
[PASS] Synthesist (N) >= Random (M) + 1 on levels
[PASS] Synthesist <= Random on mean actions to first WIN
```

If either prints `[FAIL]`, the harness exits with code 1. This is the SC-4
success criterion from REQUIREMENTS.md.

**RHAE (Relative Human Action Efficiency)** is not computed by the harness
directly — it is the competition's scored metric: `min(human_actions /
agent_actions, 1.0)^2` per level. The harness validates the proxy metrics
(levels completed, actions to WIN) as a stand-in.

---

## Adding a new mock game

1. Open `harness/sim/mock_env.py`.

2. If the game follows a linear sequence of transitions (each action steps
   through a fixed script), use the `Transition` DSL:

   ```python
   _MY_SCRIPT: dict[int, list[Transition]] = {
       0: [
           Transition(action_id=1, next_state=GameState.NOT_FINISHED,
                      grid=[[1, 0]], levels_delta=1),
       ],
       1: [
           Transition(action_id=1, next_state=GameState.WIN,
                      grid=[[1, 1]]),
       ],
   }
   ```

   Then add a factory function and register it in `_GAME_ENTRIES` in
   `harness/offline_runner.py`:

   ```python
   def make_my_env() -> MockEnvironment:
       return MockEnvironment(game_name="custom", transitions=_MY_SCRIPT, win_levels=2)
   ```

3. If the game has state-dependent branching (like "combo"), subclass
   `MockEnvironment` or write a standalone class that exposes `reset()`,
   `step(action: GameAction) -> FrameData`, `current_frame() -> FrameData`,
   and `game_name: str`. See `ComboEnvironment` as the reference implementation.

4. Add tests in `tests/test_integration.py` or a new test file. Verify the
   new game discriminates Synthesist from Random (otherwise it adds no
   signal to the harness).

---

## Offline submission checklist

Cross-reference with `DEPLOYMENT.md` and `SECURITY.md` before committing the
Kaggle notebook.

```
[ ] Local gate passes: ruff, mypy, pytest, offline_runner all exit 0.
[ ] notebook/submission.ipynb opens cleanly with DRY_RUN=True (no import errors).
[ ] DRY_RUN cell in notebook prints "[DRY-RUN COMPLETE] exit 0".
[ ] SECURITY.md offline hardening checklist reviewed:
    [ ] Notebook imports only synthesist + arcengine + numpy.
    [ ] No arc_agi, agents.templates.*, agents.tracing, openai, langchain imports.
    [ ] advisor_enabled=False (default in Config).
    [ ] choose_action fail-soft wrapper (H-1 fix) present in agent.py.
    [ ] Grid sanitization (M-1/M-2 fix) present in make_observation().
[ ] DRY_RUN set to False before committing to Kaggle.
[ ] ARC_API_KEY added to Kaggle Secrets.
[ ] Internet toggled OFF in Kaggle notebook settings.
[ ] Accelerator set to CPU (Milestone-1).
[ ] Three datasets attached in correct order (see kaggle/datasets.md).
[ ] Runtime target confirmed <= 9 hours.
[ ] Notebook saved/committed (not just edited).
[ ] Published under OSI licence (MIT) before 2026-06-30 for Milestone-1.
```

---

## Troubleshooting

### `ModuleNotFoundError: No module named 'arcengine'`

The framework extra was not installed. Run:

```bash
pip install -e ".[framework]"
```

If you only need to run core tests (no integration tests):

```bash
python -m pytest tests/ -k "not integration"
```

The core tests (`test_brain.py`, `test_diff.py`, `test_graph.py`, etc.) do
not require `arcengine`.

### `ModuleNotFoundError: No module named 'agents'`

The vendored ARC-AGI-3-Agents framework is not on `sys.path`. Clone it:

```bash
mkdir -p third_party && cd third_party
git clone https://github.com/arcprize/ARC-AGI-3-Agents.git
cd ARC-AGI-3-Agents && git checkout 10213de83f01df0ef4f0149ee9f8408dcc3772fb
```

Then add `third_party/ARC-AGI-3-Agents` to your `PYTHONPATH` or activate
the venv (the harness imports `agents.agent` from there).

If you only need to run `python -m harness.offline_runner` without the real
`agents.agent`, the shim in `synthesist/agent.py` (`_get_agent_base()`) will
activate automatically when the import fails.

### Tests fail with `coverage < 80%`

Coverage is measured over `synthesist/`. New source files must have
corresponding tests. Run:

```bash
python -m pytest --cov=synthesist --cov-report=term-missing
```

The `show_missing = true` setting in `pyproject.toml` prints uncovered lines.
Add tests for any red lines in the critical modules (brain, perception, model).

### Harness prints `[FAIL]` on levels assertion

Synthesist did not complete at least one more level than Random across the
three mock games (toggle, pinpoint, combo).

Common causes:
- A regression in `salient_coordinates` caused the pinpoint game to fail
  (the only non-background object's centroid must appear in the candidate
  list for Synthesist to win).
- A change to the `SolutionCache` commit/replay logic broke level caching.
- A budget/give-up threshold change caused early exit before WIN.

Debug by running a single game:

```python
from harness.sim.mock_env import make_pinpoint_env
from harness.offline_runner import _run_synthesist
result = _run_synthesist(make_pinpoint_env(), max_actions=300)
print(result)
```

### `mypy --strict` errors after adding a file

- All public functions must have return type annotations.
- Add `from __future__ import annotations` at the top of every new module.
- The `mypy` config in `pyproject.toml` has `[[tool.mypy.overrides]]` that
  suppresses `ignore_missing_imports` for `agents.*` and `arc_agi.*` only.
  Do not add new `# type: ignore` suppressions to core modules.

### Notebook DRY-RUN fails with network error

The `_BlockedSocket` in Cell 4 is designed to raise `OSError` on any socket
creation. If the error occurs before the cell logic (e.g., in an import), a
transitively-imported module is attempting a network call. Check:

```bash
python -c "import synthesist.agent" 2>&1
```

No output means the import is clean. If an error appears, a new import in
`synthesist/` is pulling in a network-capable package.

### Kaggle run exits before completing all games

1. Check the notebook output for `Near global deadline → RESET` log lines.
   If they appear very early, `deadline_seconds` may be set too low.
2. Check for `Level budget exhausted` repeating for the same game — the game
   may be unwinnable within `max_actions_per_level`. Increase it in `Config`.
3. Check for `give_up` log lines — `max_failed_attempts` may be too low for
   hard games. Increase to allow more retries.
4. If the run hit Kaggle's 9-hour hard limit without `is_done` returning True,
   reduce `safety_margin_seconds` to reclaim time (but not below 60 s).

### `ruff check` reports violations

Run `ruff check --fix synthesist/` to auto-fix most issues. For manual fixes:
- `I` (isort): reorder imports alphabetically within groups.
- `B` (bugbear): address mutable default arguments and similar.
- `UP` (pyupgrade): use modern Python 3.12 syntax.
- `SIM` (simplify): collapse redundant conditions.
