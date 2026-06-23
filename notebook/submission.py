# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Synthesist — ARC Prize 2026 / ARC-AGI-3 Submission
#
# **Agent:** Synthesist (model-free, offline, programmatic)
# **License:** MIT (source) / CC-BY-4.0 (submission artefact per ARC Prize winners' terms)
# **Deadline:** Publish notebook under OSI licence before 2026-06-30 for Milestone-1
#
# ## How this notebook works
#
# | Mode | Trigger | Behaviour |
# |------|---------|-----------|
# | DRY-RUN (default) | `DRY_RUN = True` | Runs Synthesist against the offline `MockEnvironment`; no Kaggle datasets required; no network. |
# | KAGGLE (submission) | `DRY_RUN = False` | Installs wheels, wires the real ARC Swarm, plays all competition games. |
#
# Set `DRY_RUN = False` only on Kaggle with the three required datasets attached.

# %% [markdown]
# ## Cell 0 — Configuration flag
#
# Flip to `False` on Kaggle before committing the submission run.

# %%
# ruff: noqa: E402  -- notebook cells intentionally interleave config and imports
import os  # noqa: E402
import sys  # noqa: E402

# ---------------------------------------------------------------------------
# CONFIGURATION — change only this cell
# ---------------------------------------------------------------------------
DRY_RUN: bool = True  # True = offline dry-run; False = real Kaggle submission
# ---------------------------------------------------------------------------

print(f"DRY_RUN={DRY_RUN}  |  Python {sys.version.split()[0]}  |  platform={sys.platform}")

# %% [markdown]
# ## Cell 1 — Offline wheel install (Kaggle path only)
#
# On Kaggle, three datasets must be attached before running:
#
# | Dataset slug | Kaggle path | Contents |
# |---|---|---|
# | `arc_agi_3_wheels` | `/kaggle/input/arc-agi-3-wheels/` | `arcengine-0.9.3-*.whl`, `arc_agi-0.9.9-*.whl`, `numpy-2.5.0-*.whl` |
# | `environment_files` | `/kaggle/input/arc-agi-3-environment-files/` | Game environment JSON files |
# | `synthesist-code` | `/kaggle/input/synthesist-code/` | This repo's `synthesist/`, `harness/`, `third_party/` trees |
#
# The install cell uses `--no-index --find-links` so pip never contacts PyPI.

# %%
if not DRY_RUN:
    # Offline install — wheels must be pre-attached as a Kaggle dataset.
    # Adjust the dataset slug path if the sponsor renames the wheels dataset.
    _WHEELS_DIR = "/kaggle/input/arc-agi-3-wheels"
    os.system(
        f"pip install --quiet --no-index --find-links={_WHEELS_DIR} "
        "arcengine arc-agi numpy"
    )
    print("Offline wheel install complete.")
else:
    print("DRY_RUN: skipping pip install (packages already available in local venv).")

# %% [markdown]
# ## Cell 2 — Path setup
#
# Adds the vendored ARC-AGI-3-Agents framework and the Synthesist package to
# `sys.path`.  On Kaggle these live under the `synthesist-code` dataset mount.
# Locally they live in the repo tree relative to this notebook.

# %%
def _add_path(p: str) -> None:
    """Insert *p* at sys.path[0] if it exists and is not already present."""
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)
        print(f"  + {p}")


print("Configuring sys.path …")

if not DRY_RUN:
    # Kaggle dataset mount points
    _CODE_ROOT = "/kaggle/input/synthesist-code"
    _add_path(f"{_CODE_ROOT}/third_party/ARC-AGI-3-Agents")
    _add_path(_CODE_ROOT)
else:
    # Local repo layout (notebook lives in <repo>/notebook/)
    _REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__) if "__file__" in dir() else ".", ".."))
    _add_path(os.path.join(_REPO_ROOT, "third_party", "ARC-AGI-3-Agents"))
    _add_path(_REPO_ROOT)

print("sys.path configured.")

# %% [markdown]
# ## Cell 3 — Disable tracing / AgentOps (both paths)
#
# The framework calls `agents.tracing.initialize(api_key=…)`.  When
# `AGENTOPS_API_KEY` is absent or empty, `initialize` is a no-op.  We also
# set the relevant env-vars the framework checks so no outbound connection
# is attempted.

# %%
# Ensure no network calls from the framework's optional observability layer
os.environ.setdefault("AGENTOPS_API_KEY", "")
os.environ.setdefault("OPENAI_API_KEY", "")
os.environ.setdefault("ARC_API_KEY", "")
# Route the framework to offline/local operation mode
os.environ.setdefault("OPERATION_MODE", "offline")
os.environ.setdefault("ENVIRONMENTS_DIR", "environment_files")
os.environ.setdefault("RECORDINGS_DIR", "recordings")
os.environ.setdefault("DEBUG", "False")
print("Environment flags set for offline/no-trace operation.")

# %% [markdown]
# ## Cell 4 — OFFLINE DRY-RUN
#
# Imports `Synthesist` via the offline shim path (no real `agents.agent`
# dependency), runs it against `MockEnvironment`, and prints the same
# summary table as `harness/offline_runner.py`.
#
# This cell is the *only* one that executes in DRY_RUN mode.  The Kaggle
# Swarm cell below is guarded so it is skipped.

# %%
if DRY_RUN:
    import socket
    import time
    from typing import Any

    # ------------------------------------------------------------------
    # Hard-block the network to prove zero outbound calls
    # ------------------------------------------------------------------
    _real_socket = socket.socket

    class _BlockedSocket:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise OSError("[DRY-RUN] Network is DISABLED — no outbound connections permitted.")

    socket.socket = _BlockedSocket  # type: ignore[misc,assignment]

    try:
        # Import Synthesist — uses the offline shim when agents.agent is absent
        from arcengine import GameState  # noqa: I001
        from harness.sim.mock_env import MockEnvironment, make_navigate_env, make_toggle_env
        from synthesist.agent import Synthesist
        from synthesist.config import Config

        def _run_synthesist_dry(env: MockEnvironment, max_actions: int = 300) -> dict[str, int | float]:
            cfg = Config(seed=42, max_actions_per_level=120)
            agent = Synthesist(
                card_id="dryrun",
                game_id=env.game_name,
                agent_name="synthesist-dryrun",
                ROOT_URL="http://localhost",
                record=False,
                arc_env=None,
                config=cfg,
            )
            frame = env.reset()
            total_actions = 0
            actions_to_first_win: int | None = None

            for _ in range(max_actions):
                frames = [frame]
                if agent.is_done(frames, frame):
                    break
                game_action = agent.choose_action(frames, frame)
                frame = env.step(game_action)
                total_actions += 1
                if frame.state is GameState.WIN and actions_to_first_win is None:
                    actions_to_first_win = total_actions
                    break

            return {
                "levels_completed": frame.levels_completed,
                "total_actions": total_actions,
                "actions_to_first_win": actions_to_first_win if actions_to_first_win is not None else max_actions,
            }

        _GAMES_DRY = [("toggle", make_toggle_env), ("navigate", make_navigate_env)]

        print()
        print("=" * 70)
        print("Synthesist — OFFLINE DRY-RUN (MockEnvironment)")
        print("=" * 70)
        print(f"{'Game':<12} {'Levels':>6} {'Actions':>8} {'ActsToWin':>10} {'ms':>8}")
        print("-" * 70)

        total_levels = 0
        total_wins = 0.0

        for game_name, env_factory in _GAMES_DRY:
            env = env_factory()
            t0 = time.monotonic()
            result = _run_synthesist_dry(env)
            elapsed_ms = (time.monotonic() - t0) * 1000

            total_levels += result["levels_completed"]
            total_wins += result["actions_to_first_win"]

            print(
                f"{game_name:<12}"
                f" {result['levels_completed']:>6}"
                f" {result['total_actions']:>8}"
                f" {result['actions_to_first_win']:>10}"
                f" {elapsed_ms:>7.1f}ms"
            )

        print("=" * 70)
        print(f"Total levels completed : {total_levels}")
        print(f"Mean actions to first WIN: {total_wins / max(len(_GAMES_DRY), 1):.1f}")
        print("Network blocked: all socket calls would raise OSError.")
        print("[DRY-RUN COMPLETE] exit 0")
        print("=" * 70)

    finally:
        # Restore socket for Jupyter's own comms after the cell
        socket.socket = _real_socket  # type: ignore[misc,assignment]

else:
    print("DRY_RUN=False — skipping dry-run cell; Kaggle Swarm cell will run instead.")

# %% [markdown]
# ## Cell 5 — Register Synthesist and run the real ARC Swarm (Kaggle path only)
#
# This cell is **skipped** during dry-run.  On Kaggle (`DRY_RUN=False`):
#
# 1. Imports `Synthesist` so it registers itself via `Agent.__subclasses__()`.
# 2. Discovers available games from the ARC environment.
# 3. Builds a `Swarm` for all games, runs it, and closes the scorecard.
#
# The submission is auto-generated when the Swarm's `main()` returns.

# %%
if not DRY_RUN:
    import json
    import logging

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    _logger = logging.getLogger("submission")

    # 1. Import Synthesist — triggers Agent.__subclasses__() registration
    from synthesist.agent import Synthesist  # noqa: F401, I001

    # 2. Import Swarm infrastructure (framework must be on sys.path — see Cell 2)
    from agents.swarm import Swarm  # type: ignore[import-not-found]  # noqa: I001

    _SCHEME = os.environ.get("SCHEME", "https")
    _HOST = os.environ.get("HOST", "three.arcprize.org")
    _PORT = os.environ.get("PORT", "443")
    _ROOT_URL = (
        f"{_SCHEME}://{_HOST}"
        if (_SCHEME == "https" and _PORT == "443") or (_SCHEME == "http" and _PORT == "80")
        else f"{_SCHEME}://{_HOST}:{_PORT}"
    )

    # 3. Discover games
    import requests  # type: ignore[import-not-found]

    _headers = {"X-API-Key": os.getenv("ARC_API_KEY", ""), "Accept": "application/json"}
    _games: list[str] = []

    try:
        with requests.Session() as _sess:
            _sess.headers.update(_headers)
            _r = _sess.get(f"{_ROOT_URL}/api/games", timeout=30)
        if _r.status_code == 200:
            _games = [g["game_id"] for g in _r.json()]
            _logger.info(f"Discovered {len(_games)} games: {_games[:5]} …")
        else:
            _logger.error(f"Games API returned {_r.status_code}: {_r.text[:200]}")
    except Exception as _exc:
        _logger.error(f"Failed to fetch games: {_exc}")

    if not _games:
        raise RuntimeError(
            "No games discovered. Check ARC_API_KEY env var and internet access on Kaggle."
        )

    # 4. Build and run Swarm
    _tags = ["synthesist", "milestone-1", "arc-prize-2026"]
    _swarm = Swarm("synthesist", _ROOT_URL, _games, tags=_tags)

    _logger.info(f"Starting Swarm over {len(_games)} games …")
    _scorecard = _swarm.main()

    if _scorecard:
        _logger.info("--- FINAL SCORECARD ---")
        _logger.info(json.dumps(_scorecard.model_dump(), indent=2))
    else:
        _logger.warning("Swarm returned no scorecard.")

    print("Submission complete. Scorecard auto-generated by the ARC framework.")

# %% [markdown]
# ---
# **End of submission notebook.**
#
# - DRY_RUN mode: exits 0, no network, mock environment only.
# - Kaggle mode: runs the real Swarm; submission auto-generated on `swarm.main()` return.
