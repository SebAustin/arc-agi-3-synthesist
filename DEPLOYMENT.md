# Deployment Runbook — Synthesist ARC Prize 2026

## Overview

Synthesist is submitted as a Kaggle notebook. When the notebook is committed and run on the
competition infrastructure, the ARC framework auto-generates the submission artefact.
No manual file upload of a submission CSV or JSON is required.

**Milestone-1 hard deadline: publish the notebook under an OSI licence before 2026-06-30.**

---

## Pre-submission Checklist

Run every item locally before attaching datasets on Kaggle.

```
[ ] 1. Local dry-run passes (see "Verify" section below).
[ ] 2. ruff check synthesist/ exits 0.
[ ] 3. pytest tests/ exits 0 with coverage >= 80%.
[ ] 4. notebook/submission.ipynb opens cleanly in Jupyter (no import errors in dry-run mode).
[ ] 5. DRY_RUN flag in Cell 0 is set to False before committing to Kaggle.
[ ] 6. ARC_API_KEY env var is set in Kaggle notebook secrets.
[ ] 7. Internet is toggled OFF in the Kaggle notebook settings.
[ ] 8. Accelerator is set to CPU (or RTX 6000 if GPU path is activated — not for Milestone-1).
[ ] 9. Runtime limit confirmed <= 9 hours (32 400 s).
[ ] 10. Notebook is saved/committed (not just edited).
```

---

## Step-by-step Sponsor Runbook

### Step 1 — Create the Synthesist-code dataset

From the repo root on the sponsor's local machine:

```bash
cd "/path/to/arc-agi-3-agent"
mkdir -p /tmp/synthesist-code-upload
cp -r synthesist harness third_party pyproject.toml /tmp/synthesist-code-upload/
# Remove caches
find /tmp/synthesist-code-upload -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
find /tmp/synthesist-code-upload -name "*.pyc" -delete 2>/dev/null || true
# Upload via Kaggle CLI
kaggle datasets create \
    --path /tmp/synthesist-code-upload \
    --title "synthesist-code" \
    --license "MIT"
```

If the dataset already exists, version it instead:

```bash
kaggle datasets version --path /tmp/synthesist-code-upload --message "Milestone-1"
```

### Step 2 — Open a new competition notebook

1. Go to the ARC Prize 2026 competition page on Kaggle.
2. Click "New Notebook" (or "Code" → "+ New Notebook").
3. Upload or paste the contents of `notebook/submission.ipynb`.
   Alternatively use the Kaggle CLI:
   ```bash
   kaggle kernels push -p notebook/
   ```
   (requires a `kernel-metadata.json` — see note below).

### Step 3 — Attach the three datasets

In the notebook editor, click "+ Add data" and attach in this order:

| Slot | Dataset | Expected mount path |
|------|---------|---------------------|
| 1 | `arc-agi-3-wheels` (sponsor-provided) | `/kaggle/input/arc-agi-3-wheels/` |
| 2 | `arc-agi-3-environment-files` (sponsor-provided) | `/kaggle/input/arc-agi-3-environment-files/` |
| 3 | `synthesist-code` (created in Step 1) | `/kaggle/input/synthesist-code/` |

Confirm all three appear under "Data" in the right-hand panel.

### Step 4 — Select agent and configure runtime

1. In Cell 0 of the notebook, set `DRY_RUN = False`.
2. Under "Settings" → "Accelerator": choose **CPU** for Milestone-1 (or GPU/T4/RTX later).
3. Under "Settings" → "Internet": toggle **OFF** (required for competition compliance).
4. Under "Settings" → "Environment": confirm Python 3.12 if the option is available;
   otherwise accept the Kaggle default (Python 3.10+ is acceptable — the agent is
   forward-compatible).
5. Add `ARC_API_KEY` as a Kaggle Secret (Settings → Secrets) so it is available as an
   environment variable. The notebook reads it via `os.getenv("ARC_API_KEY", "")`.

### Step 5 — Commit and run (gated)

**This is the GATED step — do not execute until the checklist above is complete.**

```
[GATED — sponsor action required]
In the Kaggle notebook editor: click "Save Version" → "Save & Run All (Commit)"
Runtime target: <= 9 hours (32 400 s)
```

The Swarm will:
1. Open a scorecard via the ARC API.
2. Spawn one agent thread per game (110 private games).
3. Play each game until WIN, budget exhaustion, or global deadline.
4. Close the scorecard — this auto-generates the competition submission.

Progress is visible in the "Output" tab of the running notebook.

### Step 6 — Publish under OSI licence (Milestone-1 gated)

**Milestone-1 requires publication before 2026-06-30.**

```
[GATED — sponsor action required]
In the Kaggle notebook page: Settings → Sharing → "Public" → Save
Confirm licence: MIT (or Apache 2.0 — both qualify as OSI-approved)
```

The ARC Prize Milestone-1 rules require the notebook to be publicly visible and
licensed under an OSI-approved licence. CC-BY-4.0 covers the submission artefact
as required by the winners' terms; MIT covers the source code.

---

## Health Checks and Observability

### Notebook output during run

The framework logs to stdout in the format:

```
2026-06-23 10:00:00 | INFO | game_id - ACTION1: count 5, levels completed 1, avg fps 12.3)
```

Watch for:
- `***** MAKING SCORECARD` — confirms scorecard opened.
- `***** MAKING ALL AGENTS` — confirms agent threads started.
- `--- FINAL SCORECARD REPORT ---` — confirms run completed cleanly.

### Smoke test (local, before Kaggle submit)

```bash
cd "/path/to/arc-agi-3-agent" && source .venv/bin/activate
jupyter nbconvert --to notebook --execute \
    --ExecutePreprocessor.timeout=180 \
    notebook/submission.ipynb \
    --stdout > /tmp/nb_out.ipynb 2>/tmp/nb_err.txt
echo "exit=$?"
tail -20 /tmp/nb_err.txt
```

Expected: `exit=0`, final lines include `[DRY-RUN COMPLETE] exit 0`.

### Offline harness (deeper validation)

```bash
cd "/path/to/arc-agi-3-agent" && source .venv/bin/activate
python -m harness.offline_runner
```

Expected: `[PASS]` on both levels-completed and mean-actions-to-WIN assertions.

---

## Data / Migration Notes

- The world model is **ephemeral** — no disk persistence between Kaggle runs.
- No database migration required.
- If the wheels dataset is updated (new arcengine version), update `kaggle/requirements-offline.txt`
  and re-test the dry-run locally before committing a new Kaggle version.

---

## Feature Flags

| Flag | Location | Default | Effect |
|------|----------|---------|--------|
| `DRY_RUN` | Cell 0 of notebook | `True` | `True` = offline mock; `False` = real Swarm |
| `OPERATION_MODE` | env var | `offline` | Set by notebook Cell 3; `online` needed for Kaggle |
| `AGENTOPS_API_KEY` | env var | `""` | Empty = tracing disabled |
| `Config.seed` | `synthesist/config.py` | `42` | Controls all random choices |
| `Config.max_actions_per_level` | `synthesist/config.py` | `120` | Per-level action budget |

---

## Rollback Plan

If the committed Kaggle notebook fails mid-run:

1. The scorecard may be partially written. Check the ARC Prize dashboard for partial scores.
2. To re-run: open the failing notebook version, click "Edit", fix the issue, and commit a new version.
3. Kaggle retains all previous versions — roll back by clicking "Version history" and selecting
   a prior working version.
4. If the synthesist-code dataset was changed, re-upload the previous version:
   ```bash
   kaggle datasets version --path /tmp/synthesist-code-upload-prev --message "rollback"
   ```
5. If `DRY_RUN` was accidentally left `True` on submission, the notebook will complete quickly
   but produce no real scorecard. Fix Cell 0 and re-commit.

---

## Artefacts Produced by This Runbook

| File | Purpose |
|------|---------|
| `notebook/submission.ipynb` | The Kaggle submission notebook |
| `notebook/submission.py` | Jupytext percent-script source (edit this, regenerate .ipynb) |
| `kaggle/datasets.md` | Dataset manifest with creation instructions |
| `kaggle/requirements-offline.txt` | Pinned wheel versions for offline install |
| `DEPLOYMENT.md` | This runbook |
