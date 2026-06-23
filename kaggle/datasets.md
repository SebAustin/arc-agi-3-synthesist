# Kaggle Datasets Manifest

Three datasets must be attached to the competition notebook before running.

---

## Dataset 1 — ARC-AGI-3 Competition Wheels

**Purpose:** Offline pip install of the competition framework packages.

**Expected Kaggle path:** `/kaggle/input/arc-agi-3-wheels/`

**Required wheel files:**

| Package | Version | Wheel filename pattern |
|---------|---------|------------------------|
| arcengine | 0.9.3 | `arcengine-0.9.3-*.whl` |
| arc_agi | 0.9.9 | `arc_agi-0.9.9-*.whl` |
| numpy | 2.5.0 | `numpy-2.5.0-*.whl` |

**How to create / obtain:**

The ARC Prize sponsor provides this dataset on the competition page under
"Data" → "ARC-AGI-3 Wheels". If creating locally for testing:

```bash
pip download arcengine==0.9.3 arc-agi==0.9.9 numpy==2.5.0 \
    --no-deps --dest /tmp/arc_wheels/
# Then upload /tmp/arc_wheels/ as a new Kaggle dataset named "arc-agi-3-wheels"
```

---

## Dataset 2 — ARC-AGI-3 Environment Files

**Purpose:** Game environment JSON/binary files consumed by the ARC offline engine.

**Expected Kaggle path:** `/kaggle/input/arc-agi-3-environment-files/`

**How to obtain:**

Available on the competition page under "Data" → "ARC-AGI-3 Environment Files".
Attach it as-is; the notebook sets `ENVIRONMENTS_DIR` to point to this mount.

---

## Dataset 3 — Synthesist Code

**Purpose:** The Synthesist agent source tree, harness utilities, and the vendored
ARC-AGI-3-Agents framework — everything the notebook needs beyond the wheels.

**Expected Kaggle path:** `/kaggle/input/synthesist-code/`

**Directory layout inside the dataset:**

```
synthesist-code/
├── synthesist/          # Agent source (brain, config, perception, planner …)
├── harness/             # Offline runner + mock environment
│   └── sim/
├── third_party/
│   └── ARC-AGI-3-Agents/   # Vendored framework (agents/, main.py …)
└── pyproject.toml
```

**How to create:**

```bash
# From the repo root — pack only the code tree, no venv, no git history
cd "/path/to/arc-agi-3-agent"
zip -r /tmp/synthesist-code.zip \
    synthesist/ harness/ third_party/ pyproject.toml \
    --exclude "**/__pycache__/*" --exclude "**/*.pyc"
# Upload /tmp/synthesist-code.zip to Kaggle as dataset "synthesist-code"
```

Or use the Kaggle CLI:

```bash
kaggle datasets create \
    --path /tmp/synthesist-code-dir/ \
    --title "synthesist-code" \
    --license MIT
```

---

## Notebook — Dataset Attachment Order

In the Kaggle notebook editor, attach datasets in this order under
"+ Add data":

1. `arc-agi-3-wheels`
2. `arc-agi-3-environment-files`
3. `synthesist-code`

Verify mount paths match the constants in Cell 1 and Cell 2 of the notebook.
