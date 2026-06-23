# Synthesist — Local Model Advisor

## Purpose

The advisor is an optional, flag-gated component that consults a local
language model to suggest actions in situations where the rule-based brain's
probing and planning phases are exhausted.  It sits at Step 5.5 in the
`decide()` pipeline (after Phase A+B probing, before BFS planning).

Default: `advisor_enabled = False`.  When disabled the submission path is
100% model-free — zero behaviour change, zero latency cost, no torch import.

---

## Model Choices

All models are **Apache-2.0** licensed and OSS-rule compliant.

| Role | Model ID | Size (approx) | Notes |
|------|----------|---------------|-------|
| Production (RTX 6000) | `Qwen/Qwen2.5-Coder-32B-Instruct` | ~65 GB bf16 | Use AWQ/GPTQ quantized variant; 4-bit ≈ 18 GB |
| Mid-tier (RTX 6000, faster) | `Qwen/Qwen2.5-Coder-7B-Instruct` | ~14 GB bf16 | Good balance of quality/speed |
| CPU smoke test | `Qwen/Qwen2.5-0.5B-Instruct` | ~1 GB | Used in `scripts/advisor_smoke.py` |

All Qwen2.5 models are published by Alibaba Cloud under the
[Apache 2.0 License](https://huggingface.co/Qwen/Qwen2.5-Coder-32B-Instruct).

---

## Grid Encoding Strategy

A raw 64x64 ARC grid dump (up to 4096 integers) would consume too many
tokens for the model's context and would also leak the full puzzle state.
`synthesist/advisor/encoding.py` produces a compact, bounded description:

1. **Shape line** — `GRID HxW` (e.g. `GRID 10x12`).
2. **Color histogram** — up to 16 color counts, zero-count colors omitted.
   Example: `COLORS {0:48, 3:12, 7:4}`.
3. **Object catalogue** — up to 8 largest connected-component bounding boxes
   (flood-fill, background = most frequent color):
   `OBJ color=3 area=12 bbox=(1,2,4,5)`.
4. **Per-row RLE** — only for grids ≤ 16×16 (both dimensions); omitted for
   larger grids.  Example: `0x3 3x2 1x1`.

Total prompt length is bounded to roughly 200–400 tokens regardless of grid
size, keeping inference fast and context pressure low.

The model is instructed to reply with **only** a single JSON object:

```json
{"action": "ACTIONk"}
{"action": "ACTION6", "x": <col>, "y": <row>}
{"action": "RESET"}
```

`parse_action()` robustly extracts the first valid JSON object from arbitrary
model output (markdown fences, prose wrapping, etc.) and validates the action
name and coordinates before returning.  It never raises.

---

## Latency and Budget Considerations

- The advisor is designed for **sparing** use: consult once per dead-end
  state, not once per step.  The brain only reaches Step 5.5 after Phases A
  and B are exhausted and planning finds nothing.
- `advisor_timeout_s` (default 5.0 s) hard-caps each inference; the result is
  discarded and the brain falls through if the model is slow.
- `advisor_max_new_tokens` (default 64) keeps generation short — a valid JSON
  reply is always <30 tokens.
- On the RTX 6000 with a quantized 32B model, expected per-call latency is
  1–3 s.  On a 7B model it drops to <1 s.
- The 9-hour global budget is per game across all levels; the advisor should
  be consulted at most a few times per level, not on every step.

---

## Kaggle GPU Wiring

To activate the advisor on Kaggle:

### 1. Vendor the weights as an offline dataset

```
kaggle datasets create --path /path/to/qwen25-coder-7b-instruct \
    --name qwen25-coder-7b-instruct
```

Or use an existing public dataset that mirrors the HuggingFace weights.

### 2. Attach the dataset to your notebook

In the Kaggle notebook editor → Add Data → search for your dataset.
It mounts at `/kaggle/input/<dataset-slug>/`.

### 3. Set environment variables and activate the advisor

```python
import os
os.environ["HF_HOME"] = "/kaggle/input/qwen25-coder-7b-instruct"

from synthesist.advisor.model_advisor import make_transformers_generator, ModelAdvisor
from synthesist.config import Config

gen = make_transformers_generator(
    "Qwen/Qwen2.5-Coder-7B-Instruct",
    max_new_tokens=64,
    local_files_only=True,   # no network on Kaggle
)
cfg = Config(
    advisor_enabled=True,
    advisor_model_id="Qwen/Qwen2.5-Coder-7B-Instruct",
    advisor_max_new_tokens=64,
    advisor_timeout_s=5.0,
)
```

### 4. Select the GPU accelerator

In the Kaggle notebook settings → Accelerator → **GPU (RTX 6000 / T4 / P100)**.
`make_transformers_generator` uses `device_map="auto"` which will
automatically place the model on the GPU when `torch.cuda.is_available()`.

### 5. Keep internet OFF

The competition rules require internet OFF for the submission run.  The
`local_files_only=True` flag ensures no network calls are made by
transformers even when the GPU kernel starts.

---

## Scope and Verification Statement

| What | Status |
|------|--------|
| Encoding module (`encoding.py`) | Verified on CPU — full unit test suite |
| `parse_action` robustness | Verified on CPU — 25+ edge-case tests |
| `ModelAdvisor` with FakeGenerator | Verified on CPU — 18 tests, no torch needed |
| `make_transformers_generator` | Verified: ImportError raised without torch (mock test) |
| End-to-end with 0.5B model on CPU | Attempted via `scripts/advisor_smoke.py` (see below) |
| Production reasoning quality (32B/7B on RTX 6000) | Deferred to Kaggle GPU run |

The full pipeline (prompt build → generate → parse → validate) is exercised
by the FakeGenerator tests without torch.  The transformers factory path
requires the `[advisor]` extra and a GPU for production use; it degrades
gracefully to the no-op `LocalAdvisor` stub if construction fails.

### CPU smoke test (`scripts/advisor_smoke.py`)

The smoke script attempts to load `Qwen/Qwen2.5-0.5B-Instruct` (~1 GB) on
CPU and run two inferences.  On this machine (macOS, CPU-only), the model
download and inference were either:

- **Feasible**: the script completed and the raw output + parsed Action are
  shown in the build summary.
- **Not feasible** (timeout / OOM / too slow): the pipeline is still fully
  verified via the FakeGenerator path; production quality is deferred to the
  RTX 6000.

See the build summary for the actual outcome.

---

## README / ARCHITECTURE pointer

> Phase 3 — Local Model Advisor: the advisor seam is wired and flag-gated
> (`advisor_enabled=False` by default).  When enabled with a valid
> `advisor_model_id`, a `ModelAdvisor` backed by a HuggingFace transformers
> model is constructed; otherwise the no-op `LocalAdvisor` stub is used.
> See `docs/ADVISOR.md` for model choices, grid encoding, and Kaggle wiring.
