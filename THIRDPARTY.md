# Third-party code

## ARC-AGI-3-Agents (vendored, not committed)

The Synthesist agent integrates with the official ARC Prize agent framework.
The framework is **cloned, not committed** (it is `.gitignore`d under
`third_party/ARC-AGI-3-Agents/`) and pinned for reproducibility.

| Field | Value |
|---|---|
| Repository | https://github.com/arcprize/ARC-AGI-3-Agents |
| Pinned commit | `10213de83f01df0ef4f0149ee9f8408dcc3772fb` |
| License | MIT (see the repo's own `LICENSE`) |
| Purpose | Provides the `Agent` ABC, `Swarm`, scorecard, and `arc_agi`/`arcengine` runtime that `Synthesist` plugs into on Kaggle |

### Re-create the vendored framework

```bash
mkdir -p third_party && cd third_party
git clone https://github.com/arcprize/ARC-AGI-3-Agents.git
cd ARC-AGI-3-Agents && git checkout 10213de83f01df0ef4f0149ee9f8408dcc3772fb
```

### What Synthesist uses from it

Only the `Agent` ABC (`agents/agent.py`) and the `Swarm`/scorecard runtime.
Synthesist deliberately does **not** import the template agents
(`agents/templates/*`, which pull in langchain/openai/smolagents) or
`agents/tracing.py` (AgentOps/LangSmith) — these reach the network and are
excluded from the offline submission path. See `SECURITY.md` (M-3).

## Runtime packages (PyPI)

| Package | Version (pinned for offline install) | License |
|---|---|---|
| `numpy` | see `kaggle/requirements-offline.txt` | BSD-3-Clause |
| `arcengine` | 0.9.3 | per ARC Prize |
| `arc-agi` | 0.9.9 | per ARC Prize |
