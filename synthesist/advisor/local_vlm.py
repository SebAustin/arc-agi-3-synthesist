"""Local-model advisor stub — Phase-3 placeholder (NOT wired in yet).

This is the *interface only* for a future GPU local-model advisor. The current
model-free brain does NOT consult it (per non-goal NG-04); it exists so a later
phase can add a sparing advisor behind ``Config.advisor_enabled`` without
reshaping the brain.

To activate in a future phase:
    1. Set ``Config.advisor_enabled = True``.
    2. Wire a call into ``SynthesistBrain.decide`` (e.g. between Phase B and
       planning), guarded by the flag, with a hard latency cap and a
       programmatic fallback.
    3. Subclass ``LocalAdvisor``, override ``propose``, and load weights lazily
       in ``__init__`` (Apache/MIT-licensed weights only, per the OSS rule).

No network calls, no model loading, no side effects in this file.
"""

from __future__ import annotations

from synthesist.actions import Action
from synthesist.observation import Observation


class LocalAdvisor:
    """Interface-only stub for a local vision-language model advisor.

    Phase-3 note: this class is intentionally a no-op and is NOT referenced by
    the brain in this build. When activated it is intended to be consulted
    sparingly (e.g. between Phase B and planning) and only when
    ``Config.advisor_enabled`` is True; until then ``propose`` always defers.
    """

    def propose(self, observation: Observation) -> Action | None:
        """Propose an action based on a visual understanding of the grid.

        Args:
            observation: Current environment snapshot.

        Returns:
            Suggested ``Action``, or ``None`` to defer to the exploration policy.
        """
        # Phase-3 placeholder — always defers
        return None
