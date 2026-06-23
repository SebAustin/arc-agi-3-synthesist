"""Local-model advisor stub — Phase-3 placeholder.

The advisor interface exists so the brain can call it unconditionally; the
default implementation always returns None (no suggestion), making the
advisor a transparent no-op when disabled.

To activate in a future phase:
    1. Set ``Config.advisor_enabled = True``.
    2. Subclass ``LocalAdvisor`` and override ``propose``.
    3. Load model weights in ``__init__`` (lazy, first call only).

No network calls, no model loading, no side effects in this file.
"""

from __future__ import annotations

from synthesist.actions import Action
from synthesist.observation import Observation


class LocalAdvisor:
    """Interface-only stub for a local vision-language model advisor.

    The advisor is consulted after Phase B and before planning; when it
    returns a non-None ``Action`` the brain uses that suggestion directly.

    Phase-3 note: this class is intentionally a no-op.  Activating it
    requires implementing ``propose`` with a real local model.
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
