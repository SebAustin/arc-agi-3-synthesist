"""Real model-backed advisor that uses a local language model for action proposals.

The transformers/torch imports are LAZY (inside ``make_transformers_generator``)
so importing this module does NOT require torch to be installed.  The core gate
runs without torch and the default advisor path stays untouched.

Usage
-----
Production (Kaggle RTX 6000)::

    from synthesist.advisor.model_advisor import ModelAdvisor, make_transformers_generator
    from synthesist.config import Config

    gen = make_transformers_generator(
        "Qwen/Qwen2.5-Coder-32B-Instruct",
        max_new_tokens=64,
    )
    advisor = ModelAdvisor(gen, Config(advisor_enabled=True, advisor_max_new_tokens=64))

CPU smoke (0.5B, ~1GB)::

    gen = make_transformers_generator("Qwen/Qwen2.5-0.5B-Instruct", max_new_tokens=64)
    advisor = ModelAdvisor(gen, Config(advisor_enabled=True))
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

from synthesist.actions import Action
from synthesist.advisor.encoding import build_prompt, parse_action
from synthesist.advisor.local_vlm import LocalAdvisor
from synthesist.config import Config
from synthesist.observation import Observation

logger = logging.getLogger(__name__)


class ModelAdvisor(LocalAdvisor):
    """Advisor backed by a locally-loaded language model via an injectable generator.

    The generator callable encapsulates all model/tokenizer state and is
    constructed outside this class (see ``make_transformers_generator``).
    This keeps ``ModelAdvisor`` testable with a simple lambda/function
    without any torch dependency.

    Safety contract (same as ``LocalAdvisor``):
    - ``propose`` NEVER raises.
    - Returns None on any model, timeout, or parse failure.
    - Returned action is guaranteed to be in ``obs.available``.

    Args:
        generate: Callable ``(prompt: str) -> str`` — calls the model and
                  returns raw text output.  Must be thread-safe for the
                  caller's needs (``SynthesistBrain`` is single-threaded per
                  game, so this is not enforced here).
        config:   ``Config`` instance for ``advisor_timeout_s`` and
                  ``advisor_max_new_tokens``.  Only ``advisor_timeout_s`` is
                  used at the advisor level; ``advisor_max_new_tokens`` is
                  passed to the generator factory.
    """

    def __init__(
        self,
        generate: Callable[[str], str],
        config: Config,
    ) -> None:
        self._generate = generate
        self._timeout_s = config.advisor_timeout_s

    def propose(self, observation: Observation) -> Action | None:
        """Propose an action from the model's output.

        Builds a compact prompt from the observation, calls the generator
        with a latency guard, and parses the model's reply.

        Args:
            observation: Current environment snapshot.

        Returns:
            A validated ``Action`` in ``obs.available``, or None to defer.
        """
        try:
            prompt = build_prompt(observation)
            t0 = time.monotonic()
            text = self._generate(prompt)
            elapsed = time.monotonic() - t0
            if elapsed > self._timeout_s:
                logger.warning(
                    "Advisor inference took %.2fs > timeout %.2fs; discarding result",
                    elapsed,
                    self._timeout_s,
                )
                return None
            action = parse_action(text, observation.available)
            if action is not None:
                logger.debug("Advisor proposed: %s (inference %.2fs)", action.name, elapsed)
            else:
                logger.debug("Advisor parse failed; raw text: %r", text[:200])
            return action
        except Exception:  # noqa: BLE001
            logger.warning("ModelAdvisor.propose raised unexpectedly", exc_info=True)
            return None


def make_transformers_generator(
    model_id: str,
    *,
    max_new_tokens: int = 64,
    device_map: str = "auto",
    local_files_only: bool = False,
) -> Callable[[str], str]:
    """Build a generator callable backed by a HuggingFace transformers model.

    All torch/transformers imports happen INSIDE this function so that the
    rest of ``synthesist`` (including all tests) never require them.

    The model and tokenizer are loaded ONCE when this function is first called
    (closure captures the result) and reused on every subsequent call.

    Offline path (Kaggle)
    ---------------------
    On Kaggle, the model weights are vendored as an offline dataset and the
    environment has no internet access.  Set ``local_files_only=True`` and
    point ``HF_HOME`` / ``TRANSFORMERS_CACHE`` to the mounted dataset path
    before calling this function::

        import os
        os.environ["HF_HOME"] = "/kaggle/input/qwen25-coder-32b-instruct"
        gen = make_transformers_generator(
            "Qwen/Qwen2.5-Coder-32B-Instruct",
            local_files_only=True,
        )

    Supported model IDs (Apache-2.0 license, OSS-rule compliant)
    -------------------------------------------------------------
    - ``Qwen/Qwen2.5-Coder-32B-Instruct`` — production (RTX 6000, quantized)
    - ``Qwen/Qwen2.5-Coder-7B-Instruct``  — mid-tier (RTX 6000, faster)
    - ``Qwen/Qwen2.5-0.5B-Instruct``      — CPU smoke test (~1 GB)

    Args:
        model_id:         HuggingFace model identifier or local path.
        max_new_tokens:   Maximum tokens to generate per call (default 64).
        device_map:       Passed to ``from_pretrained``; "auto" uses GPU if
                          available, CPU otherwise.
        local_files_only: If True, skip all network access (Kaggle offline).

    Returns:
        A ``Callable[[str], str]`` that accepts a prompt and returns the
        model's text output (decoded, with the prompt stripped).

    Raises:
        ImportError: If ``transformers`` or ``torch`` are not installed.
                     Install via: ``pip install synthesist[advisor]``.
    """
    # Lazy imports — guarded so the module is importable without torch
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "The [advisor] optional dependencies are required for make_transformers_generator. "
            "Install with: pip install synthesist[advisor]"
        ) from exc

    logger.info("Loading model %r (device_map=%r) …", model_id, device_map)
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=True,
        local_files_only=local_files_only,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.float32,  # CPU-safe; GPU run uses bfloat16 or quantized
        device_map=device_map,
        trust_remote_code=True,
        local_files_only=local_files_only,
    )
    model.eval()  # type: ignore[no-untyped-call]
    logger.info("Model %r loaded.", model_id)

    def _generate(prompt: str) -> str:
        """Tokenize, generate, and decode a single prompt."""
        inputs = tokenizer(prompt, return_tensors="pt")
        input_ids = inputs["input_ids"].to(model.device)
        with torch.no_grad():
            output_ids = model.generate(  # type: ignore[misc]
                input_ids,
                max_new_tokens=max_new_tokens,
                do_sample=False,  # greedy — deterministic
                pad_token_id=tokenizer.eos_token_id,
            )
        # Strip the prompt tokens; decode only new tokens
        new_tokens = output_ids[0][input_ids.shape[-1] :]
        return str(tokenizer.decode(new_tokens, skip_special_tokens=True))

    return _generate
