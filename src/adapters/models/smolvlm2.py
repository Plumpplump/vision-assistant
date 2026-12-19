# Author: David Li, SISHK

"""SmolVLM2-500M vision-language adapter.

The runner does the ONNX work; this class is the ``Describer`` the rest of the
app sees. Prompt policy lives here: one short question, one short sentence
answer. The template describer remains the fallback when the bundle is absent
or generation fails.
"""

from __future__ import annotations

from .base import Capabilities, DescribeRequest, Describer, DescriberError
from .smolvlm_runner import (
    DEFAULT_QUESTION,
    SmolVlmRunner,
    bundle_available,
    clean_description,
    find_model_dir,
)

__all__ = [
    "SmolVlmDescriber",
    "bundle_available",
    "find_model_dir",
    "clean_description",
]


class SmolVlmDescriber:
    name = "smolvlm2-500m"
    capabilities = Capabilities(accepts_image=True, max_sentences=1)

    def __init__(self) -> None:
        self._runner = SmolVlmRunner()
        self._error: str | None = None
        if self._runner.model_dir is None:
            self._error = (
                "SmolVLM2 bundle is missing under src/assets/models/smolvlm2-500m "
                "(fetch with `python tools/fetch_models.py --vision`)."
            )

    @property
    def error(self) -> str | None:
        return self._error or self._runner.error

    def load(self) -> None:
        if self._error:
            raise DescriberError(self._error)
        try:
            self._runner.load()
        except Exception as exc:
            self._error = f"SmolVLM2 failed to load: {exc}"
            raise DescriberError(self._error) from exc

    def describe(self, request: DescribeRequest) -> str:
        if self._error:
            raise DescriberError(self._error)
        hint = (request.hint or "").strip()
        asked = (request.question or "").strip()
        # Preserve the caller's wording: sign prompts ("words only"), room
        # prompts ("not the people") and colour questions all matter.
        if asked:
            question = asked
        else:
            question = (
                f"What is this {hint}? Describe it briefly."
                if hint
                else DEFAULT_QUESTION
            )
        try:
            description = self._runner.describe(
                request.image, question, detail=request.detail
            )
        except Exception as exc:  # generation failures must degrade, not crash
            self._error = f"SmolVLM2 inference failed: {exc}"
            raise DescriberError(self._error) from exc
        raw = description.text.strip()
        if not raw:
            raise DescriberError("SmolVLM2 returned an empty description.")
        text = clean_description(raw)
        print(
            f"[vlm] {description.tokens} tokens, "
            f"{description.latency_ms / 1000:.2f}s, "
            f"{description.image_tokens} image tokens -> {text!r}",
            flush=True,
        )
        return text
