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


def _sentence_from_bare_list(text: str) -> str:
    """Turn "Chair, table, window." into one complete sentence if needed."""
    stripped = (text or "").strip().rstrip(".")
    if not stripped or "," not in stripped:
        return text
    if any(
        f" {word} " in f" {stripped.lower()} "
        for word in ("is", "are", "was", "were", "see", "sees", "shows", "has", "have", "with", "contains", "there")
    ):
        return text
    items = [
        item.strip(" .")
        for item in __import__("re").split(r",|\band\b", stripped)
        if item.strip(" .")
    ]
    if len(items) < 2:
        return text
    joined = ", ".join(items[:-1]) + " and " + items[-1]
    joined = joined[:1].lower() + joined[1:]
    return f"I can see {joined}."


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
        listing = any(
            phrase in question.lower()
            for phrase in (
                "complete sentences",
                "main objects",
                "objects visible",
                "objects on",
                "what objects",
                "what are in",
                "what are these",
                "what are those",
            )
        )
        text = clean_description(
            raw,
            max_words=36 if listing else 20,
            max_sentences=2 if listing else 1,
        )
        if listing:
            text = _sentence_from_bare_list(text)
        print(
            f"[vlm] {description.tokens} tokens, "
            f"{description.latency_ms / 1000:.2f}s, "
            f"{description.image_tokens} image tokens -> {text!r}",
            flush=True,
        )
        return text
