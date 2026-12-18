# Author: David Li, SISHK

"""Deterministic stand-in for a vision-language model."""

from __future__ import annotations

from .base import Capabilities, DescribeRequest, Describer

DEFAULT_ANSWER = "I cannot describe what I see in this demo build."


class FakeDescriber:
    """Answers from the detector hint, so the UI flow is testable offline."""

    name = "fake"
    capabilities = Capabilities(accepts_image=False, max_sentences=2)

    @property
    def error(self) -> str | None:
        return None

    def load(self) -> None:
        return None

    def describe(self, request: DescribeRequest) -> str:
        hint = (request.hint or "").strip()
        if hint:
            return f"That looks like a {hint}."
        return DEFAULT_ANSWER
