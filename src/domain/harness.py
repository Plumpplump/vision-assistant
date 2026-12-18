# Author: David Li, SISHK

"""The harness contract: schema in, answer + evidence out.

A model harness is only useful if every run is explainable. This module defines
the small data schema shared by the orchestrator (:mod:`app.harness`) and the
assistant:

* :class:`HarnessSchema` — what the utterance needs (read a sign? identify a
  place? resolve "it" from memory?);
* :class:`HarnessStep` — one tool call with what it returned;
* :class:`HarnessResult` — the concise answer, its confidence and the evidence
  behind it.

The loop itself lives in the app layer because it calls OpenCV/CLIP/VLM. This
module stays pure python so the schema, memory resolution and answer policy are
unit-testable without models.
"""

from __future__ import annotations

from dataclasses import dataclass

from .memory import ConversationMemory, Referent
from .signs import SignKind, SignReading
from .intents import Intent, Request


@dataclass(frozen=True)
class Evidence:
    source: str
    label: str
    confidence: float
    detail: str = ""


@dataclass(frozen=True)
class HarnessStep:
    tool: str
    action: str
    result: str
    confidence: float = 0.0


@dataclass(frozen=True)
class HarnessSchema:
    intent: Intent
    question: str
    target: str | None = None
    reference: str | None = None
    place: str | None = None
    exit_code: str | None = None
    needs_read: bool = False
    needs_type: bool = False
    referent: Referent | None = None


@dataclass(frozen=True)
class HarnessResult:
    text: str
    confidence: float = 0.0
    evidence: tuple[Evidence, ...] = ()
    steps: tuple[HarnessStep, ...] = ()
    sign: SignReading | None = None
    place: str | None = None
    fallback: bool = False
    position: str = "ahead"


def schema_for(
    request: Request,
    text: str,
    memory: ConversationMemory | None = None,
    now: float | None = None,
) -> HarnessSchema:
    """Resolve pronouns through memory and describe what the loop must do."""
    lowered = " ".join((text or "").lower().split())
    referent = None
    target = request.target
    reference = request.reference
    if memory is not None:
        if reference:
            referent = memory.resolve(reference, now)
        elif request.intent is Intent.SIGN and target in {None, "sign"}:
            if "this" in lowered or " it " in f" {lowered} " or "that" in lowered:
                referent = memory.resolve("this", now)
        elif request.intent is Intent.PLACE:
            referent = memory.resolve(request.target or "place", now)
        if referent is not None and target in {None, "sign"}:
            target = referent.label
    needs_read = any(
        phrase in lowered
        for phrase in (
            "read",
            "what does",
            "what's written",
            "what is written",
            "say",
            "which station",
            "what station",
            "station name",
            "which exit",
            "what exit",
            "which bus",
            "what bus",
            "which platform",
            "what platform",
        )
    )
    return HarnessSchema(
        intent=request.intent,
        question=(text or "").strip(),
        target=target,
        reference=reference,
        place=request.target if request.intent is Intent.PLACE else request.place,
        exit_code=request.exit_code,
        needs_read=needs_read,
        needs_type=any(
            phrase in lowered
            for phrase in ("type", "kind", "sort", "is this", "is there")
        ),
        referent=referent,
    )


def hint_kind(schema: HarnessSchema) -> SignKind | None:
    """Turn the requested thing into a detector hint."""
    target = (schema.target or "").lower()
    place = (schema.place or "").lower()
    wanted = place if target in {"", "sign"} and place else target or place
    if not wanted:
        return None
    if "bus" in wanted:
        return SignKind.BUS_STOP
    if "entrance" in wanted:
        return SignKind.ENTRANCE
    if "exit" in wanted:
        return SignKind.EXIT
    if "direction" in wanted or "platform" in wanted:
        return SignKind.DIRECTION
    if "toilet" in wanted:
        return SignKind.TOILET
    if "station" in wanted or "mtr" in wanted:
        return SignKind.ENTRANCE
    return None
