# Author: David Li, SISHK

"""Bounded model harness for sign and place questions.

The loop is deliberately small and inspectable:

1. **schema** — :func:`domain.harness.schema_for` says what the utterance needs;
2. **plan** — a sign/place question gets a fixed tool order:
   OpenCV sign shapes -> MobileCLIP2 confirmation -> VLM reading;
3. **act/observe** — every tool call is recorded as a :class:`HarnessStep`
   with its result and confidence;
4. **stop** — as soon as the evidence supports a concise answer, or after the
   plan is exhausted, return the answer and its provenance.

Each model is wrapped, so a missing bundle or a crash degrades to the next
tool instead of breaking the assistant. The harness freezes perception while
it runs (the assistant owns that flag), because CLIP and the VLM compete for
the same CPU as the detector.
"""

from __future__ import annotations

import traceback
from typing import Sequence

import numpy as np

from adapters.detection.signs import SignCandidate, SignDetector, crop_sign
from adapters.models.base import DescribeRequest, Describer, DescriberError
from adapters.models.clip import ClipSearch
from domain.distance import pan_of, position_word
from domain.harness import (
    Evidence,
    HarnessResult,
    HarnessSchema,
    HarnessStep,
    hint_kind,
)
from domain.intents import Intent
from domain.lexicon import SIGN_PROMPTS
from domain.ocr import join_text, readable_lines
from domain.signs import (
    SignKind,
    SignReading,
    answer_no_sign,
    answer_place,
    answer_sign,
    parse_sign_text,
    read_prompt,
)
from domain.types import Box

# Text on a sign is small. The VLM's default 128 px budget cannot resolve it,
# so sign crops use a larger budget. This costs image tokens on purpose.
SIGN_IMAGE_SIZE = 224
MAX_CANDIDATES = 3
CLIP_SIGN_MARGIN = 0.02
READ_KINDS = frozenset(
    {
        SignKind.EXIT,
        SignKind.ENTRANCE,
        SignKind.DIRECTION,
        SignKind.BUS_STOP,
        SignKind.STREET,
        SignKind.SHOP,
        SignKind.TOILET,
    }
)

# Heuristics for these classes are easy to trigger in an ordinary room (a
# yellow bin, a dark door, a poster). Require MobileCLIP2 support or a positive
# VLM field before speaking them as fact.
WEAK_KINDS = frozenset(
    {
        SignKind.BUS_STOP,
        SignKind.ENTRANCE,
        SignKind.DIRECTION,
        SignKind.STREET,
        SignKind.SHOP,
        SignKind.TOILET,
    }
)


class ModelHarness:
    def __init__(
        self,
        clip: ClipSearch | None = None,
        describer: Describer | None = None,
        signs: SignDetector | None = None,
        clip_threshold: float = 0.22,
        text_reader=None,
    ) -> None:
        self.clip = clip
        self.describer = describer
        self.signs = signs or SignDetector()
        self.clip_threshold = clip_threshold
        self.text_reader = text_reader
        self._sign_embeddings: dict[str, np.ndarray] | None = None
        self._clip_error = False

    # -------------------------------------------------------------------- api

    def run(
        self,
        schema: HarnessSchema,
        image: np.ndarray | None,
    ) -> HarnessResult:
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            return HarnessResult(
                text="I don't have a picture right now.", fallback=True
            )
        if schema.intent is Intent.SIGN:
            return self._run_sign(schema, image)
        if schema.intent is Intent.PLACE:
            return self._run_place(schema, image)
        return HarnessResult(text="", fallback=True)

    # ------------------------------------------------------------------- sign

    def _run_sign(self, schema: HarnessSchema, image: np.ndarray) -> HarnessResult:
        steps: list[HarnessStep] = []
        hint = hint_kind(schema)
        candidates = self._detect(image, hint, steps)
        reading, evidence, position, box = self._choose(
            image, candidates, hint, steps
        )
        if reading is None:
            text = answer_no_sign(schema.target or "sign")
            return HarnessResult(
                text=text,
                confidence=0.2,
                evidence=tuple(evidence),
                steps=tuple(steps),
                fallback=True,
            )

        if self._wants_reading(schema, reading):
            reading, extra = self._read(image, reading, hint, steps, box, schema)
            evidence.extend(extra)

        if not reading.found or not self._clip_supports(reading):
            text = answer_no_sign(schema.target or "sign")
            return HarnessResult(
                text=text,
                confidence=0.2,
                evidence=tuple(evidence),
                steps=tuple(steps),
                sign=reading,
                fallback=True,
            )

        text = answer_sign(
            reading,
            schema.question,
            position,
            schema.exit_code,
        )
        return HarnessResult(
            text=text,
            confidence=reading.confidence,
            evidence=tuple(evidence),
            steps=tuple(steps),
            sign=reading,
            position=position,
        )

    # ------------------------------------------------------------------ place

    def _run_place(self, schema: HarnessSchema, image: np.ndarray) -> HarnessResult:
        steps: list[HarnessStep] = []
        hint = hint_kind(schema)
        wanted = schema.place or schema.target or "place"
        candidates = self._detect(image, hint, steps)
        reading, evidence, position, box = self._choose(
            image, candidates, hint, steps
        )
        if reading is None:
            text = answer_no_sign(wanted)
            return HarnessResult(
                text=text,
                confidence=0.2,
                evidence=tuple(evidence),
                steps=tuple(steps),
                place=wanted,
                fallback=True,
            )

        if self._wants_reading(schema, reading):
            reading, extra = self._read(image, reading, hint, steps, box, schema)
            evidence.extend(extra)

        if not reading.found or not self._clip_supports(reading):
            text = answer_no_sign(wanted)
            return HarnessResult(
                text=text,
                confidence=0.2,
                evidence=tuple(evidence),
                steps=tuple(steps),
                sign=reading,
                place=wanted,
                fallback=True,
            )

        text = answer_place(wanted, reading, schema.question, position)
        return HarnessResult(
            text=text,
            confidence=reading.confidence,
            evidence=tuple(evidence),
            steps=tuple(steps),
            sign=reading,
            place=wanted,
            position=position,
        )

    # ------------------------------------------------------------------- loop

    def _detect(
        self,
        image: np.ndarray,
        hint: SignKind | None,
        steps: list[HarnessStep],
    ) -> list[SignCandidate]:
        try:
            candidates = self.signs.detect(image, hint) if self.signs else []
        except Exception:
            traceback.print_exc()
            candidates = []
        best = candidates[0] if candidates else None
        steps.append(
            HarnessStep(
                tool="signs",
                action="detect",
                result=(
                    f"{len(candidates)} candidate(s)"
                    + (f", best {best.kind.value} {best.confidence:.2f}" if best else "")
                ),
                confidence=best.confidence if best else 0.0,
            )
        )
        return candidates

    def _choose(
        self,
        image: np.ndarray,
        candidates: Sequence[SignCandidate],
        hint: SignKind | None,
        steps: list[HarnessStep],
    ) -> tuple[SignReading | None, list[Evidence], str, Box | None]:
        width = image.shape[1]
        best: tuple[float, SignReading, list[Evidence], str, Box] | None = None
        pool: list[SignCandidate] = []
        if hint is not None:
            for candidate in candidates:
                if candidate.kind is hint:
                    pool.append(candidate)
                    break
        for candidate in candidates:
            if candidate in pool:
                continue
            pool.append(candidate)
            if len(pool) >= MAX_CANDIDATES:
                break

        for candidate in pool[:MAX_CANDIDATES]:
            crop = crop_sign(image, candidate.box)
            scores = self._sign_scores(crop, steps)
            kind = candidate.kind
            own = scores.get(kind.value, 0.0)
            if scores and kind not in {SignKind.EXIT, SignKind.BUS_STOP}:
                top_key, top_score = next(iter(scores.items()))
                if (
                    top_key != kind.value
                    and top_score >= self.clip_threshold
                    and top_score > own + CLIP_SIGN_MARGIN
                ):
                    kind = _kind(top_key, kind)
            confidence = 0.5 * candidate.confidence + 0.5 * scores.get(
                kind.value, 0.0
            )
            if hint is not None and kind is hint:
                confidence += 0.06
            position = position_word(pan_of(candidate.box, width))
            evidence = [
                Evidence(
                    "signs",
                    candidate.kind.value,
                    candidate.confidence,
                    candidate.reason,
                )
            ]
            if scores:
                key, score = next(iter(scores.items()))
                evidence.append(Evidence("clip", key, score, "crop"))
            reading = SignReading(
                kind=kind,
                confidence=min(0.98, confidence),
                has_pole=(
                    kind is SignKind.BUS_STOP
                    and candidate.kind is SignKind.BUS_STOP
                ),
                clip_support=(
                    scores.get(kind.value) if scores else None
                ),
            )
            if best is None or confidence > best[0]:
                best = (confidence, reading, evidence, position, candidate.box)

        if best is not None:
            return best[1], best[2], best[3], best[4]

        # No shape candidate: ask CLIP about the whole frame once. This catches
        # a sign whose colours are unusual (a white bus stop, a shop board).
        scores = self._sign_scores(image, steps)
        if scores:
            key, score = next(iter(scores.items()))
            if score >= self.clip_threshold:
                kind = _kind(key, None)
                reading = SignReading(
                    kind=kind, confidence=score, clip_support=score
                )
                evidence = [Evidence("clip", key, score, "full frame")]
                return reading, evidence, "ahead", None
        return None, [], "ahead", None

    def _wants_reading(self, schema: HarnessSchema, reading: SignReading) -> bool:
        if schema.needs_type and not schema.needs_read and reading.kind is not SignKind.EXIT:
            # "what type of sign is this?" / "is this a bus stop?" is answered
            # by the shape + CLIP evidence; do not pay for an OCR/VLM pass.
            return False
        if schema.needs_read or reading.kind in READ_KINDS:
            if self.text_reader is not None and self.text_reader.available():
                return True
            if self.describer is None or self.describer.name == "fake":
                return False
            if getattr(self.describer, "error", None):
                return False
            return True
        return False

    def _clip_supports(self, reading: SignReading) -> bool:
        """Reject a weak heuristic candidate in an ordinary room.

        A yellow bin can look like a bus pole to HSV; MobileCLIP2 normally
        gives it 0.09 while a real bus sign gives 0.37. If CLIP is unavailable,
        keep the heuristic (offline demo), but when it is available require
        threshold support for the weak classes unless the VLM supplied a
        concrete field (route, station, direction, platform).
        """
        if reading.kind not in WEAK_KINDS:
            return True
        if reading.clip_support is None:
            return True
        if reading.clip_support >= self.clip_threshold:
            return True
        return any(
            (
                reading.route,
                reading.station,
                reading.direction,
                reading.platform,
                reading.destination,
            )
        )

    def _read(
        self,
        image: np.ndarray,
        reading: SignReading,
        hint: SignKind | None,
        steps: list[HarnessStep],
        box: Box | None,
        schema: HarnessSchema | None = None,
    ) -> tuple[SignReading, list[Evidence]]:
        """OCR first on the sign crop, then the VLM only if fields are missing."""
        crop = crop_sign(image, box) if box is not None else image
        known = reading.kind is not SignKind.UNKNOWN
        evidence: list[Evidence] = []
        if self.text_reader is not None and self.text_reader.available():
            try:
                lines = self.text_reader.read(crop)
            except Exception:
                traceback.print_exc()
                lines = []
            filtered = readable_lines(lines, min_confidence=0.45, max_lines=8)
            joined = join_text(lines)
            if joined:
                merged = self._merge_ocr(reading, joined, hint)
                steps.append(
                    HarnessStep(
                        "ocr",
                        "read",
                        f"{merged.kind.value}: {merged.text[:60]!r}",
                        merged.confidence,
                    )
                )
                evidence.append(
                    Evidence("ocr", merged.kind.value, merged.confidence, joined[:80])
                )
                if self._ocr_complete(merged, schema):
                    return merged, evidence
                reading = merged

        if self.describer is None or self.describer.name == "fake":
            return reading, evidence
        if getattr(self.describer, "error", None):
            return reading, evidence
        known = reading.kind is not SignKind.UNKNOWN
        prompt = read_prompt(reading.kind if known else hint)
        try:
            raw = self.describer.describe(
                DescribeRequest(
                    image=crop,
                    question=prompt,
                    hint=reading.kind.value if known else None,
                    detail=SIGN_IMAGE_SIZE,
                )
            )
        except DescriberError as exc:
            steps.append(
                HarnessStep("vlm", "read", f"unavailable: {exc}", 0.0)
            )
            return reading, evidence
        except Exception:
            traceback.print_exc()
            steps.append(HarnessStep("vlm", "read", "failed", 0.0))
            return reading, evidence

        parsed = parse_sign_text(
            raw,
            hint=reading.kind if reading.kind is not SignKind.UNKNOWN else hint,
        )
        steps.append(
            HarnessStep(
                "vlm",
                "read",
                f"{parsed.kind.value}: {parsed.text[:60]!r}",
                parsed.confidence,
            )
        )
        if not parsed.visible:
            # The VLM explicitly could not see/read a sign. Do not let the
            # shape heuristic turn that into a confident "Yes, bus stop".
            return SignReading(
                kind=SignKind.UNKNOWN,
                text=parsed.text,
                visible=False,
                confidence=0.1,
                clip_support=reading.clip_support,
            ), [Evidence("vlm", "negative", 0.1, parsed.text[:80])]
        kind = reading.kind
        if kind is SignKind.UNKNOWN or kind is SignKind.DIRECTION:
            if parsed.kind is not SignKind.UNKNOWN:
                kind = parsed.kind
        elif (
            parsed.kind in {SignKind.EXIT, SignKind.ENTRANCE, SignKind.BUS_STOP}
            and parsed.kind is not kind
            and (parsed.exit_code or parsed.station or parsed.route)
        ):
            # A concrete VLM field beats a weak shape hint from another class.
            kind = parsed.kind
        merged = SignReading(
            kind=kind,
            text=parsed.text or reading.text,
            exit_code=parsed.exit_code or reading.exit_code,
            destination=parsed.destination or reading.destination,
            direction=parsed.direction or reading.direction,
            station=parsed.station or reading.station,
            platform=parsed.platform or reading.platform,
            route=parsed.route or reading.route,
            has_pole=reading.has_pole,
            visible=True,
            clip_support=reading.clip_support,
            confidence=max(reading.confidence, parsed.confidence),
        )
        evidence.append(
            Evidence("vlm", parsed.kind.value, parsed.confidence, parsed.text[:80])
        )
        return merged, evidence

    @staticmethod
    def _merge_ocr(
        reading: SignReading, text: str, hint: SignKind | None
    ) -> SignReading:
        parsed = parse_sign_text(
            text,
            hint=reading.kind if reading.kind is not SignKind.UNKNOWN else hint,
        )
        kind = reading.kind
        if kind is SignKind.UNKNOWN:
            kind = parsed.kind
        elif (
            parsed.kind in {SignKind.EXIT, SignKind.ENTRANCE, SignKind.BUS_STOP}
            and parsed.kind is not kind
            and (parsed.exit_code or parsed.station or parsed.route)
        ):
            kind = parsed.kind
        return SignReading(
            kind=kind,
            # Prefer the English half when OCR returned bilingual lines.
            text=parsed.text or text,
            exit_code=parsed.exit_code or reading.exit_code,
            destination=parsed.destination or reading.destination,
            direction=parsed.direction or reading.direction,
            station=parsed.station or reading.station,
            platform=parsed.platform or reading.platform,
            route=parsed.route or reading.route,
            has_pole=reading.has_pole,
            visible=parsed.visible,
            clip_support=reading.clip_support,
            confidence=max(reading.confidence, parsed.confidence),
        )

    @staticmethod
    def _ocr_complete(
        reading: SignReading, schema: HarnessSchema | None
    ) -> bool:
        """Whether the OCR text already contains what the question needs."""
        text = (reading.text or "").lower()
        if reading.kind is SignKind.EXIT:
            return bool(reading.exit_code)
        if reading.kind is SignKind.BUS_STOP:
            return bool(
                reading.route or "bus" in text or "stop" in text
            )
        if reading.kind is SignKind.DIRECTION:
            return bool(
                reading.direction
                or reading.platform
                or reading.station
                or any(
                    word in text
                    for word in ("train", "platform", "towards", "exit")
                )
            )
        if reading.kind is SignKind.ENTRANCE:
            return bool(
                reading.station
                or "station" in text
                or "mtr" in text
            )
        if reading.kind is SignKind.STREET:
            return bool(text)
        # Generic read: enough when OCR returned a meaningful phrase.
        if schema is not None and schema.needs_read:
            return len(text.split()) >= 1 and len(text) >= 2
        return False

    # ------------------------------------------------------------------ clip

    def _sign_scores(
        self,
        image: np.ndarray,
        steps: list[HarnessStep],
    ) -> dict[str, float]:
        if self.clip is None or self._clip_error:
            return {}
        try:
            if not self.clip.available():
                return {}
            embeddings = self._embeddings()
            scores = dict(self.clip.classify(image, embeddings))
        except Exception:
            traceback.print_exc()
            self._clip_error = True
            return {}
        if not scores:
            return {}
        ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        steps.append(
            HarnessStep(
                "clip",
                "classify",
                ", ".join(f"{key} {value:.2f}" for key, value in ordered[:3]),
                ordered[0][1],
            )
        )
        return dict(ordered)

    def _embeddings(self) -> dict[str, np.ndarray]:
        if self._sign_embeddings is None:
            assert self.clip is not None
            self._sign_embeddings = self.clip.embed_concepts(SIGN_PROMPTS)
        return self._sign_embeddings


def _kind(key: str, fallback: SignKind | None) -> SignKind:
    try:
        return SignKind(key)
    except ValueError:
        return fallback or SignKind.UNKNOWN
