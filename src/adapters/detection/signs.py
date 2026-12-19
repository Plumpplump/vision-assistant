# Author: David Li, SISHK

"""Fast, deterministic sign candidates from colour and shape.

YOLO has no "MTR sign" class, and the VLM is too slow to scan a whole frame
for a small sign. Hong Kong signage is visually consistent, so a few HSV masks
narrow the search before MobileCLIP2 and the VLM see one crop:

* MTR exit signs: saturated green panel with a white glyph;
* MTR entrances: a white name panel carrying the red MTR logo;
* direction signs: a wide dark overhead panel with white text/arrow;
* bus stops: a tall, narrow yellow (KMB) or blue sign on a pole.

These are candidates, not verdicts. The harness blends them with CLIP and the
VLM reading; a missed candidate falls back to the whole frame.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from domain.signs import SignKind
from domain.types import Box

MIN_AREA = 0.0012
MAX_CANDIDATES = 8
PRIORITY = {
    SignKind.EXIT: 4,
    SignKind.BUS_STOP: 3,
    SignKind.ENTRANCE: 3,
    SignKind.DIRECTION: 2,
    SignKind.STREET: 1,
    SignKind.SHOP: 1,
    SignKind.TOILET: 1,
    SignKind.UNKNOWN: 0,
}


@dataclass(frozen=True)
class SignCandidate:
    kind: SignKind
    box: Box
    confidence: float
    reason: str


class SignDetector:
    """Stateless wrapper so the harness can be given a stub in tests."""

    name = "signs"
    error = None

    def detect(
        self, image: np.ndarray, hint: SignKind | None = None
    ) -> list[SignCandidate]:
        return detect_signs(image, hint)


def detect_signs(
    image: np.ndarray | None, hint: SignKind | None = None
) -> list[SignCandidate]:
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        return []
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim != 3 or image.shape[2] < 3:
        return []
    height, width = image.shape[:2]
    if height < 32 or width < 32:
        return []

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    kernel = np.ones((3, 3), np.uint8)

    masks = {
        "green": cv2.inRange(hsv, (35, 70, 50), (95, 255, 255)),
        "red": cv2.inRange(hsv, (0, 110, 70), (10, 255, 255))
        | cv2.inRange(hsv, (170, 110, 70), (180, 255, 255)),
        "white": cv2.inRange(hsv, (0, 0, 145), (180, 55, 255)),
        "dark": cv2.inRange(hsv, (0, 0, 0), (180, 115, 95)),
        "yellow": cv2.inRange(hsv, (18, 90, 100), (38, 255, 255)),
        "blue": cv2.inRange(hsv, (95, 80, 60), (130, 255, 255)),
    }
    for name in ("green", "red", "white", "dark", "yellow", "blue"):
        mask = masks[name]
        masks[name] = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        masks[name] = cv2.morphologyEx(masks[name], cv2.MORPH_CLOSE, kernel)

    candidates: list[SignCandidate] = []
    candidates += _green_exits(masks, width, height)
    candidates += _red_entrances(masks, width, height)
    candidates += _dark_directions(masks, width, height)
    candidates += _bus_poles(masks, width, height)
    if not candidates:
        return []

    candidates = _expand_exit_boxes(candidates, masks, width, height)
    candidates = _merge_bus_panels(candidates, width)
    merged = _dedupe(candidates)
    # Do not reorder by hint: a false bus-pole candidate in a station photo
    # must not push the real EXIT sign out of the harness's top-3 crop budget.
    # The harness applies the hint as a small confidence boost instead.
    merged.sort(
        key=lambda item: (PRIORITY[item.kind], item.confidence), reverse=True
    )
    return merged[:MAX_CANDIDATES]


def crop_sign(image: np.ndarray, box: Box, pad: float = 0.10) -> np.ndarray:
    """Crop a candidate with a little context for the VLM."""
    height, width = image.shape[:2]
    pad_x = max(2.0, box.width * pad)
    pad_y = max(2.0, box.height * pad)
    x1 = max(0, int(box.x1 - pad_x))
    y1 = max(0, int(box.y1 - pad_y))
    x2 = min(width, int(box.x2 + pad_x))
    y2 = min(height, int(box.y2 + pad_y))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return image
    crop = image[y1:y2, x1:x2].copy()
    # VLM image processors need enough pixels; a tiny candidate crop would
    # otherwise be upscaled poorly or fail before the model sees it.
    if crop.shape[0] < 32 or crop.shape[1] < 32:
        crop = cv2.resize(
            crop, (max(32, crop.shape[1]), max(32, crop.shape[0])),
            interpolation=cv2.INTER_CUBIC,
        )
    return crop


# ----------------------------------------------------------------- detection


def _green_exits(
    masks: dict[str, np.ndarray], width: int, height: int
) -> list[SignCandidate]:
    frame = float(width * height)
    found: list[SignCandidate] = []
    for contour, box, area in _rectangles(masks["green"], width, height, min_area=0.0012):
        aspect = box.width / max(1.0, box.height)
        if not 0.35 <= aspect <= 3.5:
            continue
        fill = area / max(1.0, box.width * box.height)
        if fill < 0.45:
            continue
        white = _fraction(masks["white"], box)
        if white < 0.04:
            continue
        confidence = min(0.96, 0.60 + min(0.22, area / frame * 2.0) + min(0.12, white))
        found.append(
            SignCandidate(SignKind.EXIT, box, confidence, f"green panel, white {white:.2f}")
        )
    return found


def _red_entrances(
    masks: dict[str, np.ndarray], width: int, height: int
) -> list[SignCandidate]:
    found: list[SignCandidate] = []
    for _contour, box, area in _rectangles(masks["white"], width, height, min_area=0.006):
        aspect = box.width / max(1.0, box.height)
        if not 0.7 <= aspect <= 7.0:
            continue
        fill = area / max(1.0, box.width * box.height)
        if fill < 0.40:
            continue
        red = _fraction(masks["red"], box)
        if not 0.0003 <= red <= 0.04:
            continue
        confidence = min(0.90, 0.52 + min(0.22, red * 6.0) + min(0.12, area / (width * height) * 0.6))
        found.append(
            SignCandidate(
                SignKind.ENTRANCE, box, confidence, f"white panel, red logo {red:.3f}"
            )
        )
    return found


def _dark_directions(
    masks: dict[str, np.ndarray], width: int, height: int
) -> list[SignCandidate]:
    frame = float(width * height)
    found: list[SignCandidate] = []
    for _contour, box, area in _rectangles(masks["dark"], width, height, min_area=0.010):
        aspect = box.width / max(1.0, box.height)
        if not 1.1 <= aspect <= 9.0:
            continue
        fill = area / max(1.0, box.width * box.height)
        if fill < 0.45:
            continue
        white = _fraction(masks["white"], box)
        if white < 0.015:
            continue
        confidence = min(0.92, 0.54 + min(0.25, area / frame) + min(0.12, white))
        found.append(
            SignCandidate(
                SignKind.DIRECTION, box, confidence, f"dark panel, white {white:.2f}"
            )
        )
    return found


def _bus_poles(
    masks: dict[str, np.ndarray], width: int, height: int
) -> list[SignCandidate]:
    found: list[SignCandidate] = []
    for colour in ("yellow", "blue"):
        mask = masks[colour]
        # A bus sign is a stack of small panels on one pole; join the panels
        # horizontally before projecting, or each panel becomes a separate
        # "pole" and never reaches the height test.
        joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 11), np.uint8))
        columns = (joined > 0).sum(axis=0)
        threshold = max(3, int(0.08 * height))
        active = np.where(columns >= threshold)[0]
        if active.size == 0:
            continue
        groups = np.split(active, np.where(np.diff(active) > 4)[0] + 1)
        for group in groups:
            if group.size == 0:
                continue
            x1, x2 = int(group[0]), int(group[-1]) + 1
            pole_width = x2 - x1
            if pole_width < max(4, 0.008 * width) or pole_width > 0.35 * width:
                continue
            rows = np.where((joined[:, x1:x2] > 0).any(axis=1))[0]
            if rows.size == 0:
                continue
            y1, y2 = int(rows[0]), int(rows[-1]) + 1
            pole_height = y2 - y1
            if pole_height < 0.12 * height:
                continue
            if pole_height / max(1.0, pole_width) < 1.6:
                continue
            confidence = min(0.70, 0.55 + min(0.15, pole_height / height))
            found.append(
                SignCandidate(
                    SignKind.BUS_STOP,
                    Box(float(x1), float(y1), float(x2), float(y2)),
                    confidence,
                    f"{colour} sign pole {pole_width}x{pole_height}",
                )
            )
    return found


# ------------------------------------------------------------------- helpers


def _rectangles(
    mask: np.ndarray,
    width: int,
    height: int,
    min_area: float,
) -> list[tuple[object, Box, float]]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found: list[tuple[object, Box, float]] = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area * width * height:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if w < 4 or h < 4:
            continue
        found.append(
            (
                contour,
                Box(float(x), float(y), float(x + w), float(y + h)),
                area,
            )
        )
    return found


def _fraction(mask: np.ndarray, box: Box) -> float:
    height, width = mask.shape[:2]
    x1 = max(0, int(box.x1))
    y1 = max(0, int(box.y1))
    x2 = min(width, int(box.x2))
    y2 = min(height, int(box.y2))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    region = mask[y1:y2, x1:x2]
    return float(cv2.countNonZero(region)) / float(region.size)


def _contains(box: Box, x: float, y: float) -> bool:
    return box.x1 <= x <= box.x2 and box.y1 <= y <= box.y2


def _expand_exit_boxes(
    candidates: list[SignCandidate],
    masks: dict[str, np.ndarray],
    width: int,
    height: int,
) -> list[SignCandidate]:
    """Grow a green EXIT icon to the dark name panel around it.

    The icon itself is small; the destination ("First Street") is on the black
    panel beside it. Cropping only the icon makes the VLM read nothing.
    """
    panels = [
        box
        for _contour, box, _area in _rectangles(
            masks["dark"], width, height, min_area=0.008
        )
        if 1.05 <= box.width / max(1.0, box.height) <= 10.0
    ]
    expanded: list[SignCandidate] = []
    for candidate in candidates:
        if candidate.kind is not SignKind.EXIT:
            expanded.append(candidate)
            continue
        centre_x = candidate.box.center_x
        centre_y = candidate.box.center_y
        containing = [
            box
            for box in panels
            if _contains(box, centre_x, centre_y)
            and box.width * box.height >= candidate.box.width * candidate.box.height
        ]
        if not containing:
            expanded.append(candidate)
            continue
        panel = min(containing, key=lambda box: box.width * box.height)
        expanded.append(
            SignCandidate(
                candidate.kind,
                panel,
                candidate.confidence,
                candidate.reason + ", expanded to panel",
            )
        )
    return expanded


def _merge_bus_panels(
    candidates: list[SignCandidate], width: int
) -> list[SignCandidate]:
    """Join nearby bus-panel fragments that belong to one sign pole."""
    buses = [item for item in candidates if item.kind is SignKind.BUS_STOP]
    others = [item for item in candidates if item.kind is not SignKind.BUS_STOP]
    merged: list[SignCandidate] = []
    for candidate in buses:
        for index, other in enumerate(merged):
            gap = max(other.box.x1, candidate.box.x1) - min(other.box.x2, candidate.box.x2)
            vertical = min(other.box.y2, candidate.box.y2) - max(
                other.box.y1, candidate.box.y1
            )
            if gap <= 0.02 * width and vertical > 0:
                union = Box(
                    min(other.box.x1, candidate.box.x1),
                    min(other.box.y1, candidate.box.y1),
                    max(other.box.x2, candidate.box.x2),
                    max(other.box.y2, candidate.box.y2),
                )
                merged[index] = SignCandidate(
                    SignKind.BUS_STOP,
                    union,
                    max(other.confidence, candidate.confidence),
                    other.reason,
                )
                break
        else:
            merged.append(candidate)
    return others + merged


def _overlap(first: Box, second: Box) -> float:
    """Intersection divided by the smaller box's area."""
    x1 = max(first.x1, second.x1)
    y1 = max(first.y1, second.y1)
    x2 = min(first.x2, second.x2)
    y2 = min(first.y2, second.y2)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    intersection = (x2 - x1) * (y2 - y1)
    smaller = min(first.width * first.height, second.width * second.height)
    return intersection / smaller if smaller > 0 else 0.0


def _dedupe(candidates: list[SignCandidate]) -> list[SignCandidate]:
    """Prefer the more specific sign when two panels overlap.

    A green EXIT icon sits inside a dark direction panel in a real exit sign;
    reporting both would let the generic dark panel win on area. A tiny false
    candidate inside a large, unrelated panel must not suppress it either.
    """
    generic = SignKind.DIRECTION
    ordered = sorted(
        candidates,
        key=lambda item: (PRIORITY[item.kind], item.confidence),
        reverse=True,
    )
    kept: list[SignCandidate] = []
    for candidate in ordered:
        area = candidate.box.width * candidate.box.height
        suppressed = False
        replaced: list[SignCandidate] = []
        for other in kept:
            ratio = _overlap(candidate.box, other.box)
            if ratio < 0.45:
                continue
            other_area = other.box.width * other.box.height
            similar = (
                min(area, other_area) / max(area, other_area) >= 0.45
                if max(area, other_area) > 0
                else False
            )
            if similar:
                suppressed = True
                break
            if candidate.kind is generic and other.kind is not generic:
                suppressed = True
                break
            if other.kind is generic and candidate.kind is not generic:
                replaced.append(other)
                continue
        if replaced:
            kept = [item for item in kept if item not in replaced]
        if not suppressed:
            kept.append(candidate)
    return kept
