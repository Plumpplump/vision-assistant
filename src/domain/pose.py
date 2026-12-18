# Author: David Li, SISHK

"""Person pose types and deterministic action rules.

A tiny pose model supplies 17 keypoints. These rules turn them into a small,
explainable vocabulary (standing, walking, sitting, waving, fallen). They are
deliberately conservative: missing or weak keypoints produce ``unknown`` rather
than a confident action.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, degrees, hypot

COCO_KEYPOINTS = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)

KEYPOINT_INDEX = {name: index for index, name in enumerate(COCO_KEYPOINTS)}
VISIBLE = 0.25


@dataclass(frozen=True)
class Keypoint:
    x: float
    y: float
    score: float = 1.0


@dataclass(frozen=True)
class Pose:
    keypoints: tuple[Keypoint, ...]

    @classmethod
    def from_array(cls, values) -> "Pose":
        """Build from MoveNet's ``(17, 3)`` or ``(1, 17, 3)`` output."""
        rows = values.tolist() if hasattr(values, "tolist") else values
        while len(rows) == 1 and isinstance(rows[0], (list, tuple)):
            rows = rows[0]
        return cls(
            tuple(
                Keypoint(
                    x=float(row[1]),
                    y=float(row[0]),
                    score=float(row[2]),
                )
                for row in rows[: len(COCO_KEYPOINTS)]
            )
        )

    def get(self, name: str) -> Keypoint | None:
        index = KEYPOINT_INDEX.get(name)
        if index is None or index >= len(self.keypoints):
            return None
        point = self.keypoints[index]
        return point if point.score >= VISIBLE else None

    def midpoint(self, first: str, second: str) -> Keypoint | None:
        a, b = self.get(first), self.get(second)
        if a is None or b is None:
            return None
        return Keypoint(
            x=(a.x + b.x) / 2.0,
            y=(a.y + b.y) / 2.0,
            score=min(a.score, b.score),
        )


@dataclass(frozen=True)
class PoseActivity:
    label: str
    confidence: float = 0.0
    reason: str = ""


def _confidence(*points: Keypoint | None) -> float:
    visible = [point.score for point in points if point is not None]
    if not visible:
        return 0.0
    return min(1.0, sum(visible) / len(visible))


def classify_pose(pose: Pose, previous: Pose | None = None) -> PoseActivity:
    """Classify one person pose into a small action vocabulary."""
    left_shoulder = pose.get("left_shoulder")
    right_shoulder = pose.get("right_shoulder")
    left_hip = pose.get("left_hip")
    right_hip = pose.get("right_hip")
    shoulder = pose.midpoint("left_shoulder", "right_shoulder")
    hip = pose.midpoint("left_hip", "right_hip")
    if shoulder is None or hip is None:
        return PoseActivity("unknown", 0.0, "shoulders or hips not visible")

    torso_dx = hip.x - shoulder.x
    torso_dy = hip.y - shoulder.y
    torso_length = hypot(torso_dx, torso_dy)
    angle = (
        degrees(atan2(abs(torso_dx), abs(torso_dy)))
        if abs(torso_dy) > 1e-6
        else 90.0
    )

    left_knee = pose.get("left_knee")
    right_knee = pose.get("right_knee")
    left_ankle = pose.get("left_ankle")
    right_ankle = pose.get("right_ankle")
    left_wrist = pose.get("left_wrist")
    right_wrist = pose.get("right_wrist")

    # A fallen/lying body has a near-horizontal torso and sits low in the crop.
    if torso_length > 0.10 and (angle > 65.0 or abs(torso_dy) < 0.035):
        confidence = 0.55 + 0.25 * min(1.0, torso_length / 0.35)
        if previous is not None:
            prior = classify_pose(previous)
            if prior.label in {"standing", "walking", "sitting"}:
                confidence = min(0.95, confidence + 0.15)
        return PoseActivity("fallen", confidence, "torso is horizontal")

    if left_wrist is not None and left_shoulder is not None:
        if left_wrist.y < left_shoulder.y - 0.04:
            return PoseActivity(
                "waving", _confidence(left_wrist, left_shoulder), "left hand raised"
            )
    if right_wrist is not None and right_shoulder is not None:
        if right_wrist.y < right_shoulder.y - 0.04:
            return PoseActivity(
                "waving", _confidence(right_wrist, right_shoulder), "right hand raised"
            )

    knee = pose.midpoint("left_knee", "right_knee")
    if knee is not None:
        leg_spread = 0.0
        if left_ankle is not None and right_ankle is not None:
            leg_spread = hypot(
                left_ankle.x - right_ankle.x,
                left_ankle.y - right_ankle.y,
            )
        # Sitting: thighs roughly horizontal, hips close to knee height.
        if abs(hip.y - knee.y) < 0.10 and hip.y > shoulder.y + 0.10:
            return PoseActivity(
                "sitting",
                _confidence(hip, knee, left_knee, right_knee),
                "thighs are horizontal",
            )
        if left_ankle is not None and right_ankle is not None:
            if leg_spread > 0.12:
                return PoseActivity(
                    "walking",
                    _confidence(hip, knee, left_ankle, right_ankle),
                    "legs are apart",
                )
            if previous is not None:
                prior_hip = previous.midpoint("left_hip", "right_hip")
                prior_left = previous.get("left_ankle")
                prior_right = previous.get("right_ankle")
                if prior_hip is not None and abs(hip.x - prior_hip.x) > 0.025:
                    return PoseActivity(
                        "walking", _confidence(hip, knee), "body is moving sideways"
                    )
                if (
                    prior_left is not None
                    and prior_right is not None
                    and (
                        hypot(left_ankle.x - prior_left.x, left_ankle.y - prior_left.y)
                        > 0.03
                        or hypot(
                            right_ankle.x - prior_right.x,
                            right_ankle.y - prior_right.y,
                        )
                        > 0.03
                    )
                ):
                    return PoseActivity(
                        "walking", _confidence(hip, knee), "feet are moving"
                    )

    if angle < 25.0 and torso_dy > 0.05:
        return PoseActivity(
            "standing",
            _confidence(shoulder, hip, left_shoulder, right_shoulder, left_hip, right_hip),
            "upright and still",
        )
    return PoseActivity("unknown", _confidence(shoulder, hip), "pose is ambiguous")
