# Author: David Li, SISHK

"""Deterministic pose rules over synthetic keypoints."""

from __future__ import annotations

import pytest

from domain.pose import COCO_KEYPOINTS, Keypoint, Pose, classify_pose


def make_pose(**points: tuple[float, float, float]) -> Pose:
    values = []
    for name in COCO_KEYPOINTS:
        if name in points:
            y, x, score = points[name]
        else:
            y, x, score = 0.5, 0.5, 0.0
        values.append(Keypoint(x=x, y=y, score=score))
    return Pose(tuple(values))


def standing_pose(**overrides) -> Pose:
    points = {
        "nose": (0.15, 0.5, 0.9),
        "left_shoulder": (0.30, 0.40, 0.9),
        "right_shoulder": (0.30, 0.60, 0.9),
        "left_hip": (0.55, 0.45, 0.9),
        "right_hip": (0.55, 0.55, 0.9),
        "left_knee": (0.72, 0.45, 0.9),
        "right_knee": (0.72, 0.55, 0.9),
        "left_ankle": (0.90, 0.45, 0.9),
        "right_ankle": (0.90, 0.55, 0.9),
        "left_wrist": (0.55, 0.35, 0.9),
        "right_wrist": (0.55, 0.65, 0.9),
    }
    points.update(overrides)
    return make_pose(**points)


def test_standing_is_recognised():
    activity = classify_pose(standing_pose())
    assert activity.label == "standing"
    assert activity.confidence > 0.7


def test_legs_apart_is_walking():
    activity = classify_pose(
        standing_pose(
            left_ankle=(0.90, 0.30, 0.9),
            right_ankle=(0.90, 0.70, 0.9),
        )
    )
    assert activity.label == "walking"


def test_knees_at_hip_height_is_sitting():
    activity = classify_pose(
        standing_pose(
            left_knee=(0.56, 0.45, 0.9),
            right_knee=(0.56, 0.55, 0.9),
            left_ankle=(0.90, 0.45, 0.9),
            right_ankle=(0.90, 0.55, 0.9),
        )
    )
    assert activity.label == "sitting"


def test_raised_hand_is_waving():
    activity = classify_pose(
        standing_pose(left_wrist=(0.10, 0.35, 0.9))
    )
    assert activity.label == "waving"


def test_horizontal_torso_is_fallen():
    activity = classify_pose(
        make_pose(
            left_shoulder=(0.50, 0.20, 0.9),
            right_shoulder=(0.50, 0.35, 0.9),
            left_hip=(0.52, 0.65, 0.9),
            right_hip=(0.52, 0.80, 0.9),
            left_knee=(0.55, 0.90, 0.9),
            right_knee=(0.55, 0.95, 0.9),
        )
    )
    assert activity.label == "fallen"


def test_missing_shoulders_is_unknown():
    activity = classify_pose(make_pose(nose=(0.1, 0.5, 0.9)))
    assert activity.label == "unknown"


def test_from_array_converts_movenet_y_x_score():
    import numpy as np

    array = np.zeros((1, 1, 17, 3), dtype=np.float32)
    array[0, 0, 0] = (0.2, 0.3, 0.9)  # nose: y, x, score
    pose = Pose.from_array(array)
    nose = pose.get("nose")
    assert nose is not None
    assert nose.x == pytest.approx(0.3)
    assert nose.y == pytest.approx(0.2)
