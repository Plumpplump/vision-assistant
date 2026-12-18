# Author: David Li, SISHK

"""Track kinematics: moving, approaching, lateral direction, still."""

from __future__ import annotations

import pytest

from domain.distance import CameraModel
from domain.kinematics import TrackHistory
from domain.types import Box, Track

CAMERA = CameraModel(height_m=1.1, pitch_deg=20.0, hfov_deg=65.0)
WIDTH, HEIGHT = 640, 480


def track(track_id: int, box: Box, label: str = "car") -> Track:
    return Track(
        id=track_id,
        box=box,
        label=label,
        hits=2,
        confirmed=True,
    )


def two_samples(first: Box, second: Box, label: str = "car"):
    history = TrackHistory()
    history.update([track(1, first, label)], WIDTH, HEIGHT, CAMERA, now=0.0)
    return history.update([track(1, second, label)], WIDTH, HEIGHT, CAMERA, now=1.0)


def test_approaching_car_is_flagged():
    motions = two_samples(
        Box(250, 150, 390, 300),
        Box(250, 150, 390, 350),
    )
    motion = motions[0]
    assert motion.approaching is True
    assert motion.moving is True
    assert motion.direction == "toward"
    assert motion.speed_mps is not None and motion.speed_mps > 0.3


def test_lateral_car_is_flagged():
    motions = two_samples(
        Box(250, 150, 390, 350),
        Box(350, 150, 490, 350),
    )
    motion = motions[0]
    assert motion.moving is True
    assert motion.approaching is False
    assert motion.direction == "right"


def test_identical_boxes_are_still():
    motions = two_samples(
        Box(250, 150, 390, 350),
        Box(250, 150, 390, 350),
    )
    motion = motions[0]
    assert motion.moving is False
    assert motion.direction == "still"


def test_one_sample_is_not_enough():
    history = TrackHistory()
    motions = history.update(
        [track(1, Box(250, 150, 390, 350))], WIDTH, HEIGHT, CAMERA, now=0.0
    )
    assert motions[0].moving is False
    assert motions[0].confidence == pytest.approx(0.0)


def test_ego_motion_raises_the_threshold():
    history = TrackHistory()
    history.update(
        [track(1, Box(250, 150, 390, 300))], WIDTH, HEIGHT, CAMERA,
        now=0.0, ego_moving=True,
    )
    motions = history.update(
        [track(1, Box(250, 150, 390, 310))], WIDTH, HEIGHT, CAMERA,
        now=1.0, ego_moving=True,
    )
    # A small movement while the user walks is not reported as a moving car.
    assert motions[0].approaching is False
