# Author: David Li, SISHK

"""Vertical-motion windows, the rule fallback and the TinyHAR adapter seam."""

import math

from adapters.sensors import create_motion_classifier
from domain.motion import (
    MotionPipeline,
    MotionSample,
    MotionWindow,
    MotionWindowBuffer,
    RuleBasedMotionClassifier,
    VerticalMotion,
    motion_advice,
)


def make_window(kind: str, seconds: float = 2.0, rate: int = 50) -> MotionWindow:
    samples = []
    count = int(seconds * rate)
    for index in range(count):
        t = index / rate
        fraction = index / max(1, count - 1)
        if kind == "still":
            az = 9.81
            altitude = 0.0
        elif kind == "walk":
            az = 9.81 + 1.2 * math.sin(2 * math.pi * 2 * t)
            altitude = 0.0
        elif kind == "lift":
            az = 9.81
            altitude = 6.0 * fraction
        elif kind == "stairs_up":
            az = 9.81 + 1.5 * math.sin(2 * math.pi * 2 * t)
            altitude = 2.4 * fraction
        elif kind == "stairs_down":
            az = 9.81 + 1.5 * math.sin(2 * math.pi * 2 * t)
            altitude = 2.4 * (1.0 - fraction)
        else:
            az = 9.81
            altitude = 0.0
        samples.append(MotionSample(ax=0.2, ay=0.1, az=az, altitude_m=altitude, timestamp=t))
    return MotionWindow(tuple(samples))


def test_rule_classifier_separates_still_walk_lift_and_stairs():
    classifier = RuleBasedMotionClassifier()
    assert classifier.classify(make_window("still")).motion is VerticalMotion.STILL
    assert classifier.classify(make_window("walk")).motion is VerticalMotion.WALK
    assert classifier.classify(make_window("lift")).motion is VerticalMotion.LIFT
    assert classifier.classify(make_window("stairs_up")).motion is VerticalMotion.STAIRS_UP
    assert (
        classifier.classify(make_window("stairs_down")).motion
        is VerticalMotion.STAIRS_DOWN
    )


def test_window_buffer_emits_at_the_hop_rate():
    buffer = MotionWindowBuffer(rate_hz=10, window_s=1.0, hop_s=0.5)
    emitted = []
    for index in range(20):
        window = buffer.add(MotionSample(timestamp=index / 10))
        if window is not None:
            emitted.append(len(window.samples))
    assert emitted == [10, 10, 10]


def test_window_channels_and_advice():
    window = make_window("lift")
    channels = window.channels()
    assert len(channels) == 7
    assert len(channels[0]) == len(window.samples)
    assert "lift" in motion_advice(VerticalMotion.LIFT).lower()
    assert motion_advice(VerticalMotion.WALK) == ""


def test_auto_uses_the_rule_fallback_without_tinyhar_weights():
    classifier = create_motion_classifier("auto")
    assert classifier.name == "rule"
    missing = create_motion_classifier("tinyhar")
    assert missing.name == "unavailable"
    assert "TinyHAR" in getattr(missing, "error", "") or "tinyhar" in getattr(
        missing, "error", ""
    )


def test_pipeline_keeps_the_last_prediction():
    pipeline = MotionPipeline()
    sample = MotionSample(timestamp=0.0)
    assert pipeline.add(sample) is None
    prediction = None
    for index in range(1, 100):
        prediction = pipeline.add(MotionSample(timestamp=index / 50))
    assert prediction is not None
    assert pipeline.last is prediction
