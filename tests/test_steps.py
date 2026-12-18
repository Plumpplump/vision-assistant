# Author: David Li, SISHK

"""Step detection used when the time-based demo walker is off."""

import math

from domain.steps import StepDetector


def test_detects_walking_peaks_and_ignores_stillness():
    detector = StepDetector(threshold=0.45, release=0.20)
    steps = 0
    for index in range(100):
        t = index / 50.0
        az = 9.81 + 1.2 * math.sin(2 * math.pi * 2.0 * t)
        steps += detector.add(0.0, 0.0, az, t)
    assert 3 <= steps <= 5

    still = StepDetector()
    for index in range(100):
        assert still.add(0.0, 0.0, 9.81, index / 50.0) is False
    assert still.steps == 0


def test_reset_clears_the_counter():
    detector = StepDetector(threshold=0.45, release=0.20)
    for index in range(100):
        t = index / 50.0
        detector.add(0.0, 0.0, 9.81 + 1.2 * math.sin(2 * math.pi * 2.0 * t), t)
    assert detector.steps > 0
    detector.reset()
    assert detector.steps == 0
