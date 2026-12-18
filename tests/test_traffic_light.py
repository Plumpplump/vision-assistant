# Author: David Li, SISHK

"""Pedestrian traffic-light state: conservative mapping and honesty."""

from __future__ import annotations

import pytest

from domain.traffic_light import LightState, classify_logits


def test_red_logits_become_red():
    reading = classify_logits([8.0, 0.1, 0.2], ["red", "green", "unknown"])
    assert reading.state is LightState.RED
    assert reading.confidence > 0.9


def test_green_logits_become_green():
    reading = classify_logits([0.1, 9.0, 0.2], ["red", "green", "unknown"])
    assert reading.state is LightState.GREEN


def test_probabilities_are_not_softmaxed_twice():
    reading = classify_logits([0.0, 1.0, 0.0], ["red", "green", "unknown"])
    assert reading.state is LightState.GREEN
    assert reading.confidence == pytest.approx(1.0)


def test_low_confidence_is_unknown():
    reading = classify_logits([1.0, 1.0, 1.0], ["red", "green", "unknown"])
    assert reading.state is LightState.UNKNOWN
    assert "confidence" in reading.detail


def test_ambiguous_label_is_unknown():
    reading = classify_logits([0.0, 9.0, 0.0], ["red,green", "unknown", "unknown"])
    assert reading.state is LightState.UNKNOWN


def test_empty_input_is_unknown():
    reading = classify_logits([], [])
    assert reading.state is LightState.UNKNOWN


def test_yellow_label_maps_to_yellow():
    reading = classify_logits([0.0, 9.0, 0.0], ["red", "yellow", "unknown"])
    assert reading.state is LightState.YELLOW


def test_real_model_reads_the_sample_crops():
    cv2 = pytest.importorskip("cv2")
    from pathlib import Path

    from adapters.traffic_light import PedestrianTrafficLight

    model = PedestrianTrafficLight()
    if not model.available():
        pytest.skip(model.error or "traffic-light model missing")
    cases = {
        "sample_photos/traffic_signs/crops/16b_n__pedestrian_green.jpg": LightState.GREEN,
        "sample_photos/traffic_signs/crops/web_photo_01__pedestrian_red.jpg": LightState.RED,
    }
    for name, expected in cases.items():
        path = Path(name)
        if not path.is_file():
            pytest.skip("sample photos missing")
        image = cv2.imread(str(path))
        assert image is not None
        assert model.classify(image).state is expected
