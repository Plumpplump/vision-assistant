# Author: David Li, SISHK

import numpy as np
import pytest

from adapters.detection import YoloDetector, merge_detections, tile_spans
from domain import Box, Detection

detector = YoloDetector()
pytestmark = pytest.mark.skipif(
    detector.error is not None, reason=detector.error or "model missing"
)


def test_labels_come_from_the_bundled_config():
    assert len(detector.labels) == 80
    assert detector.labels[0] == "person"
    assert detector.labels[41] == "cup"


def test_blank_frame_produces_no_detections():
    image = np.full((480, 640, 3), 200, dtype=np.uint8)
    assert detector.detect(image) == []


def test_detections_are_clipped_to_the_frame():
    # Noise cannot be asserted to yield boxes, but anything returned must be sane.
    rng = np.random.default_rng(7)
    image = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
    for detection in detector.detect(image):
        assert 0 <= detection.box.x1 <= detection.box.x2 <= 320
        assert 0 <= detection.box.y1 <= detection.box.y2 <= 240
        assert detection.label in detector.labels.values()


def test_tile_spans_cover_the_frame_with_overlap():
    spans = tile_spans(640, 3, 0.2)
    assert len(spans) == 3
    assert spans[0][0] == 0
    assert spans[-1][1] == 640
    assert spans[0][1] > spans[1][0]
    assert spans[1][1] > spans[2][0]
    assert all(0 <= start < end <= 640 for start, end in spans)


def test_merge_detections_suppresses_duplicate_tile_boxes():
    first = Detection(box=Box(100, 100, 160, 180), label="cup", score=0.80)
    near = Detection(box=Box(102, 101, 161, 179), label="cup", score=0.60)
    contained = Detection(box=Box(110, 110, 150, 170), label="cup", score=0.70)
    other = Detection(box=Box(300, 100, 360, 180), label="cup", score=0.90)
    merged = merge_detections([first, near, contained, other])
    assert len(merged) == 2
    assert [item.score for item in merged] == [0.90, 0.80]


def test_detect_tiled_maps_tile_boxes_to_full_frame(monkeypatch):
    detector = YoloDetector()
    if detector.error:
        pytest.skip(detector.error)
    detector._session = object()
    calls = []

    def fake_infer(image, confidence, allowed):
        height, width = image.shape[:2]
        calls.append((width, height, confidence))
        cx, cy = width // 2, height // 2
        return [
            Detection(
                box=Box(cx - 3, cy - 3, cx + 3, cy + 3),
                label="cup",
                score=0.5,
            )
        ]

    monkeypatch.setattr(detector, "_infer", fake_infer)
    image = np.zeros((360, 640, 3), dtype=np.uint8)
    result = detector.detect_tiled(image, confidence=0.3)
    assert len(calls) == 6
    assert all(call[2] == 0.3 for call in calls)
    assert len(result) == 6
    assert len({(round(item.box.center_x), round(item.box.center_y)) for item in result}) == 6
    assert all(
        0 <= item.box.x1 < item.box.x2 <= 640
        and 0 <= item.box.y1 < item.box.y2 <= 360
        for item in result
    )
