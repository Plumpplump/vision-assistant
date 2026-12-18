# Author: David Li, SISHK

"""Coarse surface shares: road, pavement, stairs, indoor or unknown."""

from __future__ import annotations

import pytest

from domain.segmentation import SurfaceReading, classify_surface


def test_road_share_is_a_road():
    reading = classify_surface({"road": 0.55, "building": 0.45})
    assert reading.kind == "road"


def test_sidewalk_share_is_pavement():
    reading = classify_surface({"sidewalk": 0.42, "person": 0.3})
    assert reading.kind == "pavement"


def test_stairs_win_over_the_surface_below():
    reading = classify_surface({"stairs": 0.35, "sidewalk": 0.5})
    assert reading.kind == "stairs"


def test_road_and_pavement_together_abstain():
    reading = classify_surface({"road": 0.4, "sidewalk": 0.4})
    assert reading.kind == "unknown"


def test_weak_shares_abstain():
    reading = classify_surface({"road": 0.12, "building": 0.7})
    assert reading.kind == "unknown"


def test_indoor_floor_is_recognised():
    reading = classify_surface({"floor": 0.5, "wall": 0.3})
    assert reading.kind == "indoor"


def test_empty_shares_abstain():
    assert classify_surface({}).kind == "unknown"


def test_real_segformer_finds_a_surface_in_a_sample_photo():
    pytest.importorskip("cv2")
    from pathlib import Path

    from adapters.segmentation import SegFormerSurface

    segmenter = SegFormerSurface()
    if not segmenter.available():
        pytest.skip(segmenter.error or "segformer model missing")
    path = Path(
        "sample_photos/HK/HK_Admiralty_Drake_Street_Admiralty_Centre_"
        "sidewalk_visitors_waiting_Nov-2012.jpg"
    )
    if not path.is_file():
        pytest.skip("sample photo missing")
    import cv2

    image = cv2.imread(str(path))
    shares = segmenter.shares(image)
    assert shares
    assert sum(shares.values()) == pytest.approx(1.0, abs=0.01)
    assert segmenter.analyze(image).kind in {
        "road",
        "pavement",
        "stairs",
        "indoor",
        "unknown",
    }
