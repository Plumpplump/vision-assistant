# Author: David Li, SISHK

"""The traffic-signal crop/split helper is model-free, so test it directly."""

import numpy as np

from tools.label_signals import (
    choose_splits,
    crop_square,
    name_key,
    parse_box,
)


def test_parse_box_accepts_commas_and_spaces_and_rejects_empty_boxes():
    assert parse_box("10,20,110,220") == (10, 20, 110, 220)
    assert parse_box("10 20 110 220") == (10, 20, 110, 220)
    assert parse_box("") is None
    assert parse_box("10,20,10,30") is None


def test_name_key_normalizes_macos_narrow_spaces():
    assert name_key("Screenshot 2026-11-15 at 8.12.43\u202fPM.png") == (
        "Screenshot 2026-11-15 at 8.12.43 PM.png"
    )


def test_choose_splits_keeps_one_source_file_on_one_side():
    rows = [
        {"file": "a.jpg", "label": "pedestrian_red", "kind": "pedestrian"},
        {"file": "b.jpg", "label": "vehicle_red", "kind": "vehicle"},
        {"file": "c.jpg", "label": "vehicle_red", "kind": "vehicle"},
        {"file": "d.jpg", "label": "vehicle_red", "kind": "vehicle"},
    ]
    assignment = choose_splits(rows, val_fraction=0.2)
    assert assignment["a.jpg"] == "train"       # a one-example class stays train
    assert list(assignment.values()).count("val") == 1


def test_choose_splits_does_not_split_a_file_with_two_crops():
    rows = [
        {"file": "same.jpg", "label": "pedestrian_red", "kind": "pedestrian"},
        {"file": "same.jpg", "label": "pedestrian_green", "kind": "pedestrian"},
        {"file": "other.jpg", "label": "pedestrian_red", "kind": "pedestrian"},
    ]
    assignment = choose_splits(rows, val_fraction=0.2)
    assert assignment["same.jpg"] in {"train", "val"}
    assert set(assignment) == {"same.jpg", "other.jpg"}


def test_crop_square_returns_a_square_image():
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    crop = crop_square(image, (20, 20, 80, 80), size=32)
    assert crop is not None
    assert crop.shape == (32, 32, 3)
