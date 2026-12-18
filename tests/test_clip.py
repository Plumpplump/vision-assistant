# Author: David Li, SISHK

"""MobileCLIP2 checks against a real photo, not synthetic solid colours.

A solid colour tile is out of distribution for the model and produced a score
just below the app threshold. The bundled pedestrian-sign photo is a better
fixture: it is a real image, and it fails or passes for the same reason the app
would.
"""

from pathlib import Path

import numpy as np
import pytest

SIGNAL_PHOTO = (
    Path(__file__).resolve().parents[1]
    / "sample_photos"
    / "traffic_signs"
    / "16b_n.jpg"
)

pytestmark = pytest.mark.skipif(
    not SIGNAL_PHOTO.is_file(),
    reason="MobileCLIP2 sample photo missing",
)


def signal_photo() -> np.ndarray:
    import cv2

    image = cv2.imread(str(SIGNAL_PHOTO))
    assert image is not None
    return image


def test_text_embedding_is_normalised_and_cached(clip_search):
    clip = clip_search
    embedding = clip.embed_text("a cup")
    assert embedding.shape == (512,)
    assert abs(float(np.linalg.norm(embedding)) - 1.0) < 1e-5
    assert clip.embed_text("a cup") is embedding


def test_green_signal_prefers_the_green_prompt(clip_search):
    clip = clip_search
    image = signal_photo()
    green = clip.score(image, clip.embed_text("a green pedestrian light"))
    red = clip.score(image, clip.embed_text("a red pedestrian light"))
    assert green > red
    assert green > clip.threshold


def test_best_strip_localises_the_signal_on_the_left(clip_search):
    clip = clip_search
    image = signal_photo()
    height, width = image.shape[:2]
    canvas = np.zeros((height, width * 3, 3), dtype=np.uint8)
    canvas[:, :width] = image
    position, score = clip.best_strip(
        canvas, clip.embed_text("a green pedestrian light")
    )
    assert position == "left"
    assert score > clip.threshold
