# Author: David Li, SISHK

"""Local reference gallery: HK city scenes and bus-stop vs lamp."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from adapters.models.gallery import ReferenceGallery
from adapters.models.rooms import RoomClassifier

ROOT = Path(__file__).resolve().parents[1]
GALLERY = ROOT / "src" / "assets" / "vision"
CITY_PHOTO = ROOT / "sample_photos" / "HK" / "Hong_Kong_Night_Skyline.jpg"
LAMP_PHOTO = ROOT / "sample_photos" / "Lamps" / "50076269indexPhoto.jpg"
BUS_PHOTO = ROOT / "sample_photos" / "bus" / "bustop02_20250213.jpg"
PROMENADE_PHOTO = (
    ROOT
    / "sample_photos"
    / "Ocean Promenade"
    / "Avenue-Stars-5.renditionimage.900.900.jpeg"
)
TOILET_PHOTO = ROOT / "sample_photos" / "Toilet" / "images.jpeg"

gallery = ReferenceGallery(GALLERY)
pytestmark = pytest.mark.skipif(
    not gallery.available() or not CITY_PHOTO.is_file() or not TOILET_PHOTO.is_file(),
    reason=gallery.error or "reference photos missing",
)


def image(path: Path) -> np.ndarray:
    loaded = cv2.imread(str(path))
    assert loaded is not None
    return loaded


def test_city_reference_is_recognised(clip_search):
    matches = gallery.scores(image(CITY_PHOTO), clip_search)
    city = next(match for match in matches if match.kind in {"city", "landmark"})
    assert "Hong Kong" in city.label
    assert city.score > 0.8


def test_context_classifier_returns_a_margin(clip_search):
    match = gallery.classify(
        image(PROMENADE_PHOTO), clip_search, {"promenade", "road"}
    )
    assert match is not None
    assert match.kind == "promenade"
    assert match.confident
    assert match.margin > 0.03


def test_promenade_reference_is_not_mistaken_for_a_road(clip_search):
    promenade = gallery.best(
        image(PROMENADE_PHOTO), clip_search, kind="promenade", min_score=0.5
    )
    road = gallery.best(image(PROMENADE_PHOTO), clip_search, kind="road", min_score=0.5)
    assert promenade is not None
    assert promenade.score > (road.score if road else 0.0) + 0.03


def test_lamp_and_bus_references_are_separated(clip_search):
    lamp = gallery.best(image(LAMP_PHOTO), clip_search, kind="lamp", min_score=0.5)
    bus = gallery.best(image(LAMP_PHOTO), clip_search, kind="bus_stop", min_score=0.5)
    assert lamp is not None
    assert lamp.score > (bus.score if bus else 0.0) + 0.03

    bus_match = gallery.best(image(BUS_PHOTO), clip_search, kind="bus_stop", min_score=0.5)
    lamp_match = gallery.best(image(BUS_PHOTO), clip_search, kind="lamp", min_score=0.5)
    assert bus_match is not None
    assert bus_match.score > (lamp_match.score if lamp_match else 0.0)


def test_toilet_reference_is_classified_as_toilet(clip_search):
    match = RoomClassifier().classify(image(TOILET_PHOTO), clip_search, gallery)
    assert match is not None
    assert match.confident
    assert match.kind == "toilet"
    assert match.source == "reference"


def test_toilet_text_prompts_also_recognise_a_toilet(clip_search):
    match = RoomClassifier().classify(image(TOILET_PHOTO), clip_search, None)
    assert match is not None
    assert match.confident
    assert match.kind == "toilet"


def test_outdoor_city_photo_is_not_confidently_classified_as_a_room(clip_search):
    match = RoomClassifier().classify(image(CITY_PHOTO), clip_search, gallery)
    assert match is None or not match.confident
