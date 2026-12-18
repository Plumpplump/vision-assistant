# Author: David Li, SISHK

"""Sign parsing, concise answers, and the OpenCV shape candidates."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from adapters.detection.signs import crop_sign, detect_signs
from domain.signs import (
    SignKind,
    answer_no_sign,
    answer_place,
    answer_sign,
    parse_sign_text,
    read_prompt,
)

ROOT = Path(__file__).resolve().parent.parent

EXIT_B = "EXIT B 第一街 First Street"
EXIT_A = "Exit A 新翠花園 New Jade Gardens"


def test_exit_reads_letter_and_english_destination():
    reading = parse_sign_text(EXIT_B)
    assert reading.kind is SignKind.EXIT
    assert reading.exit_code == "B"
    assert reading.destination == "First Street"
    assert answer_sign(reading, "where is exit B", "right") == (
        "Exit B is on your right, toward First Street."
    )


def test_chinese_only_destination_is_not_fed_to_the_english_voice():
    reading = parse_sign_text("EXIT B 第一街")
    assert reading.exit_code == "B"
    assert reading.destination is None
    assert answer_sign(reading, "where is exit B", "ahead") == "Exit B is ahead."


def test_chinese_only_text_is_not_dumped_into_english_tts():
    reading = parse_sign_text("第一街")
    reply = answer_sign(reading, "what does the sign say")
    assert "第一街" not in reply
    assert "English" in reply


def test_exit_read_answer_is_one_sentence():
    reading = parse_sign_text(EXIT_A)
    assert answer_sign(reading, "what does the sign say") == (
        "It says Exit A, toward New Jade Gardens."
    )


def test_plural_exits_is_not_an_exit_letter():
    from domain.intents import Intent, parse

    request = parse("where are the exits")
    assert request.intent is Intent.SIGN
    assert request.exit_code is None
    assert parse_sign_text("exits").exit_code is None


def test_mtr_entrance_and_station_name():
    reading = parse_sign_text("Hong Kong Station")
    assert reading.kind is SignKind.ENTRANCE
    assert reading.station == "Hong Kong"
    assert answer_place("mtr station", reading, "which station is this") == (
        "Yes, this looks like an MTR station, Hong Kong Station."
    )


def test_direction_sign_points_right():
    reading = parse_sign_text("Trains ↘")
    assert reading.kind is SignKind.DIRECTION
    assert reading.direction == "right"
    assert answer_sign(reading, "which direction is this") == (
        "This sign points right."
    )


def test_bus_stop_route_is_spoken():
    from dataclasses import replace

    reading = parse_sign_text("KMB H2 2HK bus stop")
    assert reading.kind is SignKind.BUS_STOP
    assert reading.route == "H2"
    assert answer_place(
        "bus stop",
        replace(reading, has_pole=True),
        "is this a bus stop",
        "left",
    ) == "Yes, this is a bus stop sign, stop H2, on your left."
    assert parse_sign_text("bus stop route 103").route == "103"


def test_bus_stop_needs_its_sign_pole():
    reading = parse_sign_text("a bus shelter with a route sign")
    assert reading.kind is SignKind.BUS_STOP
    reply = answer_place("bus stop", reading, "is this a bus stop")
    assert "sign pole" in reply
    assert not reply.startswith("Yes")


def test_wrong_exit_is_not_claimed():
    reading = parse_sign_text(EXIT_A)
    reply = answer_sign(reading, "where is exit B", "ahead", wanted_exit="B")
    assert "Exit A" in reply and "Exit B" in reply
    assert "toward" not in reply


def test_unread_exit_letter_is_not_invented():
    reading = parse_sign_text("EXIT")
    reply = answer_sign(reading, "where is exit B", "ahead", wanted_exit="B")
    assert "can't read the exit letter" in reply
    assert "Exit B is" not in reply


def test_a_direction_sign_is_not_called_an_exit():
    reading = parse_sign_text("Trains, right")
    reply = answer_sign(reading, "where is exit B", "ahead", wanted_exit="B")
    assert "can't see an exit sign" in reply


def test_no_sign_answers_are_actionable():
    assert "green EXIT" in answer_no_sign("exit")
    assert "pole" in answer_no_sign("bus stop")
    assert "red MTR" in answer_no_sign("station")


def test_read_prompt_asks_for_what_the_question_needs():
    assert "exit letter" in read_prompt(SignKind.EXIT)
    assert "arrow" in read_prompt(SignKind.DIRECTION)


def test_blank_frame_has_no_sign_candidate():
    assert detect_signs(np.full((240, 320, 3), 180, dtype=np.uint8)) == []
    assert detect_signs(None) == []


def test_crop_sign_expands_and_clips():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    from domain import Box

    crop = crop_sign(image, Box(40, 40, 60, 60), pad=0.5)
    assert crop.shape[0] >= 20 and crop.shape[1] >= 20


def sample(*parts: str) -> np.ndarray | None:
    path = ROOT.joinpath("sample_photos", *parts)
    if not path.is_file():
        return None
    return cv2.imread(str(path))


@pytest.mark.parametrize(
    ("parts", "expected"),
    [
        (("mtr", "exit", "MTR_Exit_Sign.svg.webp"), SignKind.EXIT),
        (("mtr", "exit", "images.jpeg"), SignKind.EXIT),
        (("mtr", "entrance", "images.jpeg"), SignKind.ENTRANCE),
        (("mtr", "direction", "images.jpeg"), SignKind.DIRECTION),
        (("bus", "bustop02_20250213.jpg"), SignKind.BUS_STOP),
    ],
)
def test_heuristics_find_the_sign_type_in_the_sample_photos(parts, expected):
    image = sample(*parts)
    if image is None:
        pytest.skip("sample photo not available")
    kinds = [candidate.kind for candidate in detect_signs(image)]
    assert expected in kinds, kinds


def test_exit_candidate_expands_to_the_destination_panel():
    image = sample("mtr", "exit", "images.jpeg")
    if image is None:
        pytest.skip("sample photo not available")
    exit_candidate = next(
        candidate for candidate in detect_signs(image) if candidate.kind is SignKind.EXIT
    )
    assert exit_candidate.box.width > image.shape[1] * 0.5


def test_a_bus_hint_does_not_hide_the_real_exit_sign():
    image = sample("mtr", "exit", "images.jpeg")
    if image is None:
        pytest.skip("sample photo not available")
    candidates = detect_signs(image, SignKind.BUS_STOP)
    assert candidates and candidates[0].kind is SignKind.EXIT


def test_a_negative_vlm_reading_is_not_turned_into_a_sign():
    reading = parse_sign_text(
        "The sign is not clearly visible in the image.", SignKind.BUS_STOP
    )
    assert reading.kind is SignKind.UNKNOWN
    assert reading.visible is False
