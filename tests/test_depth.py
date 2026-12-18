# Author: David Li, SISHK

"""Depth profile cues: flat, step down, step up, unknown."""

from __future__ import annotations

from domain.depth import analyze_depth


def grid(height: int = 64, width: int = 64, value: float = 0.5):
    return [[value for _ in range(width)] for _ in range(height)]


def test_constant_depth_is_unknown():
    assert analyze_depth(grid()).kind == "unknown"


def test_slowly_changing_depth_is_flat():
    image = [
        [0.4 + 0.2 * (y / 63) for _ in range(64)]
        for y in range(64)
    ]
    assert analyze_depth(image).kind == "flat"


def test_sharp_drop_is_an_edge_down():
    image = grid()
    for y in range(42, 64):
        image[y] = [0.2 for _ in range(64)]
    cue = analyze_depth(image)
    assert cue.kind == "edge_down"
    assert cue.confidence > 0.5


def test_sharp_rise_is_a_step_or_obstacle():
    image = grid()
    for y in range(42, 64):
        image[y] = [0.9 for _ in range(64)]
    cue = analyze_depth(image)
    assert cue.kind == "rise"
    assert cue.confidence > 0.5


def test_empty_depth_is_unknown():
    assert analyze_depth([]).kind == "unknown"
    assert analyze_depth([[0.0] * 4 for _ in range(4)]).kind == "unknown"
