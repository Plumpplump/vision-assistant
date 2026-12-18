# Author: David Li, SISHK

"""Tilt-compensated compass and circular heading filter."""

import pytest

from domain.heading import (
    HeadingFilter,
    compass_point,
    heading_from_magnetometer,
)


def test_flat_device_points_north_and_east():
    # Flat on a table: gravity along +z, magnetic vector along +x.
    assert heading_from_magnetometer(20, 0, 0, 0, 0, 9.81) == pytest.approx(
        0.0, abs=0.01
    )
    # Rotate the magnetic vector 90°: east.
    assert heading_from_magnetometer(0, -20, 0, 0, 0, 9.81) == pytest.approx(
        90.0, abs=0.01
    )


def test_declination_and_user_offset_are_applied():
    heading = heading_from_magnetometer(
        20,
        0,
        0,
        0,
        0,
        9.81,
        declination_deg=-2.5,
        offset_deg=10.0,
    )
    assert heading == pytest.approx(7.5, abs=0.01)


def test_heading_is_tilt_compensated():
    flat = heading_from_magnetometer(20, 0, 0, 0, 0, 9.81)
    tilted = heading_from_magnetometer(20, 0, 0, 4.0, 0, 9.0)
    assert flat == pytest.approx(0.0, abs=0.01)
    assert tilted == pytest.approx(0.0, abs=0.01)


def test_circular_filter_does_not_average_across_north():
    filt = HeadingFilter(window=6)
    for heading in (350, 355, 5, 10):
        reading = filt.add(heading)
    assert reading.heading_deg < 10 or reading.heading_deg > 350
    assert filt.spread() < 15


def test_low_quality_reading_is_not_folded_into_the_filter():
    filt = HeadingFilter(window=4)
    filt.add(90)
    reading = filt.add(270, accuracy_deg=180)
    assert reading.heading_deg == pytest.approx(90, abs=0.01)


def test_compass_points_wrap():
    assert compass_point(0) == "north"
    assert compass_point(90) == "east"
    assert compass_point(359) == "north"
    assert compass_point(225) == "south-west"
