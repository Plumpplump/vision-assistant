# Author: David Li, SISHK

"""Offline routing, duplicate-name dialogue and floor advice.

The graph is a small synthetic Central demo; these tests are model-free and do
not touch a camera, GPS or barometer.
"""

from pathlib import Path

import pytest

from domain.altitude import (
    AltitudeReading,
    FloorBand,
    FloorEstimator,
    floor_advice,
    pressure_to_altitude,
)
from domain.navigation import (
    Edge,
    NavState,
    NavigationSession,
    Node,
    Place,
    PlaceIndex,
    RouteGraph,
)

NAV_DATA = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "assets"
    / "navigation"
    / "hk_central.json"
)


def session() -> NavigationSession:
    return NavigationSession.from_file(NAV_DATA)


def test_place_index_resolves_unique_and_duplicate_names():
    index = session().index
    central = index.resolve("Central")
    assert central.best is not None
    assert central.best.place.id == "central_mtr"
    assert not central.ambiguous

    shops = index.resolve("7-Eleven")
    assert shops.ambiguous
    assert len(shops.matches) >= 2
    assert {match.place.district for match in shops.matches[:2]} == {
        "Wellington Street",
        "Des Voeux Road Central",
    }


def test_district_qualifier_picks_the_right_duplicate():
    s = session()
    reply = s.begin("7-Eleven")
    assert s.state is NavState.CHOOSING
    assert "Wellington Street" in reply.text
    assert "Des Voeux Road" in reply.text
    confirm = s.handle("the one on Wellington Street")
    assert s.state is NavState.CONFIRMING
    assert "Wellington Street" in confirm.text


def test_route_has_metric_distance_and_turn_legs():
    s = session()
    s.begin("7-Eleven")
    s.handle("the one on Wellington Street")
    reply = s.handle("yes")
    assert s.state is NavState.GUIDING
    assert "Route to 7-Eleven" in reply.text
    assert s.route is not None
    assert 100 < s.route.total_m < 600
    assert any(leg.turn.startswith("turn") for leg in s.route.legs)
    assert s.route.legs[-1].instruction.endswith("7-Eleven.")


def test_guidance_emits_a_pre_turn_cue_and_arrives():
    s = session()
    s.begin("7-Eleven")
    s.handle("the one on Wellington Street")
    s.handle("yes")
    cues = []
    for _ in range(2000):
        if s.state is not NavState.GUIDING:
            break
        reply = s.advance(0.5)
        if reply is not None:
            cues.append(reply.text)
    else:  # pragma: no cover - safety against a runaway loop
        pytest.fail("route did not finish")
    assert any("turn" in cue.lower() or "continue" in cue.lower() for cue in cues)
    assert any("arrived" in cue.lower() for cue in cues)
    assert s.state is NavState.ARRIVED


def test_straight_leg_gets_its_own_pre_turn_cue():
    nodes = [
        Node("a", 0, 0),
        Node("b", 0, 10),
        Node("c", 0, 20),
        Node("d", 10, 20),
    ]
    edges = [
        Edge("a", "b", name="one"),
        Edge("b", "c", name="two"),
        Edge("c", "d", name="three"),
    ]
    place = Place("p", "Destination", node="d")
    s = NavigationSession(PlaceIndex([place]), RouteGraph(nodes, edges), start_node="a")
    s.begin("Destination")
    s.handle("yes")
    # Finish the first leg. The next leg is straight; the following leg is the
    # turn whose pre-cue must not be suppressed by stale cue flags.
    s.advance(11.0)
    cue = s.advance(13.0)
    assert cue is not None
    assert "turn right" in cue.text.lower()


def test_advance_carries_leftover_distance_across_a_leg_boundary():
    nodes = [Node("a", 0, 0), Node("b", 0, 10), Node("c", 0, 20)]
    edges = [Edge("a", "b"), Edge("b", "c")]
    place = Place("p", "Destination", node="c")
    s = NavigationSession(PlaceIndex([place]), RouteGraph(nodes, edges), start_node="a")
    s.begin("Destination")
    s.handle("yes")
    assert s.route is not None
    assert s.route.legs[0].distance_m == pytest.approx(10.0)

    cue = s.advance(15.0)

    assert cue is not None
    assert s.leg_index == 1
    assert s.leg_remaining_m == pytest.approx(5.0)


def test_lift_route_is_chosen_for_the_upper_floor():
    s = session()
    s.begin("IFC Level 1")
    reply = s.handle("yes")
    assert s.route is not None
    assert any(leg.edge.kind == "lift" for leg in s.route.legs)
    assert "IFC Mall" in reply.text

    cues = []
    for _ in range(1000):
        if s.state is not NavState.GUIDING:
            break
        cue = s.advance(1.0)
        if cue is not None:
            cues.append(cue.text.lower())
    assert any("lift" in cue for cue in cues)


def test_cancel_and_not_found_states():
    s = session()
    s.begin("Central")
    assert s.state is NavState.CONFIRMING
    s.handle("no")
    assert s.state is NavState.IDLE
    assert s.route is None

    reply = s.begin("the moon")
    assert s.state is NavState.IDLE
    assert "couldn't find" in reply.text.lower()


def test_route_start_uses_the_heading_to_face_the_first_leg():
    s = session()
    s.set_heading(180.0)
    s.begin("Central")
    reply = s.handle("yes")
    assert "face" in reply.text.lower()


def test_guiding_does_not_swallow_an_exit_or_lift_question():
    s = session()
    s.begin("Central")
    s.handle("yes")
    # These must fall through to the sign harness, not become generic advice.
    assert s.handle("where is the exit") is None
    assert s.handle("where is the lift") is None


def test_repeat_and_distance_queries_while_guiding():
    s = session()
    s.begin("Central")
    s.handle("yes")
    assert "head" in s.handle("repeat").text.lower()
    distance = s.handle("how far").text.lower()
    assert "steps" in distance and "minute" in distance


def test_high_floor_advises_going_down_and_asking_for_the_lift():
    s = session()
    s.calibrate_ground(0.0)
    state = s.set_altitude(AltitudeReading(altitude_m=12.0, accuracy_m=0.3))
    assert state.band is FloorBand.HIGH
    s.begin("Central")
    reply = s.handle("yes")
    assert "floors up" in reply.text.lower()
    assert "go down" in reply.text.lower()
    assert "lift or exit" in reply.text.lower()


def test_high_floor_to_upper_destination_uses_the_lift():
    s = session()
    s.calibrate_ground(0.0)
    s.set_altitude(AltitudeReading(altitude_m=12.0, accuracy_m=0.3))
    s.begin("IFC Level 1")
    reply = s.handle("yes")
    assert "go down to floor 0" in reply.text.lower()
    assert "take the lift to floor 1" in reply.text.lower()


def test_unknown_floor_does_not_invent_a_go_down_instruction():
    s = session()
    s.begin("Central")
    reply = s.handle("yes")
    assert "go down" not in reply.text.lower()


def test_barometric_formula_and_floor_hysteresis():
    assert pressure_to_altitude(1013.25) == pytest.approx(0.0, abs=0.01)
    estimator = FloorEstimator(ground_altitude_m=0.0)
    estimator.observe(AltitudeReading(altitude_m=3.05, accuracy_m=0.2))
    assert estimator.state().floor == 1
    # A small pressure wobble must not flip the floor.
    estimator.observe(AltitudeReading(altitude_m=2.4, accuracy_m=0.2))
    assert estimator.state().floor == 1


def test_floor_advice_is_empty_at_ground_and_for_high_destinations():
    ground = FloorEstimator(ground_altitude_m=0.0)
    state = ground.observe(AltitudeReading(altitude_m=0.2, accuracy_m=0.2))
    assert floor_advice(state, destination_floor=0) == ""
    high = FloorEstimator(ground_altitude_m=0.0)
    high_state = high.observe(AltitudeReading(altitude_m=12.0, accuracy_m=0.2))
    advice = floor_advice(
        high_state,
        destination_floor=2,
        route_uses_lift=True,
        start_floor=0,
    )
    assert "take the lift to floor 2" in advice.lower()
