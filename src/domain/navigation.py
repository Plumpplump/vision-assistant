# Author: David Li, SISHK

"""Offline pedestrian navigation: places, graph, routes and turn cues.

Pure python only. The demo graph is a small Central (Hong Kong) network with a
lift, two same-named shops, and a street-level exit. Real deployments replace
the JSON with an OSM/indoor graph; the session code does not change.

The important design choice is that a destination is kept as spoken until the
navigation layer resolves it. No model invents a place, and ambiguity is a
question, not a guess.
"""

from __future__ import annotations

import heapq
import json
import math
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Iterable

from .altitude import (
    DEFAULT_FLOOR_HEIGHT_M,
    DEFAULT_HIGH_FLOOR,
    AltitudeReading,
    FloorEstimator,
    FloorState,
    floor_advice,
)
from .motion import VerticalMotion, motion_advice

COMPASS = ("north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west")
ORDINALS = {
    "first": 0,
    "1": 0,
    "one": 0,
    "second": 1,
    "2": 1,
    "two": 1,
    "third": 2,
    "3": 2,
    "three": 2,
    "fourth": 3,
    "4": 3,
    "four": 3,
}
YES_WORDS = frozenset({"yes", "yeah", "yep", "ok", "okay", "start", "go", "go ahead", "sure", "correct"})
NO_WORDS = frozenset({"no", "nope", "cancel", "stop", "not now", "wrong"})
ARTICLES = ("the ", "a ", "an ", "my ", "your ", "this ", "that ")


def normalize(text: str) -> str:
    cleaned = (text or "").lower().replace("’", "'").replace("&", " and ")
    cleaned = re.sub(r"[^a-z0-9'\s-]", " ", cleaned)
    cleaned = cleaned.replace("-", " ")
    return re.sub(r"\s+", " ", cleaned).strip()


def _strip_articles(text: str) -> str:
    changed = True
    while changed:
        changed = False
        for article in ARTICLES:
            if text.startswith(article):
                text = text[len(article) :].strip()
                changed = True
    return text


def _compass(bearing: float) -> str:
    index = int(round((bearing % 360.0) / 45.0)) % 8
    return COMPASS[index]


def _bearing(a: "Node", b: "Node") -> float:
    dx = b.x - a.x
    dy = b.y - a.y
    return (math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0


def _turn(before: float, after: float) -> str:
    delta = (after - before + 540.0) % 360.0 - 180.0
    if abs(delta) < 20:
        return "straight"
    if abs(delta) > 150:
        return "turn around"
    side = "right" if delta > 0 else "left"
    if abs(delta) < 45:
        return f"bear {side}"
    return f"turn {side}"


def _distance_words(metres: float) -> str:
    if metres < 10:
        return f"{max(1, int(round(metres)))} metres"
    if metres < 100:
        return f"about {int(round(metres / 5.0) * 5)} metres"
    return f"about {int(round(metres / 10.0) * 10)} metres"


def _spoken_path(name: str) -> str:
    """Turn OSM's generic way names into something a person would say."""
    lowered = (name or "").strip().lower()
    if not lowered or lowered in {
        "footway",
        "path",
        "pedestrian",
        "service",
        "residential",
        "unclassified",
        "living street",
    }:
        return "the footpath"
    return name


def _steps(metres: float) -> int:
    return max(1, int(round(metres / 0.7)))


def _minutes_text(seconds: float) -> str:
    minutes = max(1, int(round(seconds / 60.0)))
    return f"{minutes} minute" if minutes == 1 else f"{minutes} minutes"


@dataclass(frozen=True)
class Place:
    id: str
    name: str
    aliases: tuple[str, ...] = ()
    district: str = ""
    category: str = ""
    node: str = ""
    floor: int = 0
    lat: float | None = None
    lon: float | None = None

    @property
    def label(self) -> str:
        name = self.name
        if self.district and self.district.lower() not in name.lower():
            return f"{name}, {self.district}"
        return name


@dataclass(frozen=True)
class PlaceMatch:
    place: Place
    score: float
    reason: str = ""


@dataclass(frozen=True)
class PlaceResolution:
    query: str
    matches: tuple[PlaceMatch, ...]

    @property
    def best(self) -> PlaceMatch | None:
        return self.matches[0] if self.matches else None

    @property
    def ambiguous(self) -> bool:
        if len(self.matches) < 2:
            return False
        top, second = self.matches[0], self.matches[1]
        return top.score >= 0.60 and top.score - second.score < 0.08


class PlaceIndex:
    def __init__(self, places: Iterable[Place]) -> None:
        self.places = tuple(places)

    def __len__(self) -> int:
        return len(self.places)

    def by_id(self, place_id: str) -> Place | None:
        return next((place for place in self.places if place.id == place_id), None)

    def resolve(self, query: str) -> PlaceResolution:
        spoken = _strip_articles(normalize(query))
        if not spoken:
            return PlaceResolution(query=query, matches=())
        base, qualifier = self._split_qualifier(spoken)
        matches: list[PlaceMatch] = []
        for place in self.places:
            score, reason = self._score(place, base, qualifier, spoken)
            if score > 0:
                matches.append(PlaceMatch(place=place, score=score, reason=reason))
        matches.sort(key=lambda match: (-match.score, match.place.name, match.place.id))
        return PlaceResolution(query=query, matches=tuple(matches[:6]))

    @staticmethod
    def _split_qualifier(spoken: str) -> tuple[str, str]:
        for marker in (" in ", " near ", " at ", " on "):
            if marker in spoken:
                base, qualifier = spoken.split(marker, 1)
                if base.strip() and qualifier.strip():
                    return base.strip(), qualifier.strip()
        return spoken, ""

    def _score(
        self, place: Place, base: str, qualifier: str, spoken: str
    ) -> tuple[float, str]:
        names = [normalize(place.name), *(normalize(alias) for alias in place.aliases)]
        score = 0.0
        reason = ""
        if spoken in names:
            score, reason = 1.0, "exact"
        elif base in names:
            score, reason = 0.98, "exact"
        else:
            for name in names:
                if not name:
                    continue
                if name in base or base in name:
                    score = max(score, 0.86)
                    reason = "name"
                else:
                    ratio = _ratio(name, base)
                    if ratio >= 0.62:
                        score = max(score, 0.45 + 0.4 * ratio)
                        reason = "fuzzy"
            tokens = set(base.split())
            if tokens and place.category and place.category in tokens:
                score = max(score, 0.68)
                reason = reason or "category"

        # A district ("the one on Queen's Road") disambiguates two same-named
        # places. It must not create a match on its own.
        qualifier_text = qualifier or ""
        district = normalize(place.district)
        if qualifier_text and score > 0 and district:
            if district in qualifier_text or qualifier_text in district:
                score += 0.25
            elif set(district.split()) & set(qualifier_text.split()):
                score += 0.15

        # "the MTR station" is a category query, not a name.
        words = set(spoken.split())
        if place.category and place.category in words:
            score += 0.10

        return min(1.5, score), reason

    def choose(self, matches: Iterable[PlaceMatch], text: str) -> Place | None:
        candidates = list(matches)
        if not candidates:
            return None
        spoken = _strip_articles(normalize(text))
        # "the one on Queen's Road" contains the word "one" but is a
        # descriptive choice, not an ordinal. Only explicit forms count.
        ordinal = re.fullmatch(
            r"(?:the )?(first|second|third|fourth|1|2|3|4|one|two|three|four)"
            r"(?: one)?",
            spoken,
        )
        numbered = re.search(
            r"\b(?:number|option|choice)\s+(first|second|third|fourth|1|2|3|4|one|two|three|four)\b",
            spoken,
        )
        ordinal_word = ordinal.group(1) if ordinal else (numbered.group(1) if numbered else None)
        if ordinal_word and ORDINALS.get(ordinal_word, 99) < len(candidates):
            return candidates[ORDINALS[ordinal_word]].place
        best: tuple[float, Place] | None = None
        for match in candidates:
            place = match.place
            haystack = " ".join(
                [
                    normalize(place.name),
                    *(normalize(alias) for alias in place.aliases),
                    normalize(place.district),
                    normalize(place.category),
                ]
            )
            score = _ratio(spoken, haystack)
            if normalize(place.district) and normalize(place.district) in spoken:
                score += 0.5
            if set(spoken.split()) & set(haystack.split()):
                score += 0.10
            if best is None or score > best[0]:
                best = (score, place)
        if best is not None and best[0] >= 0.30:
            return best[1]
        return None


def _ratio(first: str, second: str) -> float:
    # Local difflib-free ratio: token Jaccard plus a prefix bonus. Avoids the
    # import cost and is stable across ASR spacing.
    first_tokens = set(first.split())
    second_tokens = set(second.split())
    if not first_tokens or not second_tokens:
        return 0.0
    overlap = len(first_tokens & second_tokens)
    return overlap / float(len(first_tokens | second_tokens))


@dataclass(frozen=True)
class Node:
    id: str
    x: float
    y: float
    name: str = ""
    floor: int = 0
    lat: float | None = None
    lon: float | None = None


@dataclass(frozen=True)
class Edge:
    a: str
    b: str
    kind: str = "footpath"
    name: str = ""
    distance_m: float | None = None
    floor_change: int = 0

    def other(self, node_id: str) -> str:
        return self.b if node_id == self.a else self.a


@dataclass(frozen=True)
class RouteLeg:
    edge: Edge
    from_node: Node
    to_node: Node
    distance_m: float
    bearing_deg: float
    turn: str
    instruction: str


@dataclass(frozen=True)
class Route:
    start: Node
    goal: Node
    legs: tuple[RouteLeg, ...]
    total_m: float
    place: Place | None = None

    def duration_s(self, speed_mps: float = 1.2) -> float:
        return self.total_m / max(0.4, speed_mps)


class RouteGraph:
    def __init__(self, nodes: Iterable[Node], edges: Iterable[Edge]) -> None:
        self.nodes = {node.id: node for node in nodes}
        self.edges = tuple(edges)
        self._adjacency: dict[str, list[Edge]] = {node_id: [] for node_id in self.nodes}
        for edge in self.edges:
            if edge.a not in self.nodes or edge.b not in self.nodes:
                continue
            self._adjacency.setdefault(edge.a, []).append(edge)
            self._adjacency.setdefault(edge.b, []).append(edge)

    def distance(self, edge: Edge) -> float:
        if edge.distance_m is not None:
            return float(edge.distance_m)
        a, b = self.nodes[edge.a], self.nodes[edge.b]
        return math.hypot(b.x - a.x, b.y - a.y)

    def nearest_node(self, x: float, y: float, floor: int | None = None) -> Node | None:
        candidates = [
            node
            for node in self.nodes.values()
            if floor is None or node.floor == floor
        ]
        if not candidates:
            candidates = list(self.nodes.values())
        return min(
            candidates,
            key=lambda node: (node.x - x) ** 2 + (node.y - y) ** 2,
            default=None,
        )

    def route(
        self,
        start_id: str,
        goal_id: str,
        avoid: tuple[str, ...] = (),
        place: Place | None = None,
    ) -> Route | None:
        start = self.nodes.get(start_id)
        goal = self.nodes.get(goal_id)
        if start is None or goal is None:
            return None
        if start_id == goal_id:
            return Route(start=start, goal=goal, legs=(), total_m=0.0, place=place)

        distances: dict[str, float] = {start_id: 0.0}
        previous: dict[str, tuple[str, Edge]] = {}
        heap: list[tuple[float, str]] = [(0.0, start_id)]
        while heap:
            cost, node_id = heapq.heappop(heap)
            if node_id == goal_id:
                break
            if cost > distances.get(node_id, float("inf")):
                continue
            for edge in self._adjacency.get(node_id, []):
                if edge.kind in avoid:
                    continue
                other = edge.other(node_id)
                step = self.distance(edge)
                # Stairs are a real blind-navigation hazard; when a lift route
                # exists, make stairs expensive rather than impossible.
                if edge.kind == "steps":
                    step *= 4.0
                next_cost = cost + step
                if next_cost < distances.get(other, float("inf")):
                    distances[other] = next_cost
                    previous[other] = (node_id, edge)
                    heapq.heappush(heap, (next_cost, other))

        if goal_id not in distances:
            return None
        path_edges: list[Edge] = []
        cursor = goal_id
        while cursor != start_id:
            parent, edge = previous[cursor]
            path_edges.append(edge)
            cursor = parent
        path_edges.reverse()

        legs: list[RouteLeg] = []
        cursor = start_id
        before = 0.0
        for index, edge in enumerate(path_edges):
            other = edge.other(cursor)
            from_node = self.nodes[cursor]
            to_node = self.nodes[other]
            bearing = _bearing(from_node, to_node)
            if index == 0:
                turn = "start"
            elif edge.kind in {"lift", "steps"}:
                turn = "straight"
            else:
                turn = _turn(before, bearing)
            distance = self.distance(edge)
            instruction = self._instruction(
                edge, from_node, to_node, turn, distance, goal, place
            )
            legs.append(
                RouteLeg(
                    edge=edge,
                    from_node=from_node,
                    to_node=to_node,
                    distance_m=distance,
                    bearing_deg=bearing,
                    turn=turn,
                    instruction=instruction,
                )
            )
            before = bearing
            cursor = other
        total = sum(leg.distance_m for leg in legs)
        return Route(start=start, goal=goal, legs=tuple(legs), total_m=total, place=place)

    @staticmethod
    def _instruction(
        edge: Edge,
        from_node: Node,
        to_node: Node,
        turn: str,
        distance: float,
        goal: Node,
        place: Place | None = None,
    ) -> str:
        if edge.kind == "lift":
            if to_node.floor != from_node.floor:
                return f"Take the lift to floor {to_node.floor}."
            return "Take the lift."
        if edge.kind == "steps":
            if to_node.floor != from_node.floor:
                return f"Take the stairs to floor {to_node.floor}."
            return "Take the stairs."
        name = _spoken_path(edge.name or to_node.name or from_node.name)
        if turn == "start":
            text = f"Head {_compass(_bearing(from_node, to_node))} on {name} for {_distance_words(distance)}."
        elif turn == "straight":
            text = f"Continue on {name} for {_distance_words(distance)}."
        else:
            text = (
                f"{turn[:1].upper() + turn[1:]} onto {name} and continue for "
                f"{_distance_words(distance)}."
            )
        if to_node.id == goal.id:
            goal_label = place.name if place is not None else goal.name
            text = f"{text} You will arrive at {goal_label or 'the destination'}."
        return text


class NavState(str, Enum):
    IDLE = "idle"
    ASKING_DESTINATION = "asking_destination"
    CHOOSING = "choosing"
    CONFIRMING = "confirming"
    GUIDING = "guiding"
    ARRIVED = "arrived"


@dataclass(frozen=True)
class NavigationReply:
    text: str
    kind: str = "info"  # question | confirm | route | cue | arrived | error
    choices: tuple[PlaceMatch, ...] = ()


class NavigationSession:
    """The multi-turn route dialogue: resolve -> choose -> confirm -> guide."""

    def __init__(
        self,
        index: PlaceIndex,
        graph: RouteGraph,
        start_node: str = "central_concourse",
        speed_mps: float = 1.2,
        floor_height_m: float = DEFAULT_FLOOR_HEIGHT_M,
        high_floor: int = DEFAULT_HIGH_FLOOR,
        error: str = "",
    ) -> None:
        self.index = index
        self.graph = graph
        self.start_node = start_node
        self.speed_mps = max(0.4, float(speed_mps))
        self.floors = FloorEstimator(
            floor_height_m=floor_height_m,
            high_floor=high_floor,
        )
        self.heading_deg: float | None = None
        self.error = error
        self.state = NavState.IDLE
        self.pending_place: Place | None = None
        self.pending_matches: tuple[PlaceMatch, ...] = ()
        self.route: Route | None = None
        self.leg_index = 0
        self.leg_remaining_m = 0.0
        self._cue_flags: set[str] = set()
        self._last_cue = ""

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        start_node: str | None = None,
        speed_mps: float = 1.2,
        floor_height_m: float = DEFAULT_FLOOR_HEIGHT_M,
        high_floor: int = DEFAULT_HIGH_FLOOR,
    ) -> "NavigationSession":
        path = Path(path)
        if not path.is_file():
            return cls.empty(f"Navigation data is missing: {path.name}")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            nodes = [
                Node(
                    id=item["id"],
                    x=float(item.get("x", 0.0)),
                    y=float(item.get("y", 0.0)),
                    name=item.get("name", ""),
                    floor=int(item.get("floor", 0)),
                    lat=item.get("lat"),
                    lon=item.get("lon"),
                )
                for item in data.get("nodes", [])
            ]
            edges = [
                Edge(
                    a=item["a"],
                    b=item["b"],
                    kind=item.get("kind", "footpath"),
                    name=item.get("name", ""),
                    distance_m=item.get("distance_m"),
                    floor_change=int(item.get("floor_change", 0)),
                )
                for item in data.get("edges", [])
            ]
            places = [
                Place(
                    id=item["id"],
                    name=item["name"],
                    aliases=tuple(item.get("aliases", ())),
                    district=item.get("district", ""),
                    category=item.get("category", ""),
                    node=item.get("node", ""),
                    floor=int(item.get("floor", 0)),
                    lat=item.get("lat"),
                    lon=item.get("lon"),
                )
                for item in data.get("places", [])
            ]
            session = cls(
                PlaceIndex(places),
                RouteGraph(nodes, edges),
                start_node=start_node or data.get("start_node", "central_concourse"),
                speed_mps=speed_mps,
                floor_height_m=floor_height_m,
                high_floor=high_floor,
            )
            ground = data.get("ground_altitude_m")
            if ground is not None:
                session.calibrate_ground(float(ground))
            return session
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return cls.empty(f"Navigation data is unreadable: {exc}")

    @classmethod
    def empty(cls, error: str = "Navigation is not available.") -> "NavigationSession":
        return cls(PlaceIndex(()), RouteGraph((), ()), error=error)

    # ------------------------------------------------------------- properties

    @property
    def awaiting(self) -> bool:
        return self.state in {
            NavState.ASKING_DESTINATION,
            NavState.CHOOSING,
            NavState.CONFIRMING,
        }

    @property
    def guiding(self) -> bool:
        return self.state is NavState.GUIDING and self.route is not None

    @property
    def current_leg(self) -> RouteLeg | None:
        if self.route is None or not self.route.legs:
            return None
        return self.route.legs[min(self.leg_index, len(self.route.legs) - 1)]

    def remaining_m(self) -> float:
        if self.route is None:
            return 0.0
        rest = sum(leg.distance_m for leg in self.route.legs[self.leg_index + 1 :])
        return max(0.0, self.leg_remaining_m + rest)

    def status_line(self) -> str:
        if self.state is NavState.ARRIVED and self.pending_place:
            return f"arrived: {self.pending_place.name}"
        if not self.guiding or self.pending_place is None:
            return "ready"
        return (
            f"walking to {self.pending_place.name}: "
            f"{_distance_words(self.remaining_m())}, "
            f"{_minutes_text(self.remaining_m() / self.speed_mps)}"
        )

    # ------------------------------------------------------------- altitude

    def set_altitude(
        self,
        altitude_m: float | AltitudeReading | None,
        accuracy_m: float | None = None,
    ) -> FloorState:
        if isinstance(altitude_m, AltitudeReading):
            reading = altitude_m
        elif altitude_m is None:
            reading = None
        else:
            reading = AltitudeReading(altitude_m=altitude_m, accuracy_m=accuracy_m)
        return self.floors.observe(reading)

    def set_heading(self, heading_deg: float | None) -> None:
        self.heading_deg = None if heading_deg is None else heading_deg % 360.0

    def floor_advice(self) -> str:
        place = self.pending_place
        uses_lift = bool(
            self.route and any(leg.edge.kind == "lift" for leg in self.route.legs)
        )
        return floor_advice(
            self.floors.state(),
            place.floor if place is not None else 0,
            uses_lift,
            start_floor=self.route.start.floor if self.route else 0,
        )

    def calibrate_ground(self, altitude_m: float) -> FloorState:
        self.floors.calibrate(altitude_m)
        return self.floors.state()

    def set_motion(self, motion: VerticalMotion) -> FloorState:
        return self.floors.observe_motion(motion)

    def set_floor_override(self, floor: int, confidence: float = 0.8) -> FloorState:
        """An OCR floor sign is an absolute observation; trust it over drift."""
        self.floors.override_floor(floor, confidence)
        return self.floors.state()

    def motion_advice(self) -> str:
        return motion_advice(self.floors.state().motion)

    # ------------------------------------------------------------- dialogue

    def begin(self, query: str) -> NavigationReply:
        if self.error or not len(self.index):
            self.state = NavState.IDLE
            return NavigationReply(self.error or "Navigation is not available.", "error")
        query = (query or "").strip()
        if not query:
            self.state = NavState.ASKING_DESTINATION
            return NavigationReply("Where would you like to go?", "question")

        resolution = self.index.resolve(query)
        if not resolution.matches:
            self.state = NavState.IDLE
            return NavigationReply(
                f"I couldn't find {query} in the route map.", "error"
            )
        if resolution.ambiguous:
            # Only a tie is ordered by distance; a unique best match keeps its
            # score order so "Central" is the station, not the nearest exit.
            matches = self._order_matches(resolution.matches)
            self.state = NavState.CHOOSING
            self.pending_matches = matches
            return self._choice_question(matches)
        return self._confirm(resolution.matches[0].place)

    def _order_matches(self, matches: tuple[PlaceMatch, ...]) -> tuple[PlaceMatch, ...]:
        start = self.graph.nodes.get(self.start_node)
        if start is None:
            return matches

        def distance(match: PlaceMatch) -> float:
            node = self.graph.nodes.get(match.place.node)
            if node is None:
                return float("inf")
            return math.hypot(node.x - start.x, node.y - start.y)

        return tuple(sorted(matches, key=lambda match: (distance(match), -match.score)))

    def _choice_question(self, matches: tuple[PlaceMatch, ...]) -> NavigationReply:
        names = [match.place.label for match in matches[:3]]
        if len(names) == 1:
            return self._confirm(matches[0].place)
        joined = (
            f"{names[0]} or {names[1]}"
            if len(names) == 2
            else ", ".join(names[:-1]) + " or " + names[-1]
        )
        same_name = len({match.place.name for match in matches[:3]}) == 1
        subject = (
            f"called {matches[0].place.name}" if same_name else "matching that"
        )
        text = f"I found {len(matches)} places {subject}. Which one: {joined}?"
        return NavigationReply(text, "question", matches)

    def _confirm(self, place: Place) -> NavigationReply:
        self.pending_place = place
        self.pending_matches = ()
        self.state = NavState.CONFIRMING
        return NavigationReply(
            f"Did you mean {place.label}? Say yes to start, or no to cancel.",
            "confirm",
        )

    def handle(self, text: str) -> NavigationReply | None:
        spoken = normalize(text)
        if not spoken:
            return None
        if self.state is NavState.ASKING_DESTINATION:
            if spoken in NO_WORDS:
                self._reset()
                return NavigationReply("Route cancelled.", "info")
            return self.begin(text)
        if self.state is NavState.CHOOSING:
            if spoken in NO_WORDS:
                self._reset()
                return NavigationReply("Route cancelled.", "info")
            place = self.index.choose(self.pending_matches, text)
            if place is None:
                return NavigationReply(
                    "Say the first or second one, or the district.", "question"
                )
            return self._confirm(place)
        if self.state is NavState.CONFIRMING:
            first = spoken.split()[0]
            if spoken in YES_WORDS or first in YES_WORDS:
                return self.start()
            if spoken in NO_WORDS or first in NO_WORDS:
                self._reset()
                return NavigationReply("Route cancelled.", "info")
            return NavigationReply("Say yes to start, or no to cancel.", "question")
        if self.state is NavState.GUIDING:
            if any(word in spoken for word in ("repeat", "again", "say that")):
                return NavigationReply(self.current_instruction(), "cue")
            if any(phrase in spoken for phrase in ("how far", "how much further", "distance left")):
                return NavigationReply(self._distance_reply(), "info")
            if "where am i" in spoken or "where are we" in spoken:
                return NavigationReply(self._position_reply(), "info")
            if spoken in NO_WORDS:
                self._reset()
                return NavigationReply("Route cancelled.", "info")
        return None

    def start(self) -> NavigationReply:
        if self.pending_place is None:
            self.state = NavState.IDLE
            return NavigationReply("Where would you like to go?", "question")
        place = self.pending_place
        route = self.graph.route(
            self.start_node,
            place.node,
            avoid=("steps",),
            place=place,
        ) or self.graph.route(self.start_node, place.node, place=place)
        if route is None:
            self._reset()
            return NavigationReply(
                f"I can't find a walking route to {place.name}.", "error"
            )
        self.route = route
        self.leg_index = 0
        self.leg_remaining_m = route.legs[0].distance_m if route.legs else 0.0
        self._cue_flags.clear()
        self.state = NavState.GUIDING
        if not route.legs:
            self.state = NavState.ARRIVED
            return NavigationReply(f"You are already at {place.name}.", "arrived")

        first = route.legs[0]
        text = (
            f"Route to {place.name}, about {int(round(route.total_m / 5) * 5)} metres, "
            f"roughly {_minutes_text(route.total_m / self.speed_mps)}. "
            f"{first.instruction}"
        )
        uses_lift = any(leg.edge.kind == "lift" for leg in route.legs)
        advice = floor_advice(
            self.floors.state(),
            place.floor,
            uses_lift,
            start_floor=route.start.floor,
        )
        if advice:
            text = f"{advice} {text}"
        if self.heading_deg is not None:
            delta = (first.bearing_deg - self.heading_deg + 540.0) % 360.0 - 180.0
            if abs(delta) > 30.0:
                side = "right" if delta > 0 else "left"
                text = f"Turn {side} to face {_compass(first.bearing_deg)}. {text}"
        self._last_cue = text
        return NavigationReply(text, "route")

    def cancel(self) -> None:
        self._reset()

    def _reset(self) -> None:
        self.state = NavState.IDLE
        self.pending_place = None
        self.pending_matches = ()
        self.route = None
        self.leg_index = 0
        self.leg_remaining_m = 0.0
        self._cue_flags.clear()
        self._last_cue = ""

    # ------------------------------------------------------------- movement

    def tick(self, seconds: float) -> NavigationReply | None:
        if not self.guiding or seconds <= 0:
            return None
        return self.advance(self.speed_mps * seconds)

    def advance(self, metres: float) -> NavigationReply | None:
        if not self.guiding or metres <= 0:
            return None
        assert self.route is not None
        remaining_step = float(metres)
        cue: NavigationReply | None = None
        suppress_immediate = False
        while remaining_step > 0 and self.state is NavState.GUIDING:
            if self.leg_remaining_m > remaining_step:
                self.leg_remaining_m -= remaining_step
                if cue is None:
                    cue = self._cue_for_current_leg()
                break
            # Consume the rest of this leg. Any leftover distance belongs to
            # the next leg; a long step must not silently lose it.
            remaining_step -= self.leg_remaining_m
            self.leg_remaining_m = 0.0
            if self.leg_index + 1 >= len(self.route.legs):
                self.state = NavState.ARRIVED
                text = f"You have arrived at {self._goal_name()}."
                self._last_cue = text
                return NavigationReply(text, "arrived")
            previous = self.route.legs[self.leg_index]
            announced_turn = "now" in self._cue_flags
            self.leg_index += 1
            self.leg_remaining_m = self.route.legs[self.leg_index].distance_m
            self._cue_flags.clear()
            if cue is not None:
                continue
            if announced_turn:
                # "Turn right now onto X" was already spoken; do not repeat a
                # long leg instruction one tick later.
                suppress_immediate = True
                continue
            if previous.turn in {"straight", "start"}:
                # New leg, new cue budget. Without this, the previous leg's
                # "pre" flag suppresses the next leg's pre-turn warning.
                text = self.route.legs[self.leg_index].instruction
                self._last_cue = text
                cue = NavigationReply(text, "cue")
            else:
                # The turn cue already named the new path.
                suppress_immediate = True
        if cue is not None:
            return cue
        if suppress_immediate:
            return None
        return self._cue_for_current_leg()

    def _cue_for_current_leg(self) -> NavigationReply | None:
        leg = self.current_leg
        if leg is None:
            return None
        if leg.edge.kind == "lift":
            if self.leg_remaining_m <= 1.5 and "lift-now" not in self._cue_flags:
                self._cue_flags.add("lift-now")
                return NavigationReply("Take the lift now.", "cue")
            return None
        if leg.edge.kind == "steps":
            if self.leg_remaining_m <= 1.5 and "steps-now" not in self._cue_flags:
                self._cue_flags.add("steps-now")
                return NavigationReply("Take the stairs now.", "cue")
            return None

        next_leg = (
            self.route.legs[self.leg_index + 1]
            if self.route and self.leg_index + 1 < len(self.route.legs)
            else None
        )
        is_final = next_leg is None
        pre = min(8.0, max(3.0, leg.distance_m * 0.3))
        if self.leg_remaining_m <= pre and "pre" not in self._cue_flags:
            self._cue_flags.add("pre")
            if is_final:
                return NavigationReply(
                    f"In about {_distance_words(self.leg_remaining_m)}, "
                    f"you will arrive at {self._goal_name()}.",
                    "cue",
                )
            if next_leg.edge.kind == "lift":
                return NavigationReply(
                    f"The lift is in about {_distance_words(self.leg_remaining_m)}.",
                    "cue",
                )
            if next_leg.edge.kind == "steps":
                return NavigationReply(
                    f"The stairs are in about {_distance_words(self.leg_remaining_m)}.",
                    "cue",
                )
            if next_leg.turn in {"straight", "start"}:
                return NavigationReply(
                    f"In about {_distance_words(self.leg_remaining_m)}, "
                    f"continue onto {self._name_of(self.leg_index + 1)}.",
                    "cue",
                )
            return NavigationReply(
                f"In about {_distance_words(self.leg_remaining_m)}, "
                f"{next_leg.turn} onto {self._name_of(self.leg_index + 1)}.",
                "cue",
            )
        if self.leg_remaining_m <= 1.5 and "now" not in self._cue_flags:
            self._cue_flags.add("now")
            if is_final:
                return None
            if next_leg.turn in {"straight", "start"}:
                return None
            turn = next_leg.turn[:1].upper() + next_leg.turn[1:]
            return NavigationReply(
                f"{turn} now onto {self._name_of(self.leg_index + 1)}.", "cue"
            )
        return None

    def _name_of(self, index: int) -> str:
        if self.route is None or index >= len(self.route.legs):
            return "the path"
        leg = self.route.legs[index]
        return _spoken_path(leg.edge.name or leg.to_node.name)

    def _goal_name(self) -> str:
        if self.pending_place is not None:
            return self.pending_place.name
        if self.route is not None:
            return self.route.goal.name or "the destination"
        return "the destination"

    def current_instruction(self) -> str:
        if self.route is None:
            return "No route is active."
        leg = self.current_leg
        if leg is None:
            return f"You have arrived at {self._goal_name()}."
        text = leg.instruction
        if self.leg_remaining_m < leg.distance_m:
            text = (
                f"Continue for {_distance_words(self.leg_remaining_m)}, "
                f"then {leg.turn}."
                if leg.turn not in {"start", "straight"}
                else f"Continue for {_distance_words(self.leg_remaining_m)} on "
                f"{self._name_of(self.leg_index)}."
            )
        return text

    def _distance_reply(self) -> str:
        if self.route is None:
            return "No route is active."
        remaining = self.remaining_m()
        return (
            f"{_distance_words(remaining).capitalize()}, roughly "
            f"{_minutes_text(remaining / self.speed_mps)}, "
            f"and about {_steps(remaining)} steps."
        )

    def _position_reply(self) -> str:
        if self.route is None:
            return "No route is active."
        leg = self.current_leg
        if leg is None:
            return f"You have arrived at {self._goal_name()}."
        return (
            f"You are on {self._name_of(self.leg_index)}, "
            f"{_distance_words(self.leg_remaining_m)} from the next turn."
        )
