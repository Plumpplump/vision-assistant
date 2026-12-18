#!/usr/bin/env python3
# Author: David Li, SISHK

"""Build the bundled pedestrian graph from a raw OpenStreetMap extract.

The runtime never talks to Overpass. Fetch the raw data once, then run this
script to produce ``src/assets/navigation/hk_central.json``.

Overpass queries used (Central, Hong Kong):

    [out:json][timeout:60];
    way["highway"~"footway|pedestrian|steps|path|living_street|residential|service|unclassified|tertiary|secondary|primary"](22.2790,114.1540,22.2860,114.1660);
    out body; >; out skel qt;

    [out:json][timeout:30];
    (
      node["railway"="subway_entrance"](22.2790,114.1540,22.2860,114.1660);
      node["highway"="elevator"](22.2790,114.1540,22.2860,114.1660);
      node["shop"~"convenience|supermarket"](22.2790,114.1540,22.2860,114.1660);
    );
    out center;

    python tools/build_osm_graph.py \
      --ways raw/central_ways.json \
      --pois raw/central_pois.json \
      --out src/assets/navigation/hk_central.json

OSM data is © OpenStreetMap contributors, ODbL 1.0. The generated JSON keeps
the attribution fields; keep them if you redistribute the file.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict, deque
from pathlib import Path

LAT0, LON0 = 22.2818123, 114.1572702
METRES_PER_DEG_LAT = 110_540.0
METRES_PER_DEG_LON = 111_320.0 * math.cos(math.radians(LAT0))

HIGHWAYS = {
    "footway",
    "pedestrian",
    "steps",
    "path",
    "living_street",
    "residential",
    "service",
    "unclassified",
    "tertiary",
    "secondary",
    "primary",
    "tertiary_link",
    "secondary_link",
    "primary_link",
}
EDGE_PRIORITY = {
    "steps": 0,
    "crossing": 1,
    "footpath": 2,
    "elevator": 3,
}
SKIP_ACCESS = {"no", "private", "customers"}


def english_name(tags: dict[str, str]) -> str:
    for key in ("name:en", "name:en-GB", "official_name:en"):
        value = tags.get(key)
        if value:
            return value.strip()
    name = tags.get("name", "")
    latin = re.sub(r"[^\x00-\x7F]+", " ", name)
    latin = re.sub(r"\s+", " ", latin).strip()
    if len(latin) >= 2:
        return latin
    highway = tags.get("highway", "path").replace("_", " ")
    return highway.title()


def to_xy(lat: float, lon: float) -> tuple[float, float]:
    return (
        (lon - LON0) * METRES_PER_DEG_LON,
        (lat - LAT0) * METRES_PER_DEG_LAT,
    )


def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6_371_000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = phi2 - phi1
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    )
    return 2 * radius * math.asin(math.sqrt(a))


def contract_chains(edge_map: dict[tuple[str, str], dict]) -> dict[tuple[str, str], dict]:
    """Merge degree-2 nodes that stay on the same named path.

    Without this, every OSM shape point becomes a "turn" and the app speaks a
    new instruction every few metres. Nodes where the path name or kind changes
    (or where three paths meet) are kept.
    """
    node_edges: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for key, edge in edge_map.items():
        node_edges[edge["a"]].add(key)
        node_edges[edge["b"]].add(key)

    changed = True
    while changed:
        changed = False
        for node, keys in list(node_edges.items()):
            if len(keys) != 2:
                continue
            first_key, second_key = tuple(keys)
            first, second = edge_map.get(first_key), edge_map.get(second_key)
            if first is None or second is None:
                continue
            if first["kind"] != second["kind"] or first["kind"] == "lift":
                continue
            if first["name"] != second["name"]:
                continue
            a = first["b"] if first["a"] == node else first["a"]
            b = second["b"] if second["a"] == node else second["a"]
            if a == b:
                continue
            node_edges[a].discard(first_key)
            node_edges[b].discard(second_key)
            del edge_map[first_key]
            del edge_map[second_key]
            new_key = tuple(sorted((a, b)))
            edge_map[new_key] = {
                "a": new_key[0],
                "b": new_key[1],
                "kind": first["kind"],
                "name": first["name"],
                "distance_m": round(
                    float(first["distance_m"]) + float(second["distance_m"]), 2
                ),
            }
            node_edges[a].add(new_key)
            node_edges[b].add(new_key)
            node_edges.pop(node, None)
            changed = True
            break
    return edge_map


def load_raw(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def build(ways_data: dict, pois_data: dict) -> dict:
    coords: dict[int, tuple[float, float]] = {}
    for element in ways_data.get("elements", []):
        if element["type"] == "node":
            coords[element["id"]] = (element["lat"], element["lon"])

    # Merge OSM nodes that sit on the same coordinate. Separate ways often
    # touch without sharing a node; 5 decimals is about one metre.
    merged: dict[tuple[float, float], str] = {}
    node_latlon: dict[str, tuple[float, float]] = {}
    node_floor: dict[str, int] = {}

    def node_id(osm_id: int) -> str | None:
        if osm_id not in coords:
            return None
        lat, lon = coords[osm_id]
        key = (round(lat, 5), round(lon, 5))
        if key not in merged:
            identifier = f"n{osm_id}"
            merged[key] = identifier
            node_latlon[identifier] = (lat, lon)
            node_floor[identifier] = 0
        return merged[key]

    edge_map: dict[tuple[str, str], dict] = {}
    for element in ways_data.get("elements", []):
        if element["type"] != "way":
            continue
        tags = element.get("tags", {}) or {}
        highway = tags.get("highway")
        if highway not in HIGHWAYS:
            continue
        if tags.get("area") == "yes":
            continue
        if (tags.get("access") or "").lower() in SKIP_ACCESS:
            continue
        if (tags.get("foot") or "").lower() == "no":
            continue
        way_nodes = element.get("nodes", [])
        ids = [node_id(osm_id) for osm_id in way_nodes]
        if any(identifier is None for identifier in ids):
            continue
        kind = "steps" if highway == "steps" else "footpath"
        if tags.get("footway") == "crossing":
            kind = "crossing"
        name = english_name(tags)
        for first, second in zip(ids, ids[1:]):
            if first is None or second is None or first == second:
                continue
            a, b = sorted((first, second))
            key = (a, b)
            lat1, lon1 = node_latlon[a]
            lat2, lon2 = node_latlon[b]
            edge = {
                "a": a,
                "b": b,
                "kind": kind,
                "name": name,
                "distance_m": round(haversine(lat1, lon1, lat2, lon2), 2),
            }
            previous = edge_map.get(key)
            if previous is None or EDGE_PRIORITY[kind] < EDGE_PRIORITY.get(
                previous["kind"], 99
            ):
                edge_map[key] = edge

    edge_map = contract_chains(edge_map)

    adjacency: dict[str, set[str]] = defaultdict(set)
    for edge in edge_map.values():
        adjacency[edge["a"]].add(edge["b"])
        adjacency[edge["b"]].add(edge["a"])

    # Keep the largest connected component so every place is routable.
    seen: set[str] = set()
    components: list[list[str]] = []
    for start in adjacency:
        if start in seen:
            continue
        queue = deque([start])
        seen.add(start)
        component = []
        while queue:
            current = queue.popleft()
            component.append(current)
            for neighbour in adjacency[current]:
                if neighbour not in seen:
                    seen.add(neighbour)
                    queue.append(neighbour)
        components.append(component)
    keep = set(max(components, key=len)) if components else set()
    edge_map = {
        key: edge
        for key, edge in edge_map.items()
        if edge["a"] in keep and edge["b"] in keep
    }

    def nearest_node(lat: float, lon: float) -> tuple[str | None, float]:
        best: tuple[str | None, float] = (None, float("inf"))
        for identifier in keep:
            nlat, nlon = node_latlon[identifier]
            distance = haversine(lat, lon, nlat, nlon)
            if distance < best[1]:
                best = (identifier, distance)
        return best

    # Real OSM elevators near IFC. Each elevator gets a ground + upper node
    # with a lift edge; this is an accessibility connector, not a guessed
    # building layout.
    lift_nodes: dict[int, str] = {}
    ifc_lat, ifc_lon = 22.2853571, 114.1584653
    for element in pois_data.get("elements", []):
        tags = element.get("tags", {}) or {}
        if tags.get("highway") != "elevator":
            continue
        lat, lon = element.get("lat"), element.get("lon")
        if lat is None or lon is None:
            continue
        if haversine(lat, lon, ifc_lat, ifc_lon) > 160:
            continue
        ground, distance = nearest_node(lat, lon)
        if ground is None or distance > 30:
            continue
        upper = f"lift_{element['id']}_1"
        node_latlon[upper] = (lat, lon)
        node_floor[upper] = 1
        keep.add(upper)
        edge_map[(ground, upper)] = {
            "a": ground,
            "b": upper,
            "kind": "lift",
            "name": "IFC lift",
            "distance_m": 4.0,
            "floor_change": 1,
        }
        lift_nodes[element["id"]] = upper

    places = [
        {
            "id": "central_mtr",
            "name": "Central MTR Station",
            "aliases": ["Central station", "Central MTR", "Central"],
            "district": "Central",
            "category": "mtr",
            "lat": 22.2824897,
            "lon": 114.1575643,
            "floor": 0,
        },
        {
            "id": "central_exit_a",
            "name": "Central Station Exit A",
            "aliases": ["Exit A", "Central Exit A", "Pedder Street exit"],
            "district": "Central",
            "category": "exit",
            "lat": 22.2818123,
            "lon": 114.1572702,
            "floor": 0,
        },
        {
            "id": "statue_square",
            "name": "Statue Square",
            "aliases": ["Statue Square park"],
            "district": "Central",
            "category": "park",
            "lat": 22.2810983,
            "lon": 114.1595412,
            "floor": 0,
        },
        {
            "id": "ifc_mall",
            "name": "IFC Mall",
            "aliases": ["IFC", "International Finance Centre"],
            "district": "Central",
            "category": "mall",
            "lat": 22.2853571,
            "lon": 114.1584653,
            "floor": 0,
        },
        {
            "id": "exchange_square",
            "name": "Exchange Square Bus Terminus",
            "aliases": ["Exchange Square", "bus terminus", "bus stop"],
            "district": "Central",
            "category": "bus",
            "lat": 22.2841277,
            "lon": 114.1590613,
            "floor": 0,
        },
        {
            "id": "seven_des_voeux",
            "name": "7-Eleven",
            "aliases": ["Seven Eleven", "7 Eleven"],
            "district": "Des Voeux Road Central",
            "category": "shop",
            "lat": 22.2855297,
            "lon": 114.1542424,
            "floor": 0,
        },
        {
            "id": "seven_wellington",
            "name": "7-Eleven",
            "aliases": ["Seven Eleven", "7 Eleven"],
            "district": "Wellington Street",
            "category": "shop",
            "lat": 22.282326,
            "lon": 114.1549876,
            "floor": 0,
        },
        {
            "id": "admiralty_mtr",
            "name": "Admiralty MTR Station",
            "aliases": ["Admiralty station", "Admiralty"],
            "district": "Admiralty",
            "category": "mtr",
            "lat": 22.2793029,
            "lon": 114.1650694,
            "floor": 0,
        },
    ]

    for place in places:
        identifier, distance = nearest_node(place["lat"], place["lon"])
        if identifier is None:
            continue
        place["node"] = identifier
        place["snap_m"] = round(distance, 1)
        if distance > 120:
            print(f"warning: {place['name']} snapped {distance:.0f} m to the graph")

    # A lift-accessible upper IFC destination, using the real OSM elevator.
    if lift_nodes:
        upper = next(iter(lift_nodes.values()))
        lat, lon = node_latlon[upper]
        places.append(
            {
                "id": "ifc_level1",
                "name": "IFC Mall Level 1",
                "aliases": ["IFC Level 1", "IFC upper level"],
                "district": "Central",
                "category": "mall",
                "lat": lat,
                "lon": lon,
                "node": upper,
                "floor": 1,
                "snap_m": 0.0,
            }
        )

    start, start_distance = nearest_node(22.2818123, 114.1572702)
    nodes = []
    for identifier in sorted(keep):
        lat, lon = node_latlon[identifier]
        x, y = to_xy(lat, lon)
        nodes.append(
            {
                "id": identifier,
                "lat": round(lat, 7),
                "lon": round(lon, 7),
                "x": round(x, 2),
                "y": round(y, 2),
                "name": "",
                "floor": node_floor.get(identifier, 0),
            }
        )

    return {
        "name": "Hong Kong Central pedestrian network (OpenStreetMap)",
        "note": (
            "Generated by tools/build_osm_graph.py from an OSM extract. "
            "Pedestrian graph only; verify accessibility and closures before travel."
        ),
        "attribution": "© OpenStreetMap contributors",
        "licence": "Open Database License (ODbL) 1.0",
        "source_timestamp": ways_data.get("osm3s", {}).get("timestamp_osm_base", ""),
        "start_node": start,
        "ground_altitude_m": 4.0,
        "nodes": nodes,
        "edges": sorted(edge_map.values(), key=lambda edge: (edge["a"], edge["b"])),
        "places": places,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ways", required=True)
    parser.add_argument("--pois", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    data = build(load_raw(Path(args.ways)), load_raw(Path(args.pois)))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"{len(data['nodes'])} nodes, {len(data['edges'])} edges, "
        f"{len(data['places'])} places -> {out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
