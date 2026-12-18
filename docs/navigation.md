<!-- Author: David Li, SISHK -->

# Navigation — routes, floors, heading and turn cues

Status: **OSM-derived Central (Hong Kong) pedestrian graph**, with place
disambiguation, turn cues, a barometer floor policy and a magnetometer heading.
It is not a live router: the graph is a snapshot and does not know about
closures, temporary works or lift outages.

## What works now

Ask in ordinary language:

- “Take me to Central”
- “I want to go to 7-Eleven”
- “How do I get to IFC?”
- “Which MTR station is nearest?” (still asks which station)

Flow:

```
destination ─► place index ─► one match?  ─yes─► "Did you mean X? Say yes."
                                  │no
                                  └─► "Which one: A or B?" ─► yes ─► route
route ─► first instruction ─► 8 m before turn ─► "in about 8 m, turn right onto X"
      └─► 1.5 m before turn ─► "turn right now onto X" ─► arrival
```

While guiding:

- “repeat” / “say that again”
- “how far” / “how much further”
- “where am I”
- “stop”, “cancel”, “no” → ends the route

Other questions still work: “what floor am I on?”, “what does the sign say?”,
“what is in front of me?” are not swallowed by the route dialogue.

A route instruction is deliberately short. Generic OSM ways are spoken as
“the footpath” rather than “Footway”. The pre-cue names the next path; the
“turn now” cue repeats only the turn.

## Place disambiguation

The index matches exact names, aliases, category words (“MTR station”, “toilet”)
and district qualifiers. Two places with the same name are a question, not a
guess:

> “I found 2 places called 7-Eleven. Which one: 7-Eleven, Wellington Street or
> 7-Eleven, Des Voeux Road Central?”

Answers accepted: “the first one”, “number two”, “the one on Wellington
Street”, or the place name. Candidates are ordered by distance from the current
start node, so “the first one” is the nearest plausible option.

## The route graph

`src/assets/navigation/hk_central.json` is generated from an
**OpenStreetMap** pedestrian extract of Central:

- 2,182 nodes and 2,961 edges after merging coincident nodes and contracting
  degree-2 OSM shape points;
- footways, pedestrian streets, steps, crossings and walkable streets;
- places: Central MTR, Exit A, Statue Square, IFC Mall, Exchange Square Bus
  Terminus, two 7-Elevens, Admiralty MTR, and IFC Mall Level 1;
- one accessibility connector for a real OSM elevator near IFC (the graph does
  not invent indoor floor plans);
- start node at Central Station Exit A (Pedder Street).

Data: **© OpenStreetMap contributors, ODbL 1.0**. See
`src/assets/navigation/README.md` for the exact Overpass queries and the
generator command. The JSON keeps the attribution and licence fields.

The JSON contract:

```json
{
  "start_node": "n288382081",
  "ground_altitude_m": 4.0,
  "nodes": [{"id": "n1", "lat": 22.28, "lon": 114.15,
             "x": 0.0, "y": 0.0, "name": "", "floor": 0}],
  "edges": [{"a": "n1", "b": "n2", "kind": "footpath",
             "name": "Pedder Street", "distance_m": 42.1}],
  "places": [{"id": "central_mtr", "name": "Central MTR Station",
              "aliases": ["Central"], "district": "Central",
              "category": "mtr", "node": "n1", "floor": 0,
              "lat": 22.28, "lon": 114.15}]
}
```

Edge `kind` values: `footpath`, `crossing`, `steps`, `lift`, `escalator`.
The planner prefers lift routes over steps when both exist. A `lift` edge
carries `floor_change`; the instruction becomes “Take the lift to floor 1.”

## Heading

The compass is a **tilt-compensated magnetometer**:

- `ft.Magnetometer` provides the magnetic field; `ft.Accelerometer` provides
  gravity for roll/pitch compensation.
- `domain/heading.py` projects the magnetic vector onto the horizontal plane,
  applies the Hong Kong declination (default −2.5°) and a user offset, then
  feeds a circular filter (350° and 10° average to 0°, not 180°).
- `Assistant.set_heading()` passes the filtered heading to
  `NavigationSession`; route start then says “Turn left to face east” when the
  first bearing is more than 30° away from where the user is facing.
- Desktop has no magnetometer; the route still gives compass/path instructions
  and the simulated walker remains available.

Calibrate with the Settings “Compass offset” slider if turns are consistently
mirrored. A magnetic heading is not a substitute for a tactile/audible crossing
signal.

## Altitude and floors

The useful sensor is a **barometer**, not a vision model. Flet exposes
`ft.Barometer`; the UI calls `Assistant.set_pressure(hPa)`. Pressure is
converted with the ISA formula (`pressure_to_altitude`) and median-filtered.

The map carries an approximate `ground_altitude_m`; for a real building,
recalibrate at street level with `Assistant.calibrate_ground()` or set the
building's ground altitude. Without a ground reference the band is `UNKNOWN`,
and the app does **not** claim a floor.

Advice rules:

| State | Destination | Advice |
| --- | --- | --- |
| High floor, street-level destination | floor 0 | “You are about 4 floors up. Go down to the ground floor first, and ask where the lift or exit is.” |
| High floor, upper-floor destination | floor 1, lift route | “You are on floor 4. Go down to floor 0, then take the lift to floor 1.” |
| Floor unknown, upper-floor destination | floor 1, lift route | “The route uses the lift. Ask where it is.” |
| Ground/unknown, street-level destination | floor 0 | no floor advice |

Floor changes use a 0.8 m hysteresis band so a lift door or a pressure gust
does not flicker the estimate. A reading with accuracy worse than 15 m is
ignored. `Assistant.read_floor_sign()` can correct the estimate from an OCR
floor sign (see `docs/motion-and-ocr.md`).

### Why not a satellite model?

The suggested `AmmarAlmzayek/dfc2023-crosscity-bins-e2s0` is a **building-height
model**: it predicts a normalized digital surface model (roof height above the
ground) from a 512×512 **satellite** tile, 0–200 m per pixel. It is useful for
mapping building heights, not for knowing which floor the wearer is on. It also
needs PyTorch + CUDA + the project code, not ONNX Runtime, and its own card says
“not for safety decisions”. It is rejected for runtime.

The research baseline is differential barometry: sub-metre vertical error and
reliable floor detection from a phone barometer. The optional TinyHAR-style
motion classifier and PP-OCR floor-sign reader are documented in
`docs/motion-and-ocr.md`.

## Settings

| Setting | Default | Meaning |
| --- | --- | --- |
| `nav_speed_mps` | 1.2 | Walking speed used for minutes and the demo walker. |
| `nav_simulate_walk` | `False` | Advance from elapsed time; enable for a laptop demo, leave off on a phone. |
| `nav_floor_height_m` | 3.0 | Floor-to-floor height for the barometer estimate. |
| `nav_high_floor` | 3 | Floor at which “go down first” advice starts. |
| `nav_declination_deg` | −2.5 | Magnetic declination for true north (Hong Kong). |
| `nav_heading_offset_deg` | 0.0 | User compass calibration; Settings has a slider. |
| `nav_step_length_m` | 0.7 | Metres per detected footfall when GPS is unavailable. |
| `motion_backend` | `auto` | TinyHAR when its bundle exists, else the rule classifier. |
| `ocr_backend` | `auto` | RapidOCR/PP-OCR when installed, else unavailable. |

## Limitations and safety

- The graph is an **OSM snapshot**, not live. It does not know about closures,
  temporary works, private access or lift outages.
- Indoor coverage is limited to the OSM surface network plus the IFC elevator
  connector; there is no full indoor floor-plan routing.
- There is no GPS yet. Enable `nav_simulate_walk` for a laptop demo; with it
  off, the phone accelerometer detects footfalls
  and advances by `nav_step_length_m` per step. This is a coarse distance
  estimate, not dead reckoning.
- OSM is © OpenStreetMap contributors, ODbL 1.0. Keep the attribution if you
  redistribute the graph.
- The app never says a crossing is safe. Route guidance is not a substitute for
  a cane, guide dog, tactile paving or audible crossing signals.
- The floor advice is conservative: unknown floor means silence, not a guess.

## Tests

`tests/test_navigation.py` covers real place resolution, duplicate names,
district choice, lift routing, turn/arrival cues, cancellation and floor
advice. `tests/test_heading.py` covers the tilt-compensated compass and circular
filter. `tests/test_assistant.py` covers the multi-turn confirmation, heading
integration and STOP cancellation.
