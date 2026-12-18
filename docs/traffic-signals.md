<!-- Author: David Li, SISHK -->

# Traffic signals — data and safety policy

Goal: tell a blind pedestrian what a signal *looks like* and warn about
conflicts, without ever claiming that it is safe to cross. The crossing decision
stays with the person, the tactile/audible signal and the cane.

This note covers the classifier that reads a signal head. Approaching-vehicle
warnings (YOLO11n + closing speed) and route guidance are separate.

## Do not train and ship in one step

`sample_photos/traffic_signs/` currently holds ten images: seven usable signal
examples, two watermarked stock photos and one app screenshot. That is enough to
define the classes and smoke-test the tooling, **not** enough to train a model
that should be relied on.

Counts in the current set:

| Class | Examples | Notes |
| --- | --- | --- |
| `pedestrian_green` | 1 | Green walking man lit. |
| `pedestrian_red` | 1 | Red standing man lit at night; two heads in the frame. |
| `vehicle_red` | 4 | Includes `TL2.jpg` (two red aspects) and a small distant head. |
| `vehicle_green` | 2 | Both are stock/watermarked, so **zero usable** training examples. |
| `tram_amber` | 1 | Illuminated “T”; confirm the family before using it. |
| `not_signal` | 1 | UI screenshot; not data. |

The manifest (`sample_photos/traffic_signs/manifest.csv`) records a reviewed box
for every usable image. Rows marked `DO NOT TRAIN` are intentionally skipped by
`tools/label_signals.py`.

## Two stages, not one model

1. **Detector** — find a signal head in the frame. Start with YOLO11n's COCO
   `traffic light` class plus an HSV/contour proposal for pedestrian housings;
   label the misses. A dedicated detector can replace this later.
2. **Classifier** — read the crop into one of eight classes. A 2.5M-parameter
   MobileNetV3-Small at 224×224 is enough for the first version.

Why two stages: the state classifier needs a tight crop, and a single detector
with `pedestrian_red` / `vehicle_green` classes confuses "the housing is red"
with "the red lens is lit".

## Label schema

```
kind:  pedestrian | vehicle | tram | arrow | other | not_signal
state: red | amber | green | off | unknown
box:   the signal head, not the whole pole
```

Flat classifier classes for v1:

```
pedestrian_red, pedestrian_green, pedestrian_off,
vehicle_red, vehicle_green, vehicle_amber,
other_signal, not_signal
```

Rules:

- `box` covers the **housing**, including unlit lenses. This gives the model
  the context that distinguishes a lit lens from a red shop sign.
- `state` describes the **lit** lens. If no lens is clearly lit, use `off` or
  `unknown`; do not infer from the housing colour.
- A red “no entry” / “no left turn” disc is `not_signal`, not `vehicle_red`.
  In the manifest, write it as `kind=negative, label=not_signal` so the helper
  treats it as a trainable hard negative. `kind=not_signal` with no box marks a
  non-data file (the UI screenshot) and is skipped.
- A vehicle signal is **context**, not proof that the pedestrian may cross:
  turning traffic can still move on a red vehicle light.
- One row per source image unless a frame contains two separate heads; then use
  one row per crop with the same `file` and different boxes.

## Safety policy (non-negotiable)

- **Abstain is a valid answer.** “I can't see the signal clearly” is better than
  a confident wrong colour.
- **Asymmetric thresholds.** A false “green” is dangerous; a false “red” is only
  annoying. Starting point: `green >= 0.90`, `red >= 0.50`, everything else
  `unknown`. Calibrate on held-out data.
- **Temporal gate.** Require the same state for ~0.5 s across several frames
  before speaking. One frame must never trigger “green”.
- **Never say “safe to cross”.** Report observations: “the pedestrian light
  looks red”, “I can see a green walking man”, “I can't confirm the signal”.
- **Alerts pre-empt guidance.** Imminent traffic > path obstacle > navigation
  cue > answer. STOP silences all of them.
- **Do not use the vehicle light as permission.** “The cars have a red light” is
  not “you may cross”.

## Data collection targets

Minimum useful first model:

- 300–500 crops per pedestrian class (`red`, `green`, `off/unknown`).
- 300+ per vehicle class if vehicle context is used.
- 200+ hard negatives (`not_signal`).

Conditions to cover:

- day, dusk, night, rain, wet-road reflections, backlight and glare;
- 2–15 m distance, off-axis angles, small heads;
- partial occlusion by people, umbrellas, poles, buses;
- HK housing variants: two-lens pedestrian heads, countdown displays, arrow
  heads, the “T” type, older units;
- hard negatives: tail lights, brake lights, red neon, red/green shop signs,
  pedestrian icons printed on signs, traffic cones, red lanterns.

Split by scene/location/date, never by random frame. The helper groups all
crops from one source file into the same split.

## Training recipe

- Input 224×224, ImageNet-pretrained MobileNetV3-Small or EfficientNet-Lite0.
- Freeze the backbone, train the head; then unfreeze at a low learning rate.
- Class weights or focal loss for the rare pedestrian classes.
- Temperature-scale the logits before choosing thresholds.
- Augment brightness, contrast, blur, rain, JPEG and perspective. **Do not**
  hue-rotate red↔green, and do not horizontally flip if arrow classes are added.
- Report a confusion matrix. The safety metric is
  `P(predicted green | actually red or unknown)`, not overall accuracy.
- Keep a held-out HK test set that no team member has tuned against.

## Integration contract

- The classifier lives behind a protocol in `adapters/detection/traffic.py`
  (to be added) with an `Unavailable` fallback and a fake for tests.
- Output is `SignalReading(kind, state, confidence, box)`; the policy layer in
  `domain/traffic.py` applies the temporal gate and thresholds. No UI or
  `Assistant` code interprets raw logits.
- The model is optional: `tools/fetch_models.py --traffic` and a
  `package_models.py` profile. The default bundle stays at ~169 MB.
- Licence and provenance go in `src/assets/models/README.md`.

## Tooling

```
# 1. propose/review boxes and write crops + manifest_auto.csv
python tools/label_signals.py --auto

# 2. review crops/manifest_auto.csv (labels, boxes, licence)

# 3. deterministic label-stratified train/val folders
python tools/label_signals.py --split

# one manual crop
python tools/label_signals.py --file 16b_n.jpg --rect 50,0,200,326
```

`--auto` is an HSV proposal, not a detector. It can pick a red prohibition sign
or a reflection instead of the lamp; the reviewed boxes in `manifest.csv` are
what `--split` should use. Rows with `DO NOT TRAIN` are skipped.

## Open questions

- Is the “T” signal a tram signal, and should it be its own class?
- Do HK pedestrian signals include a countdown variant in the demo area?
- Should vehicle signals be read at all, or only pedestrian heads?
- Which crossing has an audible/tactile signal to use as ground truth for
  evaluating the camera?
