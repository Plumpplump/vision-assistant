<!-- Author: David Li, SISHK -->

# Cityscape, signs and bus-stop/lamp discrimination

The camera sees a city, not only COCO objects. This note covers the
reference-gallery path added for city scenes, general text, and the
bus-stop/lamppost confusion.

## City questions

New `Intent.CITY` phrases include:

- “what city is this?”
- “what city am I in?”
- “is this Hong Kong?”
- “describe the skyline”
- “what buildings are these?”
- “what building is that?”
- “what street is this?”
- “describe this area”

`Assistant._describe_city()` does three things:

1. compares the live frame with the bundled HK reference embeddings
   (MobileCLIP2-S2, `src/assets/vision/`); if the best city/landmark score is
   ≥ 0.72 it starts with “This looks like Hong Kong: …”;
2. asks the VLM for one short city-scene sentence (skyline, buildings, street,
   signs) and tells it not to guess a specific place;
3. runs the bundled PP-OCRv6-small reader and appends up to 140 characters
   of visible text.

It is a description, not a geolocation claim. A specific street or station is
only stated when a readable sign or a landmark reference supports it.

`Intent.SCENE` (“what is in front of me”, “anything in my way”, “what is
obstructing me”) still uses the fast detector list, but when that list contains
only people/cars it appends a reference-gallery city match. The detector does
not see buildings or windows; the city question is the path for those.

## Sign text

The sign harness reads the candidate crop with the bundled PP-OCRv6-small
reader first (`adapters/ocr/rapidocr.py`). If OCR supplies the fields the
question needs (exit letter + destination, route, station, direction), it
answers immediately without loading the VLM. If fields are still missing it
calls SmolVLM2-500M for a short reading and merges any fields it supplies. If
the model answer says it cannot read the sign, `Assistant` still falls back to
OCR text on the whole frame and returns “I can read: …”. All three tiers
degrade gracefully when a model bundle is missing.

## Ocean promenade vs road

`Intent.SURFACE` answers:

- “is this a road?”
- “am I on a promenade?”
- “is this a waterfront?”
- “what am I walking on?”

`_surface_context()` compares the frame with the `promenade` references from
`sample_photos/Ocean Promenade` and the `road` references from the HK street
photos. The general `ReferenceGallery.classify()` returns the best kind, the
runner-up, the margin and a `confident` flag (score ≥ 0.55 and margin ≥ 0.03).
A confident promenade win says:

> “This looks like a waterfront promenade, not a road.”

A confident road win says to stay on the pavement and use the crossing. A low
margin is an abstention. Before abstaining, the app compares MobileCLIP text
prompts (promenade vs road, bus stop vs lamp) as a second opinion; if those are
also close, it says: “I can't tell whether this is a road or a promenade. Look
for a railing and the water, or lane markings and vehicles.” The same context is appended to a scene summary when
the detector only sees people/cars, so “what is in front of me” on the harbour
front no longer collapses to “road”.

## Bus stop vs street lamp

The bus-stop shape heuristic is not enough: a yellow pole and a lamp post share
a tall narrow silhouette. `_handle_place()` now compares the current frame with:

- `sample_photos/bus` references, labeled `bus_stop`;
- `sample_photos/Lamps` references, labeled `lamp`.

The same `classify()` call is used with `{bus_stop, lamp}`. A confident lamp win
answers:

> “That looks like a street lamp, not a bus stop.”

If the gallery is unsure, it does **not** block the sign/place harness; the
harness still gets its chance. This is deliberate: a weak nearest-neighbour
match should not overrule a readable bus-stop sign. The reference photos are not
shipped; only their MobileCLIP2-S2 embeddings in `src/assets/vision/` are.

## What "retraining" means here

The Ocean Promenade and lamp/bus photos are unlabelled scene photos, not a
detection dataset. They cannot retrain the shipped YOLO/CLIP/TinyHAR ONNX
weights:
- YOLO needs bounding boxes and a torch/Ultralytics exporter;
- MobileCLIP2-S2 needs paired image-text training data and a training pipeline;
- TinyHAR needs labelled IMU windows.

What was rebuilt is the **local context classifier**: the MobileCLIP2-S2 reference
gallery now contains promenade, road, lamp and bus examples, and `Intent.SURFACE`
uses them. This is a nearest-neighbour retraining of the context layer, not a
gradient update of the base model. For a trained promenade/road classifier,
collect 200–500 labelled frames per class and train a small MobileNetV3 head on
the embeddings; the gallery is the safe first step.

Regenerate the gallery after replacing the photos:

```bash
python tools/build_reference_gallery.py
```

Verify the source photo licences before distributing the embeddings.

## Adding another confusable class

`ReferenceGallery.classify(image, clip, {"kind_a", "kind_b", ...})` is generic.
Add reference photos with a new `kind` in `tools/build_reference_gallery.py`,
rebuild the gallery, and call `classify` with the new set. No hard-coded pair is
required; the confidence margin and abstention apply to every class.

## Why not a new detector?

A detector trained on “bus stop” and “lamp” would need hundreds of labelled
images and still fail on Hong Kong’s housing-estate lamps. The reference gallery
uses the photos you already have, is easy to inspect, and abstains when the
match is weak. If the gallery becomes a bottleneck, the next step is a small
bus-stop/lamp classifier trained on those same images, exported to ONNX.
