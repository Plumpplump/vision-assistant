<!-- Author: David Li, SISHK -->

# VisionAssist

An offline, on-device vision assistant for blind and low-vision users. A camera
watches the path ahead, **warns with quiet non-verbal sounds before something
becomes an obstacle**, and answers spoken questions about what is in front of
the user — signs, labels, dates, bus routes, colours, rooms and routes.

> **VisionAssist is an assistive aid, not a mobility device.** It does not
> replace a white cane, a guide dog or a human guide. Detectors miss objects,
> readings can be wrong, and a phone can lose power or audio. Keep using your
> primary mobility aid.

> **Fully offline at runtime.** All models live in `src/assets/models/` and run
> with ONNX Runtime / sherpa-onnx. No cloud inference, no API keys, no telemetry
> and no runtime downloads.

![VisionAssist running on macOS](docs/vision-assistant.jpg)

*Live preview with YOLO26n boxes, distance status, the answer panel and the
1.0 m / 0.6 m alert legend.*

## 1. What it does

The design principle is **sound only when it helps**:

- The path is monitored continuously, but the assistant stays quiet for objects
  farther than the warning distance (default **1.0 m**).
- Warnings are short two-note chimes, not alarms. Rhythm encodes distance,
  stereo balance encodes direction, and pitch encodes height.
- Spoken answers are only used when the user asks. A soft earcon acknowledges
  the request while a model thinks.
- **Always-on listening is on by default**, hands-free (no wake phrase
  required): recognised commands are answered after the greeting, and
  background chatter is ignored by a nearby-voice gate. Path alerts are off by
  default. Toggle alerts or listening from Settings, by tapping the speaker
  button, or with voice/typed commands: **“alarm on/off”**, **“turn on/off
  alarm”**, **“wake up on/off”**, **“turn on/off wake up”**. Ask **“is alarm
  on/off?”** or **“is wake up on/off?”** for a yes/no status answer. The Talk
  button, shake-to-talk and typed commands always work, even when listening is
  off.
- For partial vision, Settings has a text-size slider and high contrast; every
  colour cue is also written out in words.

### 1. Non-verbal obstacle warnings

The camera frame goes through **YOLO26n**, a small tracker, a walking-corridor
filter and ground-plane distance geometry. A confirmed object in the middle of
the view can trigger a chime:

- **beyond 1.0 m** — silent (`alert_near_m`);
- **0.6–1.0 m** — one quiet chime (`alert_close_m`);
- **under 0.6 m** — a quicker pattern + haptic;
- a box filling most of the frame or clipped at the bottom is **“very close”**
  even when geometry has no floor point.

**Path alerts are off by default.** Turn them on with the speaker button in the
title bar or Settings → “Alarm sounds for path alerts”. Styles: `soft` (default
two-note chime), `ticks`, `voice` (one word “Careful.” when close), `haptic`,
`off`. The chime ducks to 12 % while the user speaks.

Distance is metric ground-plane geometry (box-bottom contact point, camera
height/tilt/HFOV), not apparent size; a contact point above the horizon never
alerts. Settings includes presets (“Laptop on a desk”, “Wearable”) and a
known-distance **Calibrate** button for `distance_scale`.

### 2. Spoken questions and answers

Say **“What is in front of me?”**, tap **Talk**, shake the phone, or type.

| Question type | Examples | Fast path |
| --- | --- | --- |
| Scene | “What is in front of me?”, “Is anything blocking my way?” | YOLO26n + tracker + request-time zoomed tile scan for small/far objects |
| Check / locate | “Is there a cup?”, “Where is my bag?”, “Where did my keys go?” | YOLO26n (whole frame + zoomed tiles) → MobileCLIP2-S2 open-vocabulary fallback (with tile scoring) → VLM crop |
| Find | “I’m looking for my keys” | 12-second panning search with YOLO26n zoomed tiles + MobileCLIP2-S2 |
| Describe / reason | “Describe it”, “What is this like?”, “What is he like?”, “What’s the bookshelf like?”, “Describe him”, “What colour is the cup?”, “Is this inside out?”, “Is the stove off?”, “Are the blinds open?”, “Which side is the front?”, “Is there a stain on this?”, “What is on the table?”, “What is this can?” | SmolVLM2-500M on the object/person crop or whole frame |
| Read text (OCR first) | “Read this label”, “What does this mail say?”, “When does this expire?”, “What are the cooking instructions?”, “How much is this?”, “What is this receipt for?”, “What is the menu board?” , “What is this address?”, “What number is this bus?”, “Does this train go to Central?”, “What temperature is the thermostat set to?”, “Which cycle is the washing machine on?”, “What is wrong with the TV screen?” | PP-OCRv6-small text reader; SmolVLM2 only if no text was found |
| Signs / places | “What does the sign say?”, “Where is exit B?”, “Which direction is this exit?”, “Is this a bus stop?”, “Which station is this?”, “What does that sign say?” | OpenCV sign shapes → MobileCLIP2-S2 classification → PP-OCRv6-small on the crop → SmolVLM2 only if fields are missing |
| Rooms / place | “What is this place?”, “Where am I?”, “What room is this?”, “What is inside?”, “What is in here?”, “Is this a toilet?”, “Is this a kitchen?”, “Am I in the bathroom?” | MobileCLIP2-S2 room text prompts + local reference gallery (`sample_photos/Toilet` → toilet/bathroom anchor): confident room identity answered directly; contents use VLM with room context + conflicting-room guard; yes/no room checks |
| Outdoor | “Is the walk signal on?”, “Are there any cars coming?”, “Where is the crosswalk?”, “Are there stairs here?”, “Is that a wet floor?”, “Is the sidewalk blocked?”, “Is this a one-way street?”, “Is this store open?”, “Is there an empty seat?” | Traffic-light CNN, depth model, track kinematics, segmentation, VLM reasoning with abstention |
| Count / scene state | “How many people are there?”, “How many cups are there?”, “How many?”, “Count them”, “What time is it?”, “Is it bright/dark/dim here?”, “Is it crowded here?” | YOLO count with zoomed tile scan for small objects (hedged when low confidence), memory target for bare “How many?”, system clock, frame luminance, person count |
| City / surface | “What city is this?”, “Is this a road or a promenade?” | local MobileCLIP2-S2 reference gallery + VLM/segmentation |
| Navigation | “Take me to Central”, “Yes”, “How far?”, “Repeat”, “Stop” | OSM Central pedestrian graph + heading/barometer advice |
| Social / home | “Who is in front of me?”, “What’s/Who’s nearby?”, “Describe/Tell me about him/her/it”, “What is he/she/it/they doing?”, “What is he/she/it holding?”, “How many people/cups are there?”, “How many?” / “Count them” (follow the last object asked about), “What is on the desk/table/chair/something?”, “What colour is it?”, “What time is it?”, “Is it bright/dark/dim here?”, “Is it crowded here?”, “Where is the seat?”, “Is the door open/closed?”, “Is the floor clean?”, “Are there any spills on the floor?”, “What does this map say?”, “Is this path/road clear?” | YOLO counts, frame luminance, system clock, person crop + SmolVLM2, OCR map reading, depth ground check; low-confidence detections are hedged with “I am not sure” / “It could be…” |
| Motion / actions | “Is that car moving?”, “What is that person doing?” | track kinematics + MoveNet pose rules, SmolVLM2 fallback when pose abstains |

OCR questions are answered **OCR-first** so common reading tasks are fast
(~0.2–0.4 s) and do not depend on the VLM. The VLM is used for visual
reasoning and as a fallback when OCR finds no text. Answers are kept short
(one sentence, generally ≤ 20 words) so speech does not overload the user.

MTR exit signs have a Hong Kong-specific layout: the green EXIT panel is
expanded to the destination panel, the exit letter/English destination are
parsed into typed fields (`domain/signs.py`), and bilingual text prefers the
English half for the English voice. Weak shape candidates in an ordinary room
are rejected unless CLIP supports the class or the reading supplies a concrete
field, so a yellow bin is not announced as a bus stop.

Room/place questions use a local MobileCLIP2-S2 check before the VLM: 15
everyday room types (toilet/bathroom, kitchen, bedroom, living room, dining
room, office/study, hallway, laundry room, shop, classroom, waiting room,
stairwell, meeting room, storage room, garage) are scored with text prompts,
and the reference gallery adds a strong toilet/bathroom anchor from the
`sample_photos/Toilet` photos. A confident room identity answers directly
(e.g. “This looks like a toilet or bathroom.”) without letting SmolVLM2 call
it a kitchen. “What is inside?” / “What is in here?” / “What is in this room?”
ask for visible objects and pass the confirmed room context into the VLM; if
the VLM still mentions a conflicting room type, the answer falls back to the
confirmed room label (plus detected objects when available). A strong outdoor
reference match suppresses room guesses. Yes/no questions such as “Is this a
kitchen?” or “Am I in the bathroom?” use the same room check, and “Is this a
toilet?” is treated as a room check unless the user says “toilet sign”.

The assistant keeps a short **conversation memory** (90 s, 12 turns) so “it”,
“there”, “the sign” and person pronouns (`he/him/she/her/they/them`) refer to
what was just discussed. For example, “who is behind me?” remembers the
person and their crop box; “describe him” and “what is he doing?” use the same
person. Count results are stored separately (`primary=False`) and passed as
context to later VLM prompts, e.g. “how many cups?” → “There are 2 cups.” →
“describe this table” keeps the description consistent with the 2 cups. A deterministic transit
repair step fixes common Parakeet mishearings (“acid/essay/asset” → “exit”,
“bust stop” → “bus stop”) only when a place cue is present. The vocabulary in
`domain/lexicon.py` covers home, office, street and transit objects plus common
clothing, packaged products and appliances. Bare count follow-ups (“How many?”,
“Count them”) resolve to the most recent object asked about even if it was not
found on that frame; “Many cups.” and “Can’t how many?” are repaired to count
questions.

### 3. Accessibility and control

Settings (gear icon) adjust detection confidence, minimum size, warning/close
distances, alert style/volume, camera geometry/calibration, surface height,
voice/speed, wake phrase, hands-free mode, microphone sensitivity, nearby-voice
gate, greeting name, transit repair, description detail, CLIP threshold and
backend selection. Settings persist to the user config directory; a save error
is shown and spoken, never silently reverted.

Fallbacks are always available: **Talk**, **shake to talk** (mobile), and the
typed command box. Icon buttons have tooltips and semantic labels for screen
readers. Wake is never the only way to start a request.

### Confidence and refusal
When a YOLO box is below `UNCERTAIN_SCORE` (0.60), answers are hedged unless
CLIP strongly confirms the crop: locations/yes-no checks say “It could be …;
I am not sure.”, descriptions are prefixed “It could be.”, and counts say
“I am not sure…”. Scene summaries hedge only when the **main (largest) item**
is marginal and unconfirmed by CLIP — one low-confidence extra box no longer
marks a clearly correct person/chair/clock summary as uncertain. Crowd answers
only hedge when no person is confident or the majority are marginal. A
CLIP-only match near the threshold is hedged the same way; a box CLIP clearly
rejects is treated as not seen. Small/far objects are also checked with a
request-time zoomed tile pass (overlapping tiles each letterboxed to 640,
mapped back and NMS-merged), so a cup on a far table does not require walking
closer to be detected. If a requested object is still not found after that
scan, the reply suggests panning slowly or steadying the camera rather than
moving closer. VLM answers are instructed to say when something is not clearly
visible rather than guess.

Silero VAD segments speech, Parakeet TDT 110M transcribes it, and Paradee-8M
speaks the answer. A deterministic offline repair database fixes common transit
mishearings (“acid/essay/asset” → “exit”, “bust stop” → “bus stop”), house and
object words (“kitchin” → “kitchen”, “cealing” → “ceiling”, “tabel” → “table”,
“buck” → “book”), and question slips (“what do you sea?” → “what do you see?”,
“what are texts/jacks?” → “what are these/those?”, “many cups” → “how many
cups”, “see the cups now” → “can you see the cups now”). One-edit hotword
repair is guarded against singular/plural changes, and noisy short transcripts
are searched for a recognised command clause (e.g. “World and what objects are
on this table?” → “what objects are on this table”). Transcripts longer than
the hands-free limit are never shortened, so background conversation stays
ignored. The microphone path includes a 90 Hz high-pass filter, VAD context
padding, peak normalisation for ASR (never for the voice gate), and alert
ducking while the user speaks.

## 2. AI models

All weights live in `src/assets/models/` (gitignored except `README.md`);
`tools/fetch_models.py` downloads them. The **core** bundle is about 250 MB;
`--vision` adds about 660 MB for open-vocabulary search and the VLM.

| Model | Role | Files | Size | Licence |
| --- | --- | --- | ---: | --- |
| **YOLO26n** | Object detection, 80 COCO classes (NMS-free end-to-end) | `yolo26n/yolo26n.onnx` + `config.json` | 9.9 MB | AGPL-3.0 (Ultralytics) |
| **MoveNet Lightning** | Person pose → walking/standing/sitting/waving/fallen | `movenet/model.onnx` | 9.4 MB | Apache-2.0 |
| **Silero VAD** int8 | Speech activity / end-of-utterance | `silero-vad/silero_vad.onnx` | 0.6 MB | MIT |
| **Parakeet TDT 110M** int8 | Speech recognition (default ASR) | `asr-parakeet-110m/*.int8.onnx` + `tokens.txt` | 136 MB | **CC-BY-4.0, NVIDIA** |
| **Paradee-8M v1.3** int8 | Text to speech, 24 kHz | `paradee/paradee_int8.onnx` + `config.json` | 8.5 MB | Apache-2.0 |
| **misaki English G2P** | Grapheme-to-phoneme lexicons | `g2p/{us,gb}_{gold,silver}.json` | 12.6 MB | Apache-2.0 |
| **PP-OCRv6-small** | Text detection + recognition + line orientation (labels, signs, plates, screens) | `ppocr-v6-small/PP-OCRv6_{det,rec}_small.onnx`, `ch_ppocr_mobile_v2.0_cls_mobile.onnx` | 31.7 MB | Apache-2.0 |
| **Depth Anything V2 Small** | Relative depth profile for step/kerb questions | `depth-anything-v2-small/model_quantized.onnx` | 27.3 MB | Apache-2.0 |
| **SegFormer-B0 (ADE20K)** | Coarse road/pavement/stairs/indoor surface shares | `segformer/model_quantized.onnx` + `config.json` | 4.4 MB | NVIDIA SegFormer (see upstream) |
| **Autoware pedestrian light CNN** | Red/green/unknown pedestrian signal reading | `traffic-light/ped_traffic_light.onnx` + labels | 8.9 MB | Apache-2.0 |
| **MobileCLIP2-S2** fp16 *(optional)* | Open-vocabulary image/text search, sign classification, reference gallery | `mobileclip2-s2/image.onnx`, `text.onnx`, `tokenizer.json` | 198 MB | `apple-amlr` |
| **SmolVLM2-500M** q4 ONNX *(optional)* | Vision-language description and reasoning | `smolvlm2-500m/{decoder_model_merged,embed_tokens,vision_encoder}_q4.onnx` + tokenizer/config | 485 MB | Apache-2.0 |
| **Streaming zipformer** *(optional `--partials`)* | Live ASR partials | `asr-zipformer-en/*` | 73 MB | Apache-2.0 |

Provenance, exact files and source links are in
[`src/assets/models/README.md`](src/assets/models/README.md). Old bundles
(YOLO11n, MobileCLIP2-B, Qwen3.5-0.8B) are retired and not fetched; existing
copies can be parked under `models-optional/`.

### Runtime dependencies

| Dependency | Why |
| --- | --- |
| `flet` 1.1.4 | UI, desktop/web/Android client |
| `flet-audio`, `flet-audio-recorder`, `flet-camera` | speech, microphone, mobile camera |
| `onnxruntime>=1.28,<2.0` | CPU inference for YOLO, TTS, CLIP, SmolVLM2, VAD, OCR helpers |
| `sherpa-onnx>=2.0.1` | Parakeet/zipformer ASR, isolated in a worker process |
| `numpy`, `opencv-python-headless` | frames, audio, geometry, preprocessing |
| `tokenizers` | MobileCLIP2-S2 and SmolVLM2 tokenizers |
| `rapidocr>=3.10` | PP-OCRv6-small pre/post-processing (weights are bundled) |
| `platformdirs` | per-user settings path |
| `pytest`, `pytest-asyncio` | unit tests (no camera/audio device required) |

### Project layout

```
src/domain/      pure Python: types, distance bands, HazardMonitor, scene text,
                 intent rules, Settings, lexicon, conversation memory,
                 sign/place reasoning, OCR parsing, ASR repair, harness schema
src/adapters/    I/O and models: capture (OpenCV/flet-camera), detection (YOLO26n
                 + tracker + sign shapes), speech (Parakeet, VAD, Paradee, g2p,
                 earcons), models (SmolVLM2, MobileCLIP2-S2, gallery),
                 ocr (PP-OCRv6-small), depth, segmentation, traffic_light, pose
src/app/         Assistant orchestration + ModelHarness (sign/place plan ->
                 OCR -> evidence -> answer)
src/ui/          Flet UI: AppBar, preview, panels, settings, FletSpeaker
tools/           fetch_models, package_models, reference gallery, benchmarks,
                 wake probe, APK shim patch, signal labelling, motion training
tests/           unit tests; model tests skip when their assets are absent
```

## 3. Install and run

### Requirements

- Python **3.11+** (tested with 3.13 and 3.14).
- A camera OpenCV can open, or `VISIONASSIST_SOURCE=demo` / a video path.
- Microphone/speaker; 64-bit OS; about 1 GB free disk for core, 2 GB with
  `--vision`.
- `cmake` is not installed on the development machine, so there are no Flutter
  integration tests; all tests are pure-Python.

### 1. Install

```bash
git clone https://github.com/Plumpplump/vision-assistant.git
cd vision-assistant
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e .
pip install flet-cli flet-desktop flet-web
```

Linux may also need `libmpv2` and GStreamer runtime packages for Flet audio.
Keep **only** `opencv-python-headless` installed (do not also install
`opencv-python`; both own `cv2` and can break preprocessing).

### 2. Download models (one-time)

```bash
python tools/fetch_models.py             # core: YOLO26n, pose, speech, PP-OCRv6-small,
                                         # depth, SegFormer, traffic light (~250 MB)
python tools/fetch_models.py --vision    # optional: MobileCLIP2-S2 + SmolVLM2-500M (~660 MB more)
python tools/fetch_models.py --partials  # optional: streaming zipformer (~73 MB)
python tools/fetch_models.py --verify    # load and exercise each model once
```

Paradee/g2p are copied from sibling projects when present and otherwise
downloaded from their public sources. All other models come from canonical
Hugging Face / ModelScope URLs. The script is safe to re-run and checks exact
byte sizes. After this step the app runs with the network disconnected.

### 3. Run

```bash
flet run                              # desktop window (use ./run.sh on macOS 27)
./run.sh                              # macOS: Skia renderer, avoids Impeller crash
VISIONASSIST_SOURCE=demo ./run.sh     # synthetic camera feed (no webcam)
VISIONASSIST_SOURCE=/path/clip.mp4 ./run.sh
flet run --web                        # browser UI only; Pyodide has no onnxruntime
```

The first run loads TTS → speaks the greeting → loads ASR (the VLM loads
lazily on the first VLM question; OCR loads lazily on the first text read).
If no camera is available use `demo`.

### 4. Tests

```bash
python -m pytest -q                   # 1014 tests
python tools/test_wake.py --say "hey vision"
python tools/audition_alerts.py       # render alert earcons to WAV
```

Tests that need a model asset auto-skip when the bundle is missing. The
recommended check after a model swap is:

```bash
python -m pytest -q tests/test_clip.py tests/test_gallery.py tests/test_yolo.py \
  tests/test_vlm.py tests/test_reading.py tests/test_harness.py
python tools/fetch_models.py --vision --verify
```

## 4. Using it

- **Just ask** (after enabling listening with **“wake up on”**, or via Talk /
  typing): “What is in front of me?”, “Is there a cup?”, “What is this?”,
  “Tell me about the sofa”, “What’s behind the person?”, “Read this label”,
  “What does this mail say?”, “When does this expire?”, “What number is this
  bus?”, “What does the sign say?”, “Is this a bus stop?”, “Where is exit B?”,
  “What colour is the cup?”, “Is the stove off?”, “Are the blinds open?”,
  “Is this a one-way street?”, “Is the walk signal on?”, “Take me to Central”.
  Toggle with “alarm on/off” and “wake up on/off”.
- **Hey Vision** opens the command window in noisy rooms; after every answer a
  6 s follow-up window accepts “describe it”, “what colour is it”, “repeat”,
  etc. without the wake phrase.
- **Talk** / **shake** / **typed box** are always available.
- **Find**: “I’m looking for my keys” starts a 12-second panning search; it
  announces position and distance when it sees a stable match.
- **Read text**: hold the label, sign or screen steady and close enough to fill
  a third of the view; if OCR returns nothing, move closer or steady the camera.
- **Settings**: gear icon; text size, high contrast, alert volumes, distances,
  calibration, voice, microphone/VAD sensitivity, nearby-voice gate, model
  backend, CLIP threshold and description detail.

### Distance and calibration

Defaults: warn ≤ **1.0 m**, close ≤ **0.6 m**, camera 1.1 m high, 20° down,
65° HFOV, surface height 0.75 m (laptop demo). If distances read ~2× too far,
place an object at a tape-measured distance and use **Settings → Distance
scale → Calibrate**; for a floor-facing wearable use the “Wearable” preset and
leave scale at 1.0. Objects clipped by the frame bottom or filling ≥75 % of
the frame height are reported as “very close”.

## 5. Platforms and packaging

| Platform | Status | Notes |
| --- | --- | --- |
| macOS 12+ | ✅ tested | `./run.sh`; WAV-file mic path (macOS streaming PCM returns silence) |
| Windows / Linux x86_64 | ✅ supported | OpenCV camera; Linux needs Flet audio runtime packages |
| Raspberry Pi 4/5 64-bit | ⚠️ experimental | use the core profile; SBC performance is CPU-bound |
| Android 7+ (API 24) | ⚠️ APK installable | flet-camera preview; ASR subprocess worker still needs an Android packaging strategy |
| Web | ⚠️ UI only | Pyodide has no onnxruntime; models excluded |
| iOS | not packaged | needs an iOS build and camera source |

Packaging profiles (`tools/package_models.py`; `src/assets/models` is what
Flet copies):

| Profile | Assets | Contents |
| --- | ---: | --- |
| `apk` | ~250 MB | YOLO26n, MoveNet, Paradee+g2p, Silero, Parakeet, PP-OCRv6-small, depth, SegFormer, traffic light |
| `apk-vision` | ~739 MB | + SmolVLM2-500M |
| `apk-full` | ~939 MB | + MobileCLIP2-S2 |
| `full` | — | restores everything for local work |

```bash
python tools/package_models.py --profile apk
flet build apk -v
python tools/patch_android_apk.py     # sherpa-onnx libc++ shim
python tools/package_models.py --profile full
```

Android permissions: `RECORD_AUDIO`, `MODIFY_AUDIO_SETTINGS`, `CAMERA`.
`flet-audio-recorder` records WAV on macOS and streaming PCM elsewhere;
`VISIONASSIST_MIC_MODE=file|stream` overrides for debugging. The ASR worker is
isolated in a separate process because sherpa-onnx bundles its own ONNX
Runtime; do not import `sherpa_onnx` in the main process.

## 6. Wake word, microphone and privacy

Always-on listening is **on by default** and **hands-free**: no wake phrase is
required, so questions after the greeting are answered directly. A nearby-voice
gate (inverse-square loudness estimate, default within 1.5 m and ≥6 dB above
room noise) rejects far voices; this is a proximity proxy, not speaker
recognition. “Hey Vision” is always accepted and matched with tolerance for
mangled forms; nothing is uploaded or written to disk. Disable listening with
**“wake up off”** (or Settings → “Wake up (always listen for speech)”); to
re-enable when listening is off use Settings, Talk or the typed box with
**“wake up on”** / **“turn on wake up”**. Ask **“is wake up on/off?”** for
status. Path alerts remain **off by default**; toggle with **“alarm on”**,
**“turn on alarm”**, **“alarm off”**, **“turn off alarm”**, and ask **“is
alarm on/off?”**. Talk, shake-to-talk and typed commands always work. An
acoustic openWakeWord model remains planned (`docs/wake-word.md`); do not
claim acoustic KWS until it passes those tests.

The microphone path is:
`Assistant.listen() → FletAudioRecorderMicrophone → Silero VAD trim → Parakeet`.
Logs print `[asr]` lines with rms/peak/speech length and voice-gate dB so a
silent mic can be distinguished from “VAD found no speech” from ASR errors.
`rms` below ~0.005 usually means the microphone is muted or permission denied.

## 7. Documented limits

- **Not a primary aid**; never rely on it for safety-critical decisions. The
  traffic-light answer reports what the lamp looks like and asks the user to
  check traffic themselves; it never says “safe to cross”.
- The bundled OSM Central graph is a snapshot, not live routing (no closures,
  lift outages or private access). There is no GPS fix yet.
- OCR and the VLM can misread text/labels; reading answers say “I read…” or
  ask to check dates/locks/appliances when uncertain.
- The web build has no ONNX runtime; Android subprocess ASR needs a packaging
  strategy before phone speech is supported.
- More design notes: `docs/navigation.md`, `docs/motion-and-ocr.md`,
  `docs/cityscape-and-references.md`, `docs/traffic-signals.md`,
  `docs/wake-word.md`, `docs/asr-benchmark.md`.

## 8. Credits and licences

- **YOLO26n** — Ultralytics, AGPL-3.0 (ONNX export by onnx-community).
- **MobileCLIP2-S2** — Apple, `apple-amlr` research licence; review before
  distribution (ONNX export by AX1Y2JP).
- **SmolVLM2-500M-Video-Instruct** — Hugging Face, Apache-2.0.
- **PP-OCRv6-small** — PaddlePaddle / RapidAI RapidOCR, Apache-2.0.
- **Depth Anything V2 Small** — Apache-2.0 (onnx-community export).
- **SegFormer-B0 ADE20K** — NVIDIA, see upstream licence.
- **Autoware traffic light classifier** — Apache-2.0.
- **Paradee-8M v1.3** — Apache-2.0; English G2P data from
  [`hexgrad/misaki`](https://github.com/hexgrad/misaki) (Apache-2.0).
- **Parakeet TDT 110M** — NVIDIA, **CC-BY-4.0**; attribution is required in
  shipped builds. sherpa-onnx export by k2-fsa.
- **Streaming zipformer** (optional) — Apache-2.0, k2-fsa / icefall.
- **Silero VAD** — MIT.
- **OpenStreetMap** — © OpenStreetMap contributors, **ODbL 1.0**;
  `src/assets/navigation/hk_central.json` is a derived database.
- **Reference-gallery photos** — user-provided in `sample_photos/`; verify
  licences before redistributing the derived embeddings in `src/assets/vision/`.
- Built with [Flet](https://flet.dev), [ONNX Runtime](https://onnxruntime.ai)
  and [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx).

Author: **David Li, SISHK**.
