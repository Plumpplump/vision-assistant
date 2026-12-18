<!-- Author: David Li, SISHK -->

# VisionAssist

A wearable-style assistant for blind and low-vision users. A camera watches the
path ahead, **warns with quiet non-verbal sounds before something becomes an
obstacle**, and answers spoken questions about what is in front of the user.

> **The app does not need an internet connection.** All AI models are embedded
> locally in `src/assets/models/` and run on-device with ONNX Runtime /
> sherpa-onnx. There are no API keys, no cloud inference, no telemetry, and no
> runtime downloads. PyTorch and transformer runtimes are not needed.

![VisionAssist running on macOS](docs/vision-assistant.jpg)

*Live preview with YOLO boxes, distance status, the answer panel, and the
1.0 m / 0.6 m alert legend.*

## 1. What the project is about

VisionAssist is a [Flet](https://flet.dev) demo for a head-mounted or
phone-based visual assistant. The intended user is a blind person walking with
a camera, microphone and speaker; the current demo runs on a laptop and is
designed for an Android phone later.

The design principle is **sound only when it helps**:

- The path is monitored continuously, but the assistant stays quiet for objects
  farther than the configured warning distance (default **1.0 m**).
- Warnings are short two-note chimes, not alarms. Rhythm encodes distance,
  stereo balance encodes direction, and pitch encodes floor/waist/head height.
- Spoken answers are used only when the user asks a question. A soft earcon
  acknowledges a request while a model thinks.
- Hands-free is the default: a recognised scene command is answered without
  “Hey Vision”, and background chatter is ignored. The wake phrase remains
  available for noisy rooms, and Talk/shake/typing remain first-class fallbacks.
- Everything runs on-device; wake speech is transcribed locally and is never
  uploaded or written to disk.

### No internet connection required

The running app is **fully offline**:

- The YOLO detector, Silero VAD, Parakeet ASR, Paradee TTS, MobileCLIP2-B and
  Qwen3.5 VLM are all embedded as local ONNX files in `src/assets/models/`.
- No image, audio or transcript is sent to a server. There is no cloud model,
  no API key, and no telemetry.
- Once the app and models are installed, the camera, warnings, wake word,
  speech recognition, search and spoken answers work with the network cable
  unplugged.

Internet is needed only for the **one-time installation**, not for using the
app: cloning the repository, installing Python packages, downloading the model
weights, and (for a source checkout) Flet’s first-run desktop client download.
A packaged desktop/Android build contains the client and the model weights, so
it starts offline. The web build is UI-only and intentionally excludes the
models. If you are installing on an offline machine, copy
`src/assets/models/` from a prepared machine or download the wheels/models
first.

## 2. The three main functions

### 1. Non-verbal obstacle warnings

The camera frame goes through YOLO11n, a small tracker, a walking-corridor
filter, and ground-plane distance geometry. An object that is confirmed and
inside the middle of the view can trigger a chime:

- **beyond 1.0 m** — silent (the default `alert_near_m`);
- **0.6–1.0 m** — one quiet chime (`alert_close_m`);
- **under 0.6 m** — a quicker, higher-urgency pattern;
- a box that fills most of the frame or is clipped by the bottom edge is
  reported as **“very close”** even when geometry has no usable floor point.

The default is deliberately a soft chime, never a buzzer. Alert styles are
`soft`, `ticks`, `voice`, `haptic`, and `off`. **Path alerts are off by
default**; turn them on with the speaker button in the title bar or the
“Alarm sounds for path alerts” switch in Settings. The chime **ducks to 12 %
while the user speaks** and restores afterwards, so it cannot mask the wake
phrase or a question.

### 2. Spoken scene questions and descriptions

**Scan with your voice, hands-free.** The app listens continuously with
Silero VAD and answers a recognised command without a wake phrase: just say
“What is in front of me?”, “Is there a cup?”, or “Describe it”. Background
conversation that is not a command is ignored. “Hey Vision” still works, and
you can tap **Talk**, shake the phone, or type instead.

Hands-free commands also pass a **nearby-voice gate**: a loudness/room-noise
test estimates whether the speaker is close (default: within about 1.5 m and
at least 6 dB above the room noise). A passer-by several metres away is
ignored. The gate is a proximity estimate, not speaker recognition — a loud
nearby TV or a shout can still get through — and the wake phrase is always
accepted. Settings → “Only answer nearby voices”, “Ignore voices farther
than”, “Voice must be this far above room noise”, and “Use my last voice
level” let you calibrate it to your own voice. The first accepted wake phrase,
Talk press or hands-free command also learns your level automatically.

- “What is in front of me?” → a terse list of the largest objects, their
  distance, and their direction.
- “Is there a cup?” / “Where is the chair?” → answered from live frames, with
  everyday words mapped to COCO labels (`mug` → `cup`, `sofa` → `couch`).
  Low-confidence or fuzzy detector matches are verified against the crop with
  MobileCLIP2; if the crop does not support the word, the app says it cannot
  see it instead of insisting on the detector label.
- “Describe my keys / glasses” → for objects outside COCO, MobileCLIP2 locates
  the best left/centre/right strip and Qwen describes that crop, so
  open-vocabulary objects are not limited to YOLO’s 80 classes.
- “Describe it” / “What colour is the cup?” → Qwen3.5-0.8B describes the
  largest object (or the named object) in one short sentence.
- “Find my keys” / “I’m looking for a mug” → starts a 12-second panning search
  using MobileCLIP2-B, then announces position and distance when it sees a
  stable match.

**Signs, bus stops and MTR exits.** The same question can be about signage:
“What does the sign say?”, “Is this a bus stop?”, “Where is exit B?”, “Which
direction is this exit?”, “What type of sign is this?”. A small harness runs a
fixed loop over three tools — deterministic OpenCV sign shapes (green EXIT
panel, red MTR logo, dark direction panel, yellow/blue bus-stop pole),
MobileCLIP2 zero-shot confirmation, then Qwen reading the crop at a larger
image size — and stops as soon as it has a short answer. Answers stay under
about 18 words: “Exit B is on your right, toward First Street.” Missing
models degrade to the next tool instead of failing. A weak shape candidate in
an ordinary room is rejected unless MobileCLIP2 supports it or the VLM supplies
a concrete route/station/exit field, so a yellow bin is not announced as a bus
stop.

Room and place questions (“What is this place?”, “Where am I?”, “Describe this
room”) deliberately bypass the Hong Kong sign harness and describe the whole
frame with Qwen. The console prints a `[scene]` line with the exact detections
and boxes, each model output (`[vlm]`, `[harness]`), and an `[answer]` line with
the final reply, so a wrong answer can be traced to the frame or the model.

The assistant also keeps a short **conversation memory**, so “it”, “there” and
“the sign” refer to what you just asked about rather than to the largest box
in view. A transit vocabulary corrects Parakeet’s most common mishearings
(“where is the acid/essay/asset” → “where is the exit”, “bust stop” → “bus
stop”) before the command is parsed; it is domain-gated so general questions
are left alone. ASR repair can be switched off in Settings (“Correct misheard
transit words”); memory always follows the last answer. The vocabulary covers
common objects at home, in an office and in the street, plus Hong Kong transit
terms.

Silero VAD segments speech, Parakeet TDT 110M transcribes it, and Paradee-8M
speaks the answer. A follow-up can be asked without the wake phrase for 6
seconds after an answer. Control commands (“stop”, “mute”, “help”) still need
the wake phrase or a follow-up window, so a television saying “stop” cannot
silence the path alerts.

### 3. Settings, accessibility and control

Everything is adjustable live from the gear menu: detection confidence,
minimum object size, warning/close distances, alert style and volume, camera
height/tilt/FOV, surface height, distance calibration, voice/speed, wake
phrase, hands-free mode, microphone sensitivity, the nearby-voice gate, greeting
name, transit-word repair, camera field of view, description detail, and the
description/ASR backend. Settings persist to the user config directory; the app
shows an error instead of silently reverting if the file cannot be written.

For people with partial vision, Settings also has a **text-size slider** and a
**high-contrast** switch. The current listening state is shown in large type,
and every colour cue is also written out (“person, very close, ahead”), so
colour is never the only signal.

Accessibility fallbacks are always available: **Talk** button, **shake to
talk** (mobile), and a typed command box. Wake is never the only way to start
a request.

### Safety and limitations

VisionAssist is an **assistive aid, not a mobility device**. It does not
replace a white cane, a guide dog, or a human guide, and it must not be relied
on for safety-critical decisions. The detector misses objects, the distance
model can be wrong, and the app can lose power or audio. Always keep using
your primary mobility aid. The startup greeting, the Help answer, and the
Alert legend in the app all repeat this warning.

## 3. Modules and AI models

### AI models

All weights live in `src/assets/models/` and are gitignored; `tools/fetch_models.py`
downloads them. The default bundle is about **178 MB**; the optional vision
bundles add about **1.3 GB**.

| Model | Role | Files | Size | Licence |
| --- | --- | --- | ---: | --- |
| **YOLO11n** | Object detection, 80 COCO classes | `yolo11n/yolo11n.onnx` + `config.json` | 10.7 MB | AGPL-3.0 (Ultralytics) |
| **MoveNet Lightning** | Person pose → walking/standing/sitting/waving/fallen | `movenet/model.onnx` | 9 MB | Apache-2.0 |
| **Silero VAD** int8 | Speech activity / end-of-utterance | `silero-vad/silero_vad.onnx` | 0.6 MB | MIT |
| **Parakeet TDT 110M** int8 | Speech recognition (default ASR) | `asr-parakeet-110m/*.int8.onnx` + `tokens.txt` | 136 MB | **CC-BY-4.0, NVIDIA** |
| **Paradee-8M v1.3** int8 | Text to speech, 24 kHz | `paradee/paradee_int8.onnx` + `config.json` | 8.5 MB | Apache-2.0 |
| **misaki English G2P** | Grapheme-to-phoneme for Paradee | `g2p/{us,gb}_{gold,silver}.json` | 12.6 MB | Apache-2.0 |
| **MobileCLIP2-B** | Open-vocabulary image/text search (optional) | `mobileclip2-b/image.onnx` + data, `text.onnx` + data | 578 MB | `apple-amlr` (research) |
| **Qwen3.5-0.8B** q4 ONNX | Vision-language descriptions and questions (optional) | `qwen3.5-0.8b/onnx/*_q4.onnx` + data | 737 MB | Apache-2.0 |

Provenance, exact file names and source URLs are in
[`src/assets/models/README.md`](src/assets/models/README.md).

### Python runtime and modules

| Dependency | Why |
| --- | --- |
| `flet` 1.1.4 | UI, desktop/web/Android client |
| `flet-audio` | speech playback and looping alert chimes |
| `flet-audio-recorder` | microphone capture (PCM/WAV), permissions |
| `flet-camera` | phone camera preview + JPEG stream (`FletCameraSource`) |
| `onnxruntime` | CPU inference for YOLO, TTS, CLIP, Qwen and Silero VAD |
| `sherpa-onnx` | Parakeet/zipformer ASR, isolated in a worker process |
| `numpy` | frames, audio, embeddings, earcon synthesis |
| `opencv-python-headless` | camera capture, resize, JPEG, drawing |
| `tokenizers` | MobileCLIP and Qwen tokenizers |
| `platformdirs` | per-user settings path |
| `pytest`, `pytest-asyncio` | tests (no camera/audio needed) |
| `flet-cli`, `flet-desktop`, `flet-web` | `flet run` / `flet build` helpers |
| `pyarrow`, `ffmpeg` | optional ASR benchmark only |
| `sounddevice` | dev-only microphone fallback for `tools/test_wake.py` |

Project layout:

```
src/domain/      pure Python: types, distance bands, HazardMonitor, scene text,
                 intent rules, Settings, lexicon, conversation memory,
                 sign/place reasoning, ASR repair, harness schema
src/adapters/    I/O and models: capture (OpenCV), detection (YOLO + tracker
                 + sign shapes), speech (Paradee, g2p, VAD, ASR, microphone),
                 models (VLM, CLIP)
src/app/         Assistant: perception loop, alert policy, intents, search,
                 model harness (sign/place plan -> evidence -> answer)
src/ui/          Flet UI: AppBar, preview, panels, settings dialog, FletSpeaker
tools/           model fetch, packaging, ASR benchmark, wake probe, APK patch
tests/           438 unit tests; model tests skip if their assets are absent
```

## 4. Download and install

### Requirements

- Python **3.11+** (tested with 3.13.16; 3.14 also works with the current
  `onnxruntime`/`sherpa-onnx` wheels).
- A camera that OpenCV can open (built-in webcam, USB camera, or `/dev/video*`)
  and a microphone/speaker.
- **64-bit OS** for Raspberry Pi/SBC installs: there are no 32-bit
  `onnxruntime`/`sherpa-onnx` wheels.
- About **2 GB free disk** for the core app + models; **3.5 GB** with the
  optional vision bundles.

### 1. Clone and install

```bash
git clone https://github.com/Plumpplump/vision-assistant.git
cd vision-assistant

python3 -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e .
pip install flet-cli flet-desktop flet-web
```

Linux (Debian/Ubuntu/Raspberry Pi OS) may also need the Flet audio runtime:

```bash
sudo apt update
sudo apt install -y python3-venv libmpv2 libgstreamer1.0-0 \
    gstreamer1.0-plugins-base gstreamer1.0-plugins-good
```

### 2. Download the AI models

```bash
python tools/fetch_models.py             # core: YOLO, MoveNet, VAD, Parakeet, Paradee, g2p (~178 MB)
python tools/fetch_models.py --vision    # optional: MobileCLIP2-B + Qwen (~1.3 GB more)
python tools/fetch_models.py --partials  # optional: streaming zipformer (~73 MB)
python tools/fetch_models.py --verify    # load YOLO/TTS and transcribe one sentence
```

The script uses the sibling projects if they exist, otherwise downloads the
canonical Hugging Face / misaki sources. It is safe to re-run; files with the
wrong size are refreshed. To keep a small install (especially on a Pi), use
only the core command.

This is the **only** network-dependent step apart from the initial package
install. Once `src/assets/models/` is populated you can disconnect the machine
and run the app offline. To prepare an offline install elsewhere, copy both the
prepared `.venv` (or wheelhouse) and `src/assets/models/` to the target, or
build an APK/desktop package on a connected machine first.

### 3. Run

```bash
flet run                         # desktop window, hot reload
flet run --web                   # browser UI only; no ONNX in Pyodide
VISIONASSIST_SOURCE=demo flet run    # synthetic camera feed (no webcam)
VISIONASSIST_SOURCE=/path/clip.mp4 flet run   # replay a video file
```

The first run loads the voice (about a second) and Parakeet; the VLM is loaded
lazily on the first “describe it” or free-form question.

### Quick checks

```bash
python -m pytest -q              # 635 tests; camera/audio device not required
python -m pip install rapidocr onnxruntime   # optional floor-sign OCR
python -m pip uninstall -y opencv-python     # keep opencv-python-headless
python tools/test_wake.py --say "hey vision"   # acoustic wake diagnostic
python tools/audition_alerts.py  # render every alert sound to WAV
python tools/label_signals.py --auto   # propose traffic-signal crops for review
python tools/label_signals.py --split  # train/val folders from the manifest
python tools/train_vertical_motion.py --data data/vertical_motion  # dev only, needs torch
```

Navigation, duplicate-place choice, turn cues and the floor/lift policy are in
`docs/navigation.md`; the TinyHAR motion model and PP-OCR floor-sign reader are
in `docs/motion-and-ocr.md`. Traffic-signal data, the eight-class schema and the
"never say safe to cross" policy are in `docs/traffic-signals.md`; the reviewed
boxes are in `sample_photos/traffic_signs/manifest.csv`.

Try these while the app is running:

- “Take me to Central”
- “I want to go to 7-Eleven”
- “How do I get to IFC?”
- “Yes” / “the one on Wellington Street”
- “How far?” / “Repeat” / “Stop”
- “What city is this?” / “Describe the skyline”
- “Is this a bus stop?” (a lamp reference check runs first)
- “Is this a road?” / “Is this a promenade?”

The route graph is an **OpenStreetMap Central extract** (© OpenStreetMap
contributors, ODbL 1.0), bundled for offline use. It is a snapshot, not a live
router: closures, lift outages and private access are unknown.

City/skyline questions use the local HK reference gallery, Ocean Promenade
photos are checked against the road references, and bus-stop answers are
checked against the Lamps references before the app says “Yes, bus stop”.
See `docs/cityscape-and-references.md`.

## 5. Platform support

The code is portable Python + ONNX Runtime + Flet. The macOS laptop demo is the
configuration used during development; the same source runs on the other
platforms below.

| Platform | Status | Notes |
| --- | --- | --- |
| **macOS 12+** (Apple Silicon/Intel) | ✅ tested | `flet run`; uses a WAV-file microphone path because Flet’s macOS streaming PCM returns silence |
| **Windows 10/11 (x64)** | ✅ supported | same install; OpenCV camera, Flet audio |
| **Linux x86_64** (Debian/Ubuntu/Fedora/Arch) | ✅ supported | install the Flet audio runtime packages above |
| **Raspberry Pi 4/5, 64-bit** | ⚠️ experimental | use the Linux desktop path and the **core** model profile; Pi 4 is CPU-only and slower, Pi 5/8 GB can try `--vision` |
| **Other arm64 SBCs** (Orange Pi 5, Radxa Rock 5, Jetson Orin in CPU mode) | ⚠️ experimental | 64-bit OS, aarch64 wheels, V4L2 camera; same core profile |
| **Android 7+ (API 24)** | ⚠️ APK installable | UI/audio work; `FletCameraSource` uses `flet-camera` for the phone camera. Test the APK on a real device; the subprocess ASR worker still needs an Android packaging strategy. |
| **Web** | ⚠️ UI only | `flet run --web` / `flet build web`; Pyodide has no `onnxruntime`, so no models |
| **iOS** | not currently packaged | would need an iOS build and a camera source |

Shake-to-talk is a mobile/web-only Flet service. On macOS, Windows and Linux the
app skips it at startup (creating `ft.ShakeDetector` on desktop raises
`FletUnsupportedPlatformException`); Talk, typed commands and hands-free wake
remain available.

### Raspberry Pi / single-board computer instructions

Use a **64-bit** Raspberry Pi OS (Bookworm) or Ubuntu 22.04/24.04 arm64 image,
then:

```bash
uname -m                    # must print aarch64
python3 --version           # 3.11+
sudo apt update
sudo apt install -y python3-venv libmpv2 libgstreamer1.0-0 \
    gstreamer1.0-plugins-base gstreamer1.0-plugins-good
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
pip install flet-cli flet-desktop
python tools/fetch_models.py       # core profile
flet run
```

Guidance:

- **4 GB RAM**: core models only; keep the camera preview at 640 px and expect
  lower detection FPS than a laptop.
- **8 GB RAM (Pi 5 recommended)**: you can try `fetch_models.py --vision`;
  Qwen descriptions will be several times slower than on a laptop CPU.
- For a headless/kiosk build, use `flet build linux -v`; for the quickest path,
  `flet run` uses Flet’s prebuilt Linux arm64 client.
- If no camera is available, use `VISIONASSIST_SOURCE=demo`.
- On Linux, if the microphone is silent, try `VISIONASSIST_MIC_MODE=file` or
  `VISIONASSIST_MIC_MODE=stream` and check the `[asr]`/`[wake]` logs.
- Install once while connected, then the Pi can run fully offline; the models
  and the Flet Linux client are cached locally.

### Android

```bash
python tools/package_models.py --profile apk    # 178 MB core assets
flet build apk -v
python tools/patch_android_apk.py               # sherpa-onnx libc++ shim
adb install -r build/flutter/build/app/outputs/flutter-apk/app-arm64-v8a-release-patched.apk
python tools/package_models.py --profile full   # restore Qwen/CLIP locally
```

The APK declares `RECORD_AUDIO`, `MODIFY_AUDIO_SETTINGS` and `CAMERA`.
`FletCameraSource` uses the `flet-camera` extension on Android; OpenCV is only
used on desktop. The ASR worker (`sherpa_worker.py`) currently launches via
`sys.executable`, which works for `flet run` and `python src/main.py`; a
packaged APK needs a separate worker strategy before Android speech is
supported.

## 6. Using it

- **Just ask** — “What is in front of me?” works without a wake phrase in the
  default hands-free mode. “Hey Vision, what is in front of me?” also works.
  If the alert chime is playing it ducks to 12 % as soon as speech is detected.
- **Talk** — tap, speak, pause: VAD ends the recording about 0.9 s after you
  stop. On a phone, **shake** to talk.
- **Follow-ups** — after an answer, commands such as “describe it” or “where is
  it” are accepted for 6 seconds without the wake phrase.
- **Find** — “I’m looking for my keys” starts a 12-second search; pan the camera
  slowly and it announces left/centre/right when it finds a stable match.
- **Motion and actions** — “Is that car moving?”, “Is it coming toward me?” and
  “What is that person doing?” are answered from track history and MoveNet
  pose. If the pose model is missing or the keypoints are weak, the app says it
  cannot tell instead of guessing. Automatic vehicle-approach cues are the
  “Vehicle approaching warnings” switch under path alerts; they require path
  alerts to be on and never replace the user’s own judgement.
- **Stop / mute / help** — these control commands need the wake phrase or a
  follow-up window, so background speech cannot mute the alerts. The Stop
  button and shake always work.
- **Settings** — gear icon; changes apply live and persist.

### Distance and calibration (important)

The default warning is **1.0 m** and the close warning is **0.6 m**. The object
must also be in the middle third of the view.

If the app warns at roughly **2 m**, the warning threshold is not 2 m; the
distance estimate is under-reporting. Fix it in **Settings → Distance scale**:

1. Put an object at a tape-measured distance (for example 1.0 m).
2. Read **Current estimate** in the dialog.
3. Type the real distance and press **Calibrate**.

The status line shows `warn ≤1.0 m` and `dist ×…` so you can confirm the active
settings. The “Laptop on a desk” preset uses a 1.1 m camera and a 0.75 m desk
surface; a floor-facing wearable should use the “Wearable” preset (1.0 m
camera, floor geometry) and leave the scale at 1.0.

**Very close objects.** When someone sits 40 cm away their feet fall below the
frame and geometry saturates near 1 m. A box filling ≥75 % of the frame height,
or a large box whose bottom is in the lowest ~1.5 % of the frame, is reported as
“very close” instead.

## 7. Wake word, microphone and privacy

The default mode is **hands-free**: a recognised scene command is answered
without a wake phrase. A loudness/room-noise proximity gate ignores voices that
are clearly farther away; the reference is learned from the first Talk press or
accepted hands-free command and can be redone in Settings. “Hey Vision” is
always accepted and is detected by transcribing VAD-segmented utterances
locally and matching the phrase (with tolerance for “visions”, “vison”, “day
vision”, and clipped forms such as “hey shin”). Nothing is sent to a server or
written to disk; the always-on loop can be disabled in Settings. The planned
acoustic wake-word model is described in
[`docs/wake-word.md`](docs/wake-word.md).

The microphone path is:

```
Assistant.listen() -> FletAudioRecorderMicrophone -> Silero VAD trim -> Parakeet
```

On macOS, `flet-audio-recorder`’s streaming PCM path returns silent buffers, so
the adapter records a WAV file and feeds its growing data chunk to the VAD.
`VISIONASSIST_MIC_MODE=file|stream` overrides the choice for debugging. The
wake loop keeps a long capture window open (VAD ends the utterance), avoiding
gaps that could swallow “Hey Vision”. A 90 Hz high-pass removes laptop fan
rumble, VAD keeps 300 ms of context around speech, and each utterance is
peak-normalised before Parakeet; these three changes stop the common “clear
speech, nonsense transcript” failure.

Every recording logs one line such as:

```
[asr] recorded 3.10s (rms 0.040, peak 0.25), speech 1.29s
[asr] voice -26 dB, room -38 dB, nearby, ~0.7 m
[asr] parakeet-110m 0.11s -> 'What is in front of me?'
```

- `rms` below ~0.005 means the microphone is silent: check OS input level and
  permission.
- `speech 0.00s` means VAD heard no speech.
- `[wake] heard '…' (…, voice -26 dB, room -38 dB, nearby, ~0.7 m)` shows the
  transcript plus the proximity measurement. `ignored: voice
  farther/quieter than the gate` means the nearby-voice gate rejected a bare
  hands-free command; the wake phrase or Talk still works.
- `ignored: not a command or wake phrase` means the transcript was background
  chatter.

## 8. Tests, packaging and sizes

```bash
python -m pytest                 # 438 tests
```

`test_yolo.py`, `test_paradee.py`, `test_asr.py`, `test_clip.py` and
`test_qwen.py` auto-skip when their model assets are missing.
`tests/test_asr.py` also exercises VAD trimming and Parakeet on
Paradee-synthesised speech. There is no Flutter integration test because
`cmake` is not installed on the development machine.

Packaging profiles (Flet copies everything under `src/assets` into the app):

| Profile | Assets | Contents |
| --- | ---: | --- |
| `apk` | 178 MB | YOLO, MoveNet, Paradee + g2p, Silero, Parakeet |
| `apk-vision` | 907 MB | adds Qwen VLM |
| `apk-full` | 1.5 GB | adds MobileCLIP2-B and Qwen |
| `full` | 1.5 GB | restores optional bundles for local work |

```bash
python tools/package_models.py --profile apk
flet build apk -v
python tools/patch_android_apk.py
python tools/package_models.py --profile full
```

The web build excludes `assets/models` because the browser runtime has no
ONNX Runtime.

## 9. Credits

- **YOLO11n** — Ultralytics, AGPL-3.0.
- **MobileCLIP2-B** — Apple, `apple-amlr` research licence; review before
  distribution.
- **Paradee-8M v1.3** — Apache-2.0; English G2P data from
  [`hexgrad/misaki`](https://github.com/hexgrad/misaki).
- **Parakeet TDT 110M** — NVIDIA, **CC-BY-4.0**; attribution is required in
  shipped builds. sherpa-onnx export by the k2-fsa team.
- **Streaming zipformer** (optional) — Apache-2.0, k2-fsa / icefall.
- **Silero VAD** — MIT.
- **Qwen3.5-0.8B** — Apache-2.0.
- **OpenStreetMap** — © OpenStreetMap contributors, **ODbL 1.0**;
  `src/assets/navigation/hk_central.json` is a derived database. Keep the
  attribution if you redistribute it.
- **RapidOCR / PP-OCR** (optional) — Apache-2.0.
- **City/lamp/bus reference photos** — user-provided in `sample_photos/`;
  verify their licences before redistributing the derived embeddings in
  `src/assets/vision/`.
- Built with [Flet](https://flet.dev), [ONNX Runtime](https://onnxruntime.ai)
  and [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx).

Author: **David Li, SISHK**.
