<!-- Author: David Li, SISHK -->

# AGENTS.md

Flet 1.x app: a vision assistant demo for blind users. Camera → detection →
non-verbal path alerts; spoken answers on request. `plan.md` holds the decided
model selection and the reasoning; `plan.txt` is the original brief; `model.txt`
is the model/module inventory (keep it current when models change).

## Environment
- Use the **shared venv `/home/panger/Coding/pyprojects/venv`** (Python 3.14):
  `source /home/panger/Coding/pyprojects/venv/bin/activate` or call
  `/home/panger/Coding/pyprojects/venv/bin/{python,flet,pytest}`.
- **Do not run `uv run` / `uv sync` here.** uv would create a project-local
  `.venv` and ignore the shared env.
- Installed there: `flet` 1.1.4 + `flet-cli`/`flet-desktop`/`flet-web`/
  `flet-audio`, `flet-camera`, `flet-audio-recorder`, `onnxruntime>=1.28`,
  `sherpa-onnx`, `rapidocr>=3.10`, `opencv-python-headless`, `numpy`,
  `tokenizers`, `pytest`, `pytest-asyncio`, `platformdirs`. No runtime torch
  or transformers (torch is dev-only for `tools/train_vertical_motion.py`).
- `cmake` is **not** installed, so `flet test` / the Flutter integration-test
  harness cannot run. All tests here are pure-python unit tests.

## Commands (from the repo root)
- Desktop app (hot reload): `flet run`
- Web app: `flet run --web` (Pyodide has no onnxruntime — UI only, no models)
- Tests: `python -m pytest`; single file `python -m pytest tests/test_hazards.py`
- Models: `python tools/fetch_models.py` (≈250 MB core: YOLO26n, pose, speech,
  PP-OCRv6-small, depth, SegFormer, traffic light); `--partials` adds the
  streaming zipformer (73 MB); `--vision` adds MobileCLIP2-S2 (198 MB) +
  SmolVLM2-500M (485 MB); `--verify` exercises YOLO26n, OCR, TTS and Parakeet.
- Packaging: `python tools/package_models.py --profile apk|apk-vision|apk-full|full`
  moves optional bundles to `models-optional/` (gitignored) so `flet build` only
  ships what you choose. Never move weights by hand; restore with `full`.
- ASR benchmark: `python tools/bench_asr.py --limit 73` (needs `pyarrow` +
  `ffmpeg`, downloads the LibriSpeech dummy parquet once)
- Microphone path: `Assistant.listen()` → `SoundDeviceMicrophone` (desktop) →
  Silero VAD trim → `ParakeetAsr`; all three run in worker threads
- Render alert sounds for listening: `python tools/audition_alerts.py`
- Packaging: `flet build apk|linux|web ... -v`

## Architecture (keep these boundaries)
```
src/domain/      pure python: types, distance bands, HazardMonitor, scene text,
                 intent rules, Settings, lexicon (home/office/street/transit
                 words + CLIP prompts), conversation memory, sign/place
                 reasoning, room vocabulary/prompts (rooms.py), OCR parsing
                 (floors, dates, prices, routes), ASR transit-word repair,
                 harness schema. No flet, numpy, cv2 or onnx imports.
src/adapters/    I/O: capture/ (OpenCV/flet-camera), detection/ (YOLO26n ONNX
                 + tracker + OpenCV sign shapes), speech/ (Parakeet, VAD,
                 Paradee TTS, earcons, g2p, vocab), models/ (SmolVLM2 registry,
                 MobileCLIP2-S2, gallery, RoomClassifier), ocr/ (PP-OCRv6-small),
                 depth/, segmentation/, traffic_light/, pose/, sensors/, paths.py
src/app/         Assistant: perception loop, alert policy, intents, settings.
                 Flet-free; audio arrives through the `Speaker` port.
                 harness.py is the bounded sign/place model loop.
src/ui/          Flet only: AppBar, preview, panels, settings dialog,
                 FletSpeaker (audio implementation).
```
Rules that matter:
- Model swapping goes through `adapters/models/registry.py`
  (`VISIONASSIST_DESCRIBER`, `register()`); nothing outside `models/` names a
  model. Unknown/broken backends degrade to `UnavailableDescriber`, never crash.
- Sign/place questions (`Intent.SIGN`, `Intent.PLACE`) run through
  `app/harness.ModelHarness`: `domain.harness.schema_for` resolves pronouns,
  OpenCV sign shapes propose crops, MobileCLIP2-S2 confirms the class,
  PP-OCRv6-small reads the crop first (exit letter, route, station, direction),
  and SmolVLM2-500M fills only missing fields (`DescribeRequest.detail=224`).
  Every step is a `HarnessStep`; a missing bundle skips that step. Do not add
  model calls to `Assistant` that bypass the harness for these intents.
- Object vocabulary is one source of truth in `domain/lexicon.py`. Add new
  home/office/street/transit words there; `domain/scene.py` derives aliases and
  spoken labels, and MobileCLIP prompts are singularised there.
- `domain/memory.ConversationMemory` resolves "it"/"there"/"the sign" to what
  the assistant last answered about (90 s, 12 turns), falling back to the
  largest current object. Person pronouns (`he/him/she/her/they/them`) resolve
  to the remembered `kind="person"` referent (box + answer detail), so a chain
  like "who is behind me?" -> "describe him" -> "what is he doing?" keeps the
  same person crop. `remember(..., primary=False)` stores contextual results
  (e.g. `kind="count"`) without replacing the current "it" referent. Count
  results are injected into later VLM describe/reason prompts via
  `_with_memory_context` ("Previously counted: There are 2 cups. Detector
  context: ...") so different models stay consistent. `remember_query()` /
  `last_query()` store the noun the user asked about even when locate/check
  found nothing, so a bare follow-up "How many?" / "Count them" resolves via
  `count_referent()` to the freshest query/count/object noun. Remember a
  `Referent` after every locate/describe/activity/reason/sign/place answer; do
  not resolve pronouns to the largest box directly.
- `domain/asr_repair.repair_transcript` corrects transit mishearings
  (`acid`/`essay`/`asset` -> `exit`, `bust stop` -> `bus stop`) and then runs
  `domain/hotwords.py` (`repair_hotwords`) before intent parsing. Hotword
  repair leaves already-valid intents alone, applies the phrase table and
  one-edit (Damerau-Levenshtein) repair of domain words gated by intent parse
  success (e.g. `lable` -> `label`, `behine` -> `behind`, `kitchin` ->
  `kitchen`, `cealing` -> `ceiling`, `buck` -> `book`, `what do you sea?` ->
  `what do you see?`), guards against singular/plural-only rewrites (`exits`
  stays plural), repairs dropped/clipped lead-ins (`many cups` -> `how many
  cups`, `see the cups now` -> `can you see the cups now`, `you see ...` ->
  `do you see ...`), and for transcripts <= 18 words extracts a recognised
  command clause from noisy multi-clause ASR ("What is hearing is nine of them.
  What's behind me? What's behind me?" -> "What's behind me"). Transcripts
  longer than 18 words are never shortened, so background conversation is
  still ignored. `Settings.asr_repair` ("Correct misheard words and commands")
  switches both off; keep the correction deterministic and offline.
- **Small/far objects:** `YoloDetector.detect_tiled()` runs overlapping
  zoomed tiles (auto 3×2 landscape / 2×3 portrait, each letterboxed to 640),
  maps boxes back to frame pixels and merges them with class-wise NMS +
  containment suppression (`merge_detections`). It is request-time only
  (`Assistant._fine_scan`, fine confidence = `confidence * 0.65`, freezes the
  perception loop via `_describe_active`) for locate/check/describe/scene/
  find/count/object-list contexts, never every perception tick. A whole-frame
  YOLO miss or CLIP whole-frame low score falls back to tiled detection or
  `ClipSearch.best_tile()` before saying "I don't see"; if still missing, the
  reply suggests panning/steadying the camera rather than moving closer.
- **Counting:** `Intent.COUNT` handles "how many X", bare "How many?" / "How
  many are there?", "Count them", "Count the cups" and "Count how many cups";
  bare count resolves the target from `ConversationMemory.count_referent()`
  (last queried noun even if missing). `_describe_count` is async: it runs
  `_fine_scan`, merges scene + tiled detections without double counting,
  verifies low-confidence boxes with CLIP when present, and hedges otherwise.
- Never run ONNX inference or TTS on the Flet event loop: use
  `asyncio.to_thread` (the perception loop and `FletSpeaker` do).
- A capture thread never touches Flet controls; the UI pulls `source.latest()`.

## Camera and models
- **Desktop camera is OpenCV** (`adapters/capture/opencv_source.py`). Android
  and iOS use `FletCameraSource` (`adapters/capture/flet_camera_source.py`) and
  the `flet-camera` extension because OpenCV cannot open a phone camera; the UI
  constructs the `Camera` control and injects the source into `Assistant`.
  `VISIONASSIST_SOURCE`: unset/index = desktop camera, `demo` = synthetic,
  a path = video file.
- **Track motion and person actions.** `domain/kinematics.py` keeps a 2 s
  window per track id and derives speed/approach/lateral direction from the
  existing boxes and `CameraModel.distance_m`; it needs no model. `domain/pose.py`
  runs deterministic rules over MoveNet keypoints; `adapters/pose/movenet.py`
  loads `src/assets/models/movenet/model.onnx` (the float export; the int8
  export gave near-zero scores) on person crops at ~3 Hz. `Assistant._analyze`
  puts `motions`/`activities` into `FrameScene`; `Intent.MOTION` and
  `Intent.ACTIVITY` answer "is that car moving?" and "what is that person
  doing?". If pose is unavailable or abstains (`unknown`), `_describe_activity`
  falls back to SmolVLM2 on the centre/largest person crop with a simple
  sentence prompt (only when the describer is real). Keep the camera ego-motion
  factor when the user is walking, and never let a pose rule claim a fall
  without confidence.
- **Vehicle approach alert.** `Assistant._handle_motion_alerts()` is the only
  automatic motion cue. It requires `alerts_enabled` **and**
  `vehicle_alerts_enabled`, a vehicle label, `moving` + `approaching`, distance
  0.6–3.0 m (the hazard layer owns the close band), the corridor, confidence
  ≥ 0.30, and per-track/global cooldowns. It plays the quiet low two-note
  `Earcons.vehicle()` (or a haptic/one word), never a buzzer and never a VLM
  verdict. Everything else about motion is answer-on-request only.
- Weights live in **`src/assets/models/`** (user decision), gitignored except
  `README.md`. `tools/fetch_models.py` copies Paradee/g2p from the sibling
  `SAT-Words` project when present and downloads everything else from canonical
  Hugging Face / ModelScope URLs. **Runtime is fully offline**: every model is
  loaded from this directory; do not add cloud/API inference or runtime
  downloads. Old YOLO11n/MobileCLIP2-B/Qwen bundles are retired (parked under
  `models-optional/_retired/`, ignored by packaging).
- Flet bundles `src/assets` into packaged builds. Use
  `tools/package_models.py --profile apk` before building (~250 MB core);
  `apk-vision` adds SmolVLM2-500M (~739 MB), `apk-full` adds MobileCLIP2-S2
  (~939 MB); `full` restores everything for local use. The web build excludes
  `assets/models`.
- `src/assets/models/README.md` records provenance, size and licence per model.
  YOLO26n is AGPL-3.0 (Ultralytics); MobileCLIP2-S2 is `apple-amlr` (research);
  SmolVLM2-500M and PP-OCRv6-small are Apache-2.0; Parakeet 110M is CC-BY-4.0
  and **must be credited** in shipped builds.
- Speech input uses **`flet-audio-recorder`** (`FletAudioRecorderMicrophone`,
  16 kHz mono PCM16 streaming) and works on desktop, Android and web. The
  service needs a `Page`, so the UI constructs it and injects it into
  `Assistant`; without a page the app uses `NullMicrophone`.
  `Microphone.record` is **async** now; `_record_with_duck` creates a task for
  it and polls `endpoint.started` to duck alerts. `sounddevice` remains only as
  a dev fallback for `tools/test_wake.py`.
- **ASR isolation:** sherpa-onnx bundles its own ONNX Runtime and corrupts the
  Python `onnxruntime` models (YOLO/TTS/CLIP/SmolVLM2) when loaded in the same
  process. `ParakeetAsr`/`ZipformerAsr` therefore run in
  `adapters/speech/sherpa_worker.py` via `sys.executable`; the main process must
  never import `sherpa_onnx`. VAD (`adapters/speech/vad.py`) uses Silero through
  plain onnxruntime. Do not move ASR back in-process, and do not add
  onnxruntime/YOLO imports to the worker. The worker currently assumes
  `sys.executable` is a Python interpreter, which is true for `flet run` and
  `python src/main.py`; a packaged APK needs a separate worker strategy.
- macOS: `flet-audio-recorder`'s streaming PCM path returns valid-length but
  all-zero buffers, while its WAV file recording captures audio normally.
  `FletAudioRecorderMicrophone` therefore defaults to WAV-file recording on
  Darwin, polls the growing `data` chunk and feeds it to the same
  `LiveEndpoint`; `VISIONASSIST_MIC_MODE=file|stream` overrides the choice.
  Do not switch macOS back to streaming without re-testing wake.
- Android: `flet-audio-recorder` requires `android.permission.RECORD_AUDIO`
  (declared in `[tool.flet.android.permission]`), plus optional
  `MODIFY_AUDIO_SETTINGS` for Bluetooth headsets. `CAMERA` is now declared for
  `flet-camera`/`FletCameraSource`; test the APK on a real phone before
  shipping. `min_sdk_version = 24` is required by the sherpa-onnx wheels, but
  the subprocess ASR worker still needs an Android packaging strategy.
- Intent order in `domain/intents.py`: ROUTE ("take me to Central", "I want
  to go to…", "how do I get to…") and SIGN/PLACE run before the STOP/MUTE/HELP
  controls, so "help me get to Central" is a route and "how do I get out" is a
  sign question, while a bare "help"/"stop" stays a control. ROUTE stores the
  spoken destination in `Request.destination`; "take me there" keeps "there"
  in `Request.reference` for memory. SIGN ("where is the exit", "what does the
  sign say") and PLACE ("is this a bus stop", "which station is this") run
  before CHECK/LOCATE, because "where is the exit" is not a COCO object. CHECK
  ("is there X") and LOCATE ("where is X") answer from live frames; FIND
  ("looking for X") starts a 12 s panning search. SCENE ("what is in front of
  me") must stay last, otherwise a question containing "in front of me" is
  swallowed by it. `canonical_target()` maps everyday words (`mug`) to COCO
  labels (`cup`) through `domain/lexicon.py`.
- Route paraphrases are exact first, then one-edit tolerant ("how do I git to
  Central", "take me too Central"), then `_route_from_keywords` for "how can I
  reach X" / "which bus goes to X". Do not loosen the keyword fallback to any
  sentence containing "to": "how far is it to the station" must stay DESCRIBE
  and "how do I get the cup" must not become a route.
- Navigation is `domain/navigation.py`: `PlaceIndex` (aliases, districts,
  category, duplicate-name ambiguity), `RouteGraph` (Dijkstra, avoids steps when
  a lift route exists), `NavigationSession` (resolve → choose → confirm →
  guide), `Assistant._route_reply` and the multi-turn `navigation.handle()` in
  `ask()`. The graph is `src/assets/navigation/hk_central.json`, generated from
  an OpenStreetMap Central extract (© OpenStreetMap contributors, ODbL 1.0;
  snapshot, not a live router). "yes", "the one on Wellington Street", "repeat",
  "how far" and "where am I" are answered by the session before the normal
  parser; STOP cancels the route. Do not describe the graph as live: it does not
  know closures, lift outages or private access.
- `Assistant._navigation_tick()` advances the route from elapsed time only when
  `nav_simulate_walk` is enabled (default off; turn it on for a laptop demo).
  It must not speak while `listening`, `_processing` or `speaking`, and it
  creates a task for `_say` so the camera loop keeps running. With simulation
  off, `domain/steps.py` detects footfalls from the accelerometer;
  `Assistant.process_motion_samples()` returns the count and the UI calls
  `Assistant.advance_steps()`. This is coarse distance, not GPS.
- Floors come from a barometer, not a model: `domain/altitude.py`
  (`pressure_to_altitude`, median filter, 0.8 m hysteresis) fed by
  `Assistant.set_pressure()` / `set_altitude()`; the UI subscribes to
  `ft.Barometer` plus `ft.Accelerometer`/`ft.Gyroscope` on mobile/web.
  `calibrate_ground()` (or `ground_altitude_m` in
  the map JSON) is required before a floor is trusted; unknown floor means
  silence, never "go down". High floor + street-level destination says go down
  and ask for the lift/exit. Do not add a satellite building-height model for
  this (the DFC2023 nDSM model is documented and rejected in
  `docs/navigation.md`).
- City/skyline questions are `Intent.CITY` and `Assistant._describe_city()`.
  They compare the frame with the local MobileCLIP2-S2 reference gallery
  (`src/assets/vision/`, built from `sample_photos/HK`), then ask the VLM for
  one short city-scene sentence, then append optional OCR text. A city match
  says "This looks like Hong Kong: …"; it must not claim a specific street
  without a readable sign/landmark. "Where am I" and "what is this place" stay
  DESCRIBE room/place and use the "describe the room or place, not the people"
  prompt; do not fold them into CITY.
- Promenade/road questions are `Intent.SURFACE` and
  `Assistant._surface_context()`. The gallery has `promenade` references from
  `sample_photos/Ocean Promenade` and `road` references from the HK street
  photos. `ReferenceGallery.classify()` returns the best kind, runner-up,
  margin and `confident`; a confident promenade win says "This looks like a
  waterfront promenade, not a road." A low margin is an explicit "I can't tell
  road from promenade", not a guess. A scene summary on the harbour front uses
  this context before saying "road". These are unlabelled scene photos; they
  extend the nearest-neighbour context layer, not the YOLO/CLIP weights.
- Bus-stop claims are guarded by the same gallery: `_handle_place()` compares
  the frame with `sample_photos/bus` (`bus_stop`) and `sample_photos/Lamps`
  (`lamp`) embeddings. A strong lamp score rejects "Yes, bus stop" with
  "That looks like a street lamp, not a bus stop." The gallery also has
  `sample_photos/Toilet` (`toilet`) embeddings for `RoomClassifier`. Regenerate
  the gallery with `tools/build_reference_gallery.py`; source photos are not
  bundled, only the embeddings. See `docs/cityscape-and-references.md`.
- Heading is `domain/heading.py`: tilt-compensated magnetometer + accelerometer,
  Hong Kong declination (`nav_declination_deg`) and a Settings compass offset
  (`nav_heading_offset_deg`). The UI subscribes to `ft.Magnetometer` and
  `ft.Accelerometer`; `Assistant.add_magnetometer()` filters the heading and
  passes it to `NavigationSession.set_heading()`. Route start says "turn left
  to face east" only when the first bearing differs by more than 30°. Desktop
  has no magnetometer; keep the compass/path wording working without it.
- Vertical motion is `domain/motion.py` + `adapters/sensors/motion.py`.
  `Settings.motion_backend="auto"` uses a TinyHAR-style ONNX bundle
  (`src/assets/models/tinyhar/`) when present, otherwise the deterministic
  rule classifier. `MotionPipeline` emits one prediction per 0.5 s window hop;
  `Assistant.add_motion_sample()` is the 50 Hz sensor seam and
  `NavigationSession.set_motion()` updates `FloorState.motion`. The model is
  trained/exported by `tools/train_vertical_motion.py`; torch is a
  training-only dependency, never a runtime import. Do not let a motion model
  replace the barometer: it corrects/classifies, it does not measure height.
- OCR is `domain/ocr.py` + `adapters/ocr/rapidocr.py` with bundled
  **PP-OCRv6-small** det+rec+cls ONNX weights under `src/assets/models/ppocr-v6-small/`.
  The `rapidocr` Python package supplies pre/post-processing only; the adapter
  passes exact local model paths so nothing downloads at runtime. `Intent.READ`
  questions (labels, dates, prices, mail, menus, route plates, screens) are
  answered OCR-first and fall back to SmolVLM2 only when no text is found.
  `Assistant.read_floor_sign()` requires confidence >= 0.4 and calls
  `NavigationSession.set_floor_override()`; a sign is a correction, not
  permission to move. The parser handles `12/F`, `Level 3`, `G`, `B1`, `地下`,
  `地庫2` plus dates/prices/temperatures/routes. Missing OCR degrades to an
  unavailable reader, never a crash.
- `parse()` strips safe conversational lead-ins ("can you tell me", "do you
  know", "am i …") and, if exact templates miss, runs `_keyword_request` on a
  clear question cue (where/what/which/describe) plus a domain word before
  tolerant matching. This is what understands "can you tell me where am i",
  "where the cup is", "what environment is this". Keep the keyword fallback
  *before* `_parse_tolerant`: tolerant matching mistakes "where the" for
  "where's" and can steal a valid room/sign question.
- Object answers are verified: `Assistant._detection_verified` asks
  MobileCLIP2-S2 about a low-confidence or non-exact-label crop before claiming a
  match. Open-vocabulary descriptions (keys, glasses) use the best CLIP
  left/centre/right strip and the VLM on that crop. Do not remove this when
  changing matching; it is the main guard against confident mislabels.
- Camera geometry is user-tunable: `camera_hfov_deg` has a Settings slider and
  is shown in the status line (`fov 65°`); `vlm_detail` (96–320 px, multiple of
  32) caps the effective source resolution before SmolVLM2's fixed 512 px
  SigLIP encoder. Sign crops request detail 224 (still 64 image tokens).
- Pronouns (`it`, `this`, `that`, `there`) are kept in `Request.reference` and
  resolved by `Assistant._target_for` against `ConversationMemory`; do not fold
  them into `target` at parse time. `what is this picture` means the whole view
  (DESCRIBE with no target), not an object called "picture".
- Hong Kong sign heuristics live in `adapters/detection/signs.py` and use no
  new weights: green EXIT panel with white glyph, white station panel with a
  red MTR logo, wide dark direction panel with white text, tall yellow/blue
  bus-stop pole. The green icon is expanded to the dark destination panel so
  the VLM can read "Exit B / First Street". Sample photos live in
  `sample_photos/{bus,mtr/{exit,entrance,direction}}`; tests assert one
  candidate of each type. Tune HSV thresholds against those photos, not
  synthetic rectangles only.
- Sign answers are built by `domain/signs.py`, never by string-concatenating
  VLM output: exit letter, English destination (prefer the Latin half of a
  bilingual sign for the English TTS voice), direction, station and route are
  typed fields. Keep a spoken answer under ~18 words.
- Room/place questions (“what is this place”, “where am i”, “what room am i
  in”, “what kind of room is this”, “what is this location”, “describe this
  room”) are `Intent.DESCRIBE` with no target and must stay out of
  `PLACE_PHRASES`/`SIGN_LOCATE_PREFIXES`. `domain/rooms.py` owns the room
  vocabulary/aliases/prompts; `Assistant._room_match()` calls
  `adapters/models/rooms.py` (`RoomClassifier`: MobileCLIP2-S2 text prompts
  for 15 room kinds + reference-gallery evidence, including
  `sample_photos/Toilet` kind `toilet`). A confident room identity answers
  directly “This looks like a toilet or bathroom.”, so SmolVLM2 cannot call a
  toilet a kitchen. Whole-room content questions (`asks_room_contents`:
  “what is inside?”, “what's in here?”, “what is in this room?”, “what is in
  this place?”, “what objects are here?”) list objects with a full-frame VLM
  prompt that includes the room context; if the VLM answer mentions a
  conflicting room type, it is replaced with “This looks like <room>.” plus
  detected objects. Strong outdoor gallery references suppress room guesses.
  Yes/no room checks (“is this a kitchen?”, “am i in the bathroom?”) intercept
  ⁣CHECK, and `is this a toilet/bathroom?` is parsed as SIGN for legacy sign
  tests but intercepted as a room check unless the wording says “sign”.
  Keep room identity/content and room-check paths distinct from the MTR sign
  harness.
- The sign harness must abstain, not guess. A VLM answer containing
  `not clearly visible` / `can't see` / `can't read` (with no concrete field)
  becomes `SignReading(visible=False)`; `ModelHarness._clip_supports` rejects
  weak classes (bus stop, entrance, direction, street, shop, toilet) when
  MobileCLIP2-S2 is below `clip_threshold` and OCR/VLM supplied no route/
  station/direction/platform. This is what stops a yellow bin being announced as a bus
  stop in a room.
- Logging: `Assistant.ask` prints `[scene]` with the exact detections (label,
  score, pixel box) and scene items, and `[answer]` with the final reply. The
  wake loop prints the transcript/rejection reason; the harness prints every
  model step. Use these lines when a user reports a wrong answer.
- `domain/asr_repair.py` is deterministic and domain-gated: `acid`, `essay`,
  `essence`, `asset` -> `exit`, `bust stop` -> `bus stop`, etc., only when a
  place cue is present. Object words and function words are protected. Call it
  once at the edge (`Assistant.ask`/`handle_wake_text`), not inside the parser.
- YOLO `DEFAULT_ALLOWED` includes the useful street classes (dog, umbrella,
  traffic light, wine glass, ...) but `NOISE_LABELS` still hides stop signs,
  benches, hydrants and parking meters from scene summaries.
- `parse()` runs the exact rules first, then `_parse_tolerant()`: a multi-word
  prefix (or a single word ≥5 letters) may be off by one edit. This catches
  "can you fine the cup", "do you sea my keys", "descrive the cup". Short words
  stay exact so "step" cannot become "stop"; unknown text must not invent an
  intent.
- `LiveEndpoint` (streaming Silero) stops the recording ~0.9 s after speech
  ends; `Settings.listen_seconds` is only a cap. ASR/TTS are warmed in
  `Assistant._warm_models` so the first Talk press does not pay a 3 s load.
  `listen()` prints an `[asr]` line with rms/peak/speech length — use it to
  distinguish "mic silent" from "VAD found no speech" from "ASR error". The
  wake loop prints `[wake] heard ... (duration, peak)` for the same reason.
- The microphone path runs a stateful 90 Hz high-pass (`adapters/speech/audio.py`)
  before VAD and ASR, and `Assistant` peak-normalises each utterance before
  Parakeet. This is deliberate: the laptop mic's ~120 Hz rumble dominated the
  noise floor, and low-SNR audio made Parakeet hallucinate fluent sentences
  instead of returning empty. `Settings.vad_threshold` (default 0.4, lower =
  more sensitive) is the user-facing sensitivity knob. VAD keeps 300 ms of
  context on each side of the speech span; 100 ms clipped the first phoneme of
  "Hey Vision" and produced transcripts like "shin".
- `suppress_noise` is off in the recorder configuration: the plugin warns it can
  lower the voice, and our high-pass handles the rumble. `auto_gain` and
  `cancel_echo` stay on.
- Wake word: `Settings.wake_word` defaults to **"hey vision"** and is optional
  because `hands_free=True`; aliases and the tolerant matcher live in `domain/intents.py` (`WAKE_ALIASES`,
  `strip_wake_word`). It matches anywhere in the utterance, accepts a name-first
  form ("vision, what is in front of me"), and tolerates one edit per word
  ("visions", "vison") plus mangled greetings ("day vision", "a vision").
  Clipped/inserted names ("hey shin", "hey sion", "hey revision") are accepted
  next to a greeting or at the start, but incidental uses ("I hurt my shin",
  "television is on") are not.
- **Always-on listening is on by default and hands-free**
  (`Settings.wake_enabled = True`, `Settings.hands_free = True`): no wake
  phrase is required, so questions after the greeting are answered directly.
  `Settings.alerts_enabled` remains off by default. The Settings switch is
  labelled "Wake up (always listen for speech)". Voice/typed toggles:
  `Intent.ALARM` ("alarm on/off", "turn on/off alarm", "enable/disable
  alerts") and `Intent.WAKE` ("wake up on/off", "turn on/off wake up", "wake
  word/phrase on/off", "always listen on/off"); status questions
  `Intent.ALARM_STATUS` / `Intent.WAKE_STATUS` ("is alarm on/off?", "is wake
  up on/off?") answer yes/no and never change state. These toggles are in
  `HANDS_FREE_INTENTS`. When `wake_enabled = False`, Talk/shake/typing still
  work; re-enable with Talk/typed/Settings "wake up on". `SETTINGS_VERSION=2`
  migrates old files that saved `wake_enabled: false` from the silent default
  back to listening once. Unknown speech is ignored. Control commands
  (STOP/MUTE/HELP) stay behind the wake phrase or the follow-up window so
  background TV cannot mute alerts. A bare hands-free command
  longer than `HANDS_FREE_MAX_WORDS` (18) is ignored: a long conversation that
  happens to contain “what is this place” must not answer the TV. Wake capture
  is capped at `WAKE_MAX_SECONDS` (8 s) and ends after
  `WAKE_SILENCE_SECONDS` (0.9 s); explicit Talk retries VAD once at a lower
  threshold when audio is present but Silero found no speech.
- **Nearby-voice gate.** A bare hands-free command must also pass
  `voice_is_near` (`adapters/speech/audio.py`): the inverse-square distance
  estimate from `voice_reference_db`/`voice_reference_distance_m` must be within
  `voice_max_distance_m` (default 1.5 m), and the level must be at least
  `voice_gate_snr_db` (default 6 dB) above `noise_floor_db(samples)`. The levels
  are measured **before** `normalize_peak`; `last_voice_db`/`last_noise_db` feed
  the status line, `last_user_db` (explicit Talk or an accepted wake/hands-free
  utterance) feeds the "Use my last voice level" calibration. The gate is a
  loudness proxy, not speaker recognition; document that. The wake phrase is
  always accepted, even from farther away.
- **Uncalibrated first run.** Until `voice_calibrated` is true, `_voice_near`
  uses only the SNR test (no reference distance), so a quiet microphone does not
  reject the user's first command. The first accepted wake phrase, hands-free
  command, follow-up or Talk press calls `_calibrate_voice` and persists the
  reference; the Settings button can redo it. Do not put the distance test
  before calibration: the generic -28 dB default would silently reject quiet
  users.
- **Peak normalisation is for ASR only, never for the gate.** `normalize_peak`
  would make every voice look close; measure `rms_db` first, then normalise.
- **Never speak a state change that can be re-heard.** STOP is silent (one
  ping) and `ask()` skips `_say` for it; otherwise the always-on mic transcribes
  the assistant's own "Stopped." and the app loops. `FletSpeaker.speak` waits for
  the client's COMPLETED state (with a WAV-duration timeout) so `speaking` stays
  true for the whole answer, and `_is_own_voice` rejects an exact/short-fragment
  echo of the last answer.
- **Duck the alert chime while the user speaks.** `Speaker.duck_alerts` is
  implemented by `FletSpeaker` (12 % volume) and driven by
  `Assistant._record_with_duck`, used by both the wake loop and push-to-talk.
  Push-to-talk passes `duck_immediately=True` (the press is an explicit
  "speaking now" signal); the wake loop ducks when VAD sees speech. Without it,
  a 0.45-volume chime removed "hey vision" from the transcript and the wake rate
  was 0/3; with it, 5/5 at 0.45 and 0.8. Do not remove this when touching audio.
- `listen()` waits 0.2 s after the acknowledgement ping before opening the
  microphone; the Flet one-shot returns when playback *starts*, so without the
  gap the recorder captures the ping and Parakeet can turn it into a word.
  `listen()` also calls `speaker.stop()` first: pressing Talk interrupts a
  playing answer/chime (button barge-in) instead of recording it.
- Android ABI: **sherpa-onnx is not on Flet's wheel index** and its Android
  wheels need a newer libc++ symbol (`std::__ndk1::__hash_memory`) than Flet's
  NDK r27 runtime exports. `tools/android/libcxxshim.cpp` defines it;
  `adapters/speech/sherpa_compat.py` preloads the shim as RTLD_GLOBAL on Android
  before importing sherpa, and every post-build APK must be run through
  `python tools/patch_android_apk.py` (adds + signs `libcxxshim.so`). Do not
  remove the preload or ship an unpatched APK; without the shim the app still
  starts (guarded imports) but ASR/VAD are unavailable. ONNX Runtime's
  "Unsupported platform (android)" warning is benign.
- `tools/test_wake.py` reproduces wake behaviour acoustically: `--alarm` loops
  the chime for a human, `--say "…"` mixes chime + TTS (`--duck` simulates the
  app) for a repeatable A/B. Detection is *currently* the transcript
  fallback: the wake loop records VAD utterances and matches the phrase after
  Parakeet. That is intentional until an openWakeWord model exists — do not
  claim an acoustic KWS in docs. Wake-only plays `Earcons.wake()` (never a
  spoken "Yes?"), opens an 8 s window, and after every answer a
  `follow_up_seconds` (6 s) window accepts commands without the wake phrase
  (unknown intents are ignored, not answered). The wake loop is paused while
  `listening` or `speaking`, with a 0.6 s tail. Design/upgrade path:
  `docs/wake-word.md`.
- Accessibility: keep the Talk button, the **shake-to-talk** service
  (`ft.ShakeDetector`) and typed commands working; wake is never the only way
  to start a request. `ShakeDetector` raises during *construction* on desktop
  (`FletUnsupportedPlatformException`), so `VisionAssistApp.mount()` creates it
  only when `page.web` or `page.platform.is_mobile()`; keep that guard or a
  macOS/Windows launch dies before the UI appears. The startup greeting waits
  until the detector, TTS and ASR are loaded, then says one short sentence:
  "Hi, Vision Assistance is ready." (greet_name is kept in Settings for
  compatibility but is not spoken). Speech is reserved for answers.
- Partial vision: `Settings.ui_scale` (1.0–1.8) and `Settings.high_contrast`
  are applied by `VisionAssistApp` at build time; changing them rebuilds the
  layout (`_rebuild_ui`). The current listening state is the large `mode_text`
  banner, and every colour cue is also written out in words. Do not introduce
  a status that is colour-only or smaller than `_sz(12)`.
- The safety message lives in `app.assistant.SAFETY_TEXT` and is repeated in
  the greeting, `HELP_TEXT`, the README and the in-app Alert legend. It is a
  product requirement, not decoration: this app must never be presented as a
  replacement for a white cane, guide dog or human guide.
- Silero VAD must be fed in `window_size` chunks (512 samples at 16 kHz);
  handing it a whole recording returns almost nothing. `SpeechSegmenter` does
  this; keep it that way. Trimming keeps the contiguous span from first to last
  speech window — do not concatenate segments, it removes pauses and clips
  words at the boundaries.
- Size first: the default bundle is ≈250 MB (YOLO26n 9.9, MoveNet 9.4,
  Paradee 8.5, g2p 12.6, VAD 0.6, Parakeet 136, PP-OCRv6-small 31.7, depth 27.3,
  SegFormer 4.4, traffic light 8.9). Bigger models are opt-in: `--partials`
  adds the streaming zipformer (73 MB), `--vision` adds MobileCLIP2-S2 (198 MB)
  + SmolVLM2-500M (485 MB). Do not make CLIP/SmolVLM2 defaults.
- Speech input defaults to **Parakeet TDT 110M** (offline, 136 MB,
  `model_type=nemo_transducer`): measured 4.6 % WER / RTF 0.055 vs the streaming
  zipformer's 9.2 % / 0.129 on the same 73-clip corpus (`docs/asr-benchmark.md`).
  It cannot emit partials, so "listening" feedback comes from VAD. The wake
  loop is paused while `speaking` and until the client reports COMPLETED, so
  there is no acoustic barge-in; the Stop button, a wake/follow-up "stop" and
  the Talk button are the ways to interrupt. The zipformer is optional
  (`--partials`) only for live word-by-word text. Re-run the benchmark before
  changing this ordering.
- Startup order matters: `start()` loads the detector, then `_warm_models`
  warms **TTS, then ASR, then says the greeting** ("Hi, Vision Assistance is
  ready."). `_warming` freezes the perception/wake loops until ASR finishes so
  the greeting only plays once the startup models are ready. OCR/CLIP/SmolVLM2
  still load lazily on first use; do not put the VLM into startup warm-up (it
  delayed the greeting to ~30 s on a busy CPU).
- `Settings.describer` defaults to **"auto"**: SmolVLM2-500M when its bundle is
  present, the template describer otherwise. The adapter is
  `adapters/models/smolvlm2.py` over `smolvlm_runner.py`: q4 ONNX vision
  encoder + token embeddings + merged decoder, greedy decode with KV cache,
  repetition guard (repetitive garbage becomes an empty answer so the harness
  abstains). Prompt policy lives in the adapter: one short question, system
  note caps answers at 15 words, `clean_description` trims to one sentence/20
  words. `Settings.vlm_detail` (192 default, 96–320) caps the effective source
  resolution before the fixed 512×512 SigLIP encoder; sign crops request 224.
  Do not run the VLM and the detector at once: `_describe_active` freezes the
  perception loop for the ~1–1.5 s inference. The VLM is loaded lazily on the
  first description/question, never during startup. Old settings naming Qwen
  resolve through migration aliases in `registry.py`.
- Free-form visual questions: intents win; when nothing matches and the
  utterance starts with an open question word (`looks_like_question`),
  `_answer_question` sends the text plus the crop of the mentioned/largest
  object to the describer. It never runs with the `fake` describer, so tests and
  model-less installs keep the "didn't catch that" reply. Keep the question
  short and the answer one sentence; small VLMs ramble otherwise.
- Place-content questions (`asks_place_contents`: "what are in the kitchen?",
  "what objects are there in the kitchen?", "what objects are here?",
  "can we see any objects here?", "what objects are on this table?",
  "what are these/those?", "what are all the visible objects?",
  "what can you see in the kitchen?", "name/list the things in the kitchen",
  "what's inside the fridge?") parse
  as full-frame `DESCRIBE` with a two-complete-sentence "describe the main
  objects" prompt (no bare comma list; bare lists are converted to "I can see
  X, Y and Z.") + detector context (never overridden by the room-description
  prompt); adding "tell me/do you know/what do you see on/in ..." variants;
  `ON_PLACE_QUESTION` catches "what on the table?"/"what are on the table?" as
  REASON; hotword repair fixes "what are the table" -> "what is on the table";
  they are
  guarded against stealing "what is in front of me"/"around me" (SCENE) and
  "what is on the table/label" (REASON/READ). `Intent.SCENE` with no detector
  items falls back to the VLM for "what do you see?" when a real describer is
  present.
- Additional intents: `Intent.COUNT` ("how many people/cups are there?"),
  `Intent.TIME` ("what time is it?"), `Intent.BRIGHTNESS` ("is it
  bright/dark/dim here?" from frame luminance) and `Intent.CROWD` ("is it
  crowded here?"). "What is X holding?" and floor-clean/spill questions are
  `Intent.REASON` (person crop for he/she/they pronouns). "Is this path/road
  clear?" is `Intent.GROUND`; "what does this map say?" is OCR-first READ;
  `seat` aliases to `chair`, `people` to `person`. Low-confidence detector
  boxes (< `Assistant.UNCERTAIN_SCORE = 0.60`) are answered with "I am not
  sure" / "It could be..." in locate, describe, count, crowd and scene
  summaries; CLIP verification distinguishes a confirmed low box from a
  marginal one. Do not blanket-hedge a whole answer for one marginal extra
  box: scene summaries use `_primary_scene_certain` (only the main/largest
  item gates "I am not sure", with CLIP confirmation when its YOLO score is
  low) and crowd answers hedge only when no person is confident or the
  majority are marginal.
- "What is X like?" / "what's X like?" is `Intent.DESCRIBE` (`_parse_like` in
  `domain/intents.py`), including "what is he like?" -> person crop (centred
  person first) and object targets -> CLIP/VLM full-frame fallback. `Describe
  him/her/them` maps the pronoun to `person` in `_describe`.
- Reading and reasoning intents: `Intent.READ` is OCR-first for labels,
  dates, prices, mail, menus, route plates and appliance/screen text; it only
  calls the VLM when OCR returned nothing. `Intent.REASON` handles visual
  state/attribute questions (clothing sides/stains, stove/lock/blinds state,
  one-way street, crosswalk, empty seat, wet floor, store open, what is on X,
  dropped items) with a cautious VLM prompt and honest abstention. `_describe`
  falls back to the whole frame for colour questions about unboxed items
  (shirts/socks) when a real VLM is present. Sign questions stay in the harness.
- Open-vocabulary search uses **MobileCLIP2-S2** (`adapters/models/clip.py`,
  198 MB fp16, 256×256 input, 512-d embeddings). It is loaded lazily, embeds
  the query once (cached, padded with id 0 to 77 tokens per `model_config`),
  then scores frames; a hit gets localised by scoring left/centre/right strips.
  When the whole-frame score is below threshold, `ClipSearch.best_tile()`
  scores zoomed overlapping tiles (`Assistant._clip_position` / `_run_search`)
  so small or off-centre objects are not lost to the center crop.
  Threshold default **0.22**; S2 scores on real photos: green pedestrian light
  0.39 vs red 0.32, lamp photo street-lamp 0.30 vs bus-stop 0.21, bus-stop
  photo bus-stop 0.33 vs lamp 0.20. Image encoding is ~60–80 ms on this CPU.
  The RuteNL MobileCLIP2-B/S2 exports were broken (image tower overflowed to a
  constant vector); the AX1Y2JP export is the verified one. Rebuild the
  reference gallery after swapping weights.
- `tools/fetch_models.py` checks exact byte counts: model repos that reuse
  filenames (the zipformer releases do) are refreshed instead of silently kept.

## Audio gotchas (Flet)
- Never construct `flet_audio.Audio` with `src=None`; the client service init
  throws and `play()` hangs. Construct lazily with a valid `src`.
- On macOS `fta.Audio(src=bytes)` makes the audioplayers plugin write into
  `~/Library/Caches/com.appveyor.flet/`, which it does not create; that raises
  `PathNotFoundException` on a fresh client. `FletSpeaker` writes each WAV to a
  temp file and passes the absolute path instead (Flet resolves an existing
  path as a device file); web keeps raw bytes.
- Assign `src`, call `page.update()`, wait for `on_loaded`, then `play()`.
- `ReleaseMode.LOOP` for alert patterns (sample-accurate), `ReleaseMode.STOP`
  for one-shots (instant replay). There is no `stop()`; use `pause()`.
- `ft.HapticFeedback` is a service: `page.services.append` + `page.update`;
  it is a no-op on desktop.

## Alert design rules (do not regress these)
- **Path alerts are off by default** (`Settings.alerts_enabled = False`). The
  user enables them with the title-bar speaker button, the “Alarm sounds
  for path alerts” Settings switch, or voice/typed “alarm on” / “turn on
  alarm”; “alarm off” disables. “is alarm on/off?” reports status. When on,
  the rules below apply.
- Default is a **soft two-note chime**, not a buzzer. No continuous tones, no
  square waves, no high-duty-cycle beeping: those read as alarm and mask
  traffic/footsteps.
- **Distance is metric, not apparent size.** `domain/distance.py` uses
  ground-plane pinhole geometry: `Z = h / tan(pitch + atan((y_bottom - cy) / f))`
  with `f` from `hfov_deg`. A box bottom at/above the horizon returns `None`
  and never alerts. Do not replace this with an area/size ratio: a door at 4 m
  and a mug at 0.5 m can fill the same share of the frame.
- Alerts start at `alert_near_m` (default **1.0 m**) and escalate at
  `alert_close_m` (**0.6 m**); a 0.1 m hysteresis band prevents chatter. Nothing
  beyond 1.0 m makes a sound. These thresholds apply to *calibrated* metres
  (`distance_scale`), so the two settings must be tuned together.
- **Clipping overrides geometry.** A box filling ≥75 % of the frame height is
  `very close` regardless of geometry; below that, a large box (≥50 % height)
  whose bottom sits in the lowest ~1.5 % of the frame also counts as clipped
  (`is_very_close`). The contact point is then outside the image and the
  distance saturates near 1 m. Such objects are
  forced to `Band.CLOSE` and spoken as "very close" — do not try to fix this
  with `distance_scale`, there is no data below the frame.
- Distance = rhythm, direction = stereo `balance`, height = pitch. Alerts fire
  only on band change.
- Speech is for answers on request. The only exception is the `voice` alert
  style, which says one word ("Careful.") when something is close.
- Styles: `soft` (default), `ticks`, `voice`, `haptic`, `off`, selectable in
  Settings (`Settings.alert_style`) and in `domain.types.AlertStyle`.
- Objects on a table: `surface_height_m` (default 0 = floor) moves the contact
  plane for `SURFACE_LABELS` (phone, cup, bottle, laptop, book, …). Hazards
  always use floor geometry so a table cannot make a person look close. With
  camera 1.1 m / surface 0.75 m a phone reads ~0.65 m instead of ~2 m. This is
  separate from `distance_scale`; set the surface first, then calibrate.
- Defaults describe the laptop demo: `camera_height_m = 1.1`, `surface_height_m
  = 0.75`. Settings has presets ("Laptop on a desk", "Wearable") and the
  geometry sliders use `on_change_end` to apply live, so a stale dialog cannot
  leave the app measuring against the wrong plane. Status shows `surface 0.75 m`
  when active.
- Camera calibration lives in Settings: `camera_height_m` (default 1.1),
  `camera_pitch_deg` (20°, downward), `camera_hfov_deg` (65°), and
  `distance_scale` (default 1.0). The scale is a one-number fix for the
  floor-point assumption: a laptop webcam sees desk objects at its own height
  and over-reports by roughly the same factor (~3×). `calibrate_scale()` and
  the Settings "Calibrate" button derive it from one known distance; keep the
  scale at 1.0 for a floor-facing wearable and fix height/tilt instead. With a 20° tilt
  the bottom frame edge is ~1 m away; with 0° it is ~2.2 m, so "close" alerts
  are physically impossible without tilt. Quote metres in half-metre steps
  below 3 m, whole metres above.

## Testing notes
- 1014 unit tests, no camera or audio device required.
- Reading/reasoning coverage: `tests/test_reading.py` (new intent set, OCR
  parsers, real PP-OCRv6-small read of an MTR exit photo, YOLO26n name/labels,
  OCR-first assistant reply, VLM fallback, cautious reasoning prompt, room
  identity/content/check prompts and conflicting-room guard);
  `tests/test_vlm.py` (SmolVLM2 prompt template, preprocessing, cleaning,
  legacy Qwen setting migration).
- Sign/place coverage: `tests/test_signs.py` (parsing, concise answers, HSV
  candidates on the sample photos), `tests/test_harness.py` (schema, loop,
  evidence, missing-model degradation), `tests/test_memory.py` (pronouns,
  expiry), `tests/test_asr_repair.py` (conservative repair),
  `tests/test_lexicon.py` (vocabulary/CLIP prompts). Keep these model-free with
  stubs; the sample-photo tests skip if `sample_photos/` is absent.
- Route coverage: `tests/test_route_intents.py` (paraphrases, destination
  extraction, tolerant ASR slips, and the negative cases that must stay
  LOCATE/DESCRIBE/PLACE/SIGN/FIND/HELP). `tests/test_navigation.py` covers
  place ambiguity, district choice, lift routing, turn/arrival cues,
  cancellation and floor advice; keep it model-free. `tests/test_heading.py`
  covers tilt compensation, declination and circular averaging;
  `tests/test_steps.py` covers footfall detection. `tests/test_motion.py`
  covers window buffering, the rule classifier and the TinyHAR unavailable
  fallback; `tests/test_ocr.py` covers floor-label parsing and degraded OCR;
  `tests/test_reading.py` exercises the real PP-OCRv6-small bundle when present.
  `tests/test_gallery.py` covers city/lamp/bus/promenade reference matching and
  the toilet room classifier (reference + text-prompt paths, outdoor negative);
  the bus-stop guard is tested with a fake gallery so it stays fast.
- Navigation graph provenance: `src/assets/navigation/hk_central.json` is
  generated by `tools/build_osm_graph.py` from an OSM extract (© OpenStreetMap
  contributors, ODbL 1.0). Regenerate it with the queries in
  `src/assets/navigation/README.md`; keep the attribution fields.
- Reference-gallery provenance: `src/assets/vision/reference_gallery.npz` is
  built from the user-provided `sample_photos/HK`, `Lamps` and `bus` photos by
  `tools/build_reference_gallery.py`. Verify the source photo licences before
  distributing the embeddings; the originals are not bundled.
- Traffic-signal data and safety policy: `docs/traffic-signals.md` plus
  `sample_photos/traffic_signs/manifest.csv` and
  `tools/label_signals.py` (crop proposals, reviewed boxes, scene-safe
  train/val split). There is no signal model yet; do not train or ship one
  until the class counts and licence column in the manifest are real.
- `tests/conftest.py` redirects `domain.settings.default_path` to a temp file;
  `apply_settings` saves as a side effect, so without it a test run would
  rewrite the user's real `settings.json`. Keep that fixture autouse.
- `test_yolo.py`, `test_paradee.py`, `test_asr.py`, `test_clip.py`, `test_gallery.py`,
  `test_vlm.py` and `test_reading.py` auto-skip model tests when assets are missing.
- `tests/test_assistant.py` shows the pattern for new tests: stub detector,
  stub source, `RecordingSpeaker`; drive `Assistant._analyze` twice because the
  tracker confirms on the second hit. Hands-free, echo-guard and silent-STOP
  tests live at the end of the same file.
- There is no Flutter integration test: do not add one until `cmake` exists.

## Settings traps
- `Assistant.apply_settings()` compares against `self._applied`, a snapshot
  taken **before** the UI mutates the shared `Settings` object. Comparing with
  `self.settings` silently skipped ASR/describer reloads because the dialog had
  already written the new value into it. Do not "simplify" this back.
- `Settings.save()` is called by `apply_settings`; a failure is stored in
  `Assistant.settings_error`, shown in the status card and in a red SnackBar.
  Never swallow a save error: the symptom is "my settings revert on restart".
- `VisionAssistApp._rebuild_ui()` is required after `ui_scale` or
  `high_contrast` changes because font sizes/colours are baked into controls.
  The Save handler does this only when one of the two changed.
- `Assistant.apply_settings()` must also update `self.harness.describer` when
  the describer backend changes, `self.harness.clip_threshold` when the CLIP
  threshold changes, and `self.harness.text_reader` when the OCR backend
  changes. The harness holds its own references; forgetting them leaves sign
  questions using the previous model/threshold.
- `Settings.asr_repair` is a plain boolean; no `normalized()` clamp is needed.
  The Settings switch is labelled "Correct misheard words and commands" and
  the save test covers the persisted value.
- Opening Settings calls `Assistant.pause_wake()` and sets `_settings_open`;
  the preview loop and `_refresh_status` stop pushing page patches, so a
  server-side value cannot race a slider/switch mid-edit. Closing resumes both.
  Close the dialog by the stored `_settings_dialog` reference, not
  `page.pop_dialog()`: a SnackBar may be above it.

## Flet 1.x API traps
- Buttons take `content=` (`ft.FilledButton(content="Save")`), not `text=`.
- `ft.Image` requires `src` (use the 1x1 `BLANK_PIXEL` in `ui/app.py`) and
  **`gapless_playback=True`**; without it Flutter blanks the image for a frame
  on every provider change, which is the flashing preview at camera rate.
- `ft.run(main)`, `ft.Icons.ADD`, `ft.Alignment.CENTER` (enum members).
- Handlers get `ft.Event[Control]` with `e.control` / `e.page`.
- Update after mutating controls (`page.update()`), and always after assigning
  a service property.
- `fta.Audio.play()` returns when playback starts, **not** when it ends. To
  keep the wake loop from hearing the assistant, `FletSpeaker.speak()` waits on
  `on_state_change` for `AudioState.COMPLETED`/`STOPPED`, with a WAV-duration
  timeout. `stop()` sets the same event so an interrupted `speak()` releases.
  Do not remove this wait or the app loops on its own "Stopped.".
- `Stop` is intentionally silent: `ask()` skips `_say` for `Intent.STOP` and
  `_respond` plays one ping. Speaking "Stopped." re-enters the always-on mic.
- Feedback after Save uses `page.show_dialog(ft.SnackBar(ft.Text(...)))`; it is
  a `DialogControl` in Flet 1.x. Show green for success, red for a save error.
- `Switch`/`Slider` client values are synced to Python via
  `UPDATE_CONTROL_PROPS` even without an `on_change` handler; reading
  `switch.value` in a Save handler is safe.
- **Never `pkill -f flet`** — it also kills OpenCode's `flet mcp` child, and
  `flet run` spawns the app in its own session, so killing the CLI process
  group leaves it running.
- **sherpa-onnx / onnxruntime native conflict (macOS and Linux wheels).**
  sherpa-onnx 2.0.1 bundles ONNX Runtime 1.28.2. The Python `onnxruntime`
  package must stay on a compatible ABI (`onnxruntime>=1.28.0,<2.0`). With
  1.27.0, loading ASR first corrupts the other ORT models: CLIP scores collapse
  from ~0.3 to ~0.03 (`pytest tests/test_asr.py tests/test_clip.py`) and the app
  can crash while YOLO/TTS are live, which looks like the Flet client vanishing
  during/after ASR load. Do not downgrade onnxruntime to “fix” a model error.
- **macOS 27 + Flet 1.1 Impeller crash.** Flet 1.1 renders desktop apps with
  Impeller by default; Flutter's Impeller/Metal path can crash the client a few
  seconds after launch (flutter/flutter#192829). The symptom is the GUI
  disappearing and the client showing its reconnect/loading screen, with
  `RuntimeError: Session closed` from `Audio.play`/`page.update()` as a
  consequence. `pyproject.toml` sets `[tool.flet.macos] impeller = false` and
  `src/main.py` sets `FLET_NO_IMPELLER=true` for direct runs; `run.sh` does the
  same for `flet run`. Flet 1.1.4's `flet run src/main.py` reads pyproject from
  `src/`, not the repository root, so use `./run.sh`, `flet run` from the repo
  root, or `flet run --no-impeller src/main.py`. Do not remove this setting.
- A smoke-test `flet run` leaves `src/main.py` alive (parent pid 1) and it keeps
  `/dev/video0` open, so the next launch reports a busy camera. Kill that exact
  PID; `fuser -v /dev/video0` tells you which one. `OpenCVSource` retries a busy
  device every 2 s and shows the reason in the preview placeholder, so a
  transient conflict recovers without a restart.
