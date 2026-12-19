<!-- Author: David Li, SISHK -->

# Plan — VisionAssist

Decisions behind the demo. Product goals and the original shortlist live in
`plan.txt`; `VisionAssistant Project Plan.rtf` records the 2026-12-18 review
updates (YOLO26n, MobileCLIP2-S2, SmolVLM2-500M, OCR-first reading). This file
is the current intent.

Product shape: a Flet app that watches a camera, warns about obstacles
**without talking**, and answers questions about what is in front of the user
— on a laptop for the demo, on Android later. **It is an assistive aid, not a
primary mobility device**; the cane, guide dog or human guide remains primary.

## Status (2026-12-18)

| Phase | State |
| --- | --- |
| P0 skeleton — domain/adapters/app/ui boundaries, tests | **done** (1014 unit tests) |
| P1 say the scene — OpenCV camera, YOLO26n, tracker, Paradee TTS | **done** |
| P2 reflex loop — corridor filter, metric distance bands, soft chimes, haptics | **done** |
| P3 ask — VAD + Parakeet ASR | **desktop push-to-talk + hands-free + "Hey Vision" transcript wake wired**; acoustic KWS not wired |
| P4 find — open-vocabulary search | **done** (MobileCLIP2-S2 fp16, threshold 0.22, ~60–80 ms/img) |
| P5 describe/reason — SmolVLM2-500M q4 ONNX + OCR-first reading | **done** (~1–1.5 s/answer, 512-px SigLIP, repetition guard, template fallback) |
| P6 mobile — flet build, on-device TTS/ASR | **partial**: flet-camera source, WAV/stream mic, APK profiles; Android ASR worker strategy still open |
| P7 navigation — routes, places, turn cues, altitude, traffic | **OSM demo**: paraphrase → place index → duplicate-name choice → confirm → OSM graph route → turn/arrival cues; heading/footfall/barometer/lift advice; no GPS or live closures |

### Update 2026-12-18 (project plan review)

Completed in this pass:

- **Model swaps:** YOLO11n → **YOLO26n** (NMS-free end-to-end ONNX),
  MobileCLIP2-B → **MobileCLIP2-S2** (fp16, 198 MB, 256 px; broken RuteNL
  exports replaced with the verified AX1Y2JP export), Qwen3.5-0.8B →
  **SmolVLM2-500M-Video-Instruct** q4 ONNX (485 MB, runs on CPU in ~1–1.5 s,
  old `qwen` settings migrate via registry aliases).
- **OCR:** bundled **PP-OCRv6-small** det+rec+cls weights (31.7 MB) and made
  `Intent.READ` OCR-first for labels, expiry dates, cooking instructions, mail,
  bills, receipts, menus, addresses, bus route plates, temperatures/cycles and
  screen errors. Sign harness now runs OCR on the candidate crop before the
  VLM; exact exit/route/station/direction fields skip the VLM entirely.
- **Wider blind-user question coverage:** new `Intent.READ` and `Intent.REASON`
  paths plus expanded intents for clothing colour/side/stain, appliance/
  lock/blind checks, dropped items and pet location, walk signal/traffic/cars
  coming, one-way street, crosswalk/curb cut, empty seat, blocked sidewalk,
  stairs, wet floor/puddle, store open, menu board and “what is on X”. Expanded
  lexicon covers clothing, packaged products and household appliances.
- **Safety and honesty:** SmolVLM2 prompt policy keeps answers short, omits
  example answers from sign prompts (prevented copied “Exit B, First Street”),
  adds `not clearly visible` abstain instruction, detects repeated token loops
  and returns no answer; reading answers are phrased as observations; cautious
  caution for stove/lock/blind/door/store questions.
- **Cleanup:** removed Qwen adapter/tests, retired old weights to
  `models-optional/_retired/`, rewrote fetch/package scripts for the new
  bundles and exact byte checks, rebuilt the reference gallery with S2,
  updated docs/model inventory, added semantic labels/tooltips to UI controls,
  removed stale egg-info/pycache and updated pyproject (`rapidocr>=3.10`).

### Update 2026-12-19 (small objects, counting, ASR repair)

- **Small/far objects:** YOLO26n gains a request-time overlapping-tile
  detector (`detect_tiled`) and MobileCLIP2-S2 gains `best_tile()`; locate,
  check, find, describe, scene, count and object-list questions fall back to
  the zoomed pass instead of requiring the user to move closer. Missing-object
  replies suggest panning/steadying the camera, not approaching.
- **Counting:** bare follow-ups (“How many?”, “Count them”, “Count how many
  cups”), `ConversationMemory.remember_query`/`count_referent`, async
  `_describe_count` with tiled detections merged/deduped and CLIP verification
  of low-confidence boxes.
- **ASR repair database:** expanded observed mispronunciations and phrase
  fixes (`what do you sea?`, `what are texts/jacks?`, `what is this buck?`,
  `kitchin`/`cealing`/`countert`, `Many cups.`, `Can't how many?`,
  `See the cups now.`), plus plural protection and observed noisy-transcript
  command recovery.
- **Room recognition:** `domain/rooms.py` + `adapters/models/rooms.py`
  classify 15 room types with MobileCLIP2-S2 text prompts and the rebuilt
  reference gallery (43 refs including `sample_photos/Toilet` toilet
  anchors). “What is this place?”/“Where am I?” answer directly from a
  confident room match; “What is inside?”/“What is in here?”/“What is in this
  room?” list contents with room context and a conflicting-room guard;
  “Is this a kitchen?”/“Am I in the bathroom?” perform room yes/no checks.
  Strong outdoor references suppress room guesses.

### Remaining work (in priority order)

1. **Acoustic wake word** — "Hey Vision" is still matched on the Parakeet
   transcript; a custom openWakeWord model and a 2 s pre-roll ring buffer would
   remove "transcribe everything" and the ~1 s wake latency. Plan/acceptance
   tests: `docs/wake-word.md`.
2. **P6 mobile** — flet-camera source, microphone fallback and packaging
   profiles exist, but the sherpa-onnx subprocess ASR worker still assumes
   `sys.executable`; an Android packaging strategy, echo cancellation for voice
   barge-in, and on-device testing are needed. Patch every APK with
   `tools/patch_android_apk.py`.
3. **Safety/UX audit** — voice "stop" during TTS (needs AEC/ducker), obstacle
   classes COCO lacks (stairs/glass doors), a TalkBack semantics pass on real
   Android, spoken startup state. The app already states it is not a primary
   aid in the greeting, Help, README and Alert legend.
4. **Evaluation + ops** — a small labelled set for detection/intents/OCR
   readings (exit letters, expiry dates, prices), latency on a phone, `git
   init`/CI, `cmake` so Flet integration tests can run, licence attribution
   screen (AGPL YOLO26n, CC-BY Parakeet, Apple CLIP licence).
5. **Navigation P7** — live closure/lift data, absolute position/GPS and live
   re-routing, traffic observation with abstention/alert arbitration, optional
   LLM slot-filling behind a registry (rules remain default).

Camera decision: **OpenCV on desktop** for the demo; **flet-camera** on
Android/iOS because OpenCV cannot open a phone camera. `VISIONASSIST_SOURCE`
selects camera / video file / synthetic `demo`.

## Model selection (updated 2026-12-18)

Rule: ONNX (or GGUF) only. No torch, no transformers, no cloud in the runtime
path. Every model sits behind a protocol + registry entry so a swap is one
adapter file, never a UI change. Speed comes from YOLO/CLIP/OCR first; the VLM
is reserved for reasoning and fallback.

| Role | Component | Location | Size | Licence | Source |
| --- | --- | --- | ---: | --- | --- |
| Detection | **YOLO26n** ONNX + COCO map | `src/assets/models/yolo26n/` | 9.9 MB | AGPL-3.0 (Ultralytics) | `onnx-community/yolo26n-ONNX` |
| Person pose | MoveNet SinglePose Lightning | `movenet/model.onnx` | 9.4 MB | Apache-2.0 | `Xenova/movenet-singlepose-lightning` |
| Speech out | Paradee-8M v1.3 int8 + config + LICENSE | `paradee/` | 8.5 MB | Apache-2.0 | `sahilmahendrakar/Paradee-8M-v1.3` (copied from `SAT-Words`) |
| G2P | misaki English lexicons | `g2p/` | 12.6 MB | Apache-2.0 | `hexgrad/misaki` |
| Speech gate | Silero VAD int8 | `silero-vad/silero_vad.onnx` | 0.6 MB | MIT | `onnx-community/silero-vad` |
| Speech in (default) | Parakeet TDT 110M int8 | `asr-parakeet-110m/` | 136 MB | **CC-BY-4.0 (NVIDIA)** | sherpa-onnx export |
| Speech in (optional `--partials`) | Streaming zipformer EN int8 | `asr-zipformer-en/` | 73 MB | Apache-2.0 | `csukuangfj/...2023-06-26` |
| OCR | **PP-OCRv6-small** det + rec + line cls | `ppocr-v6-small/` | 31.7 MB | Apache-2.0 | RapidAI RapidOCR v3.10.0 |
| Depth | Depth Anything V2 Small quantised | `depth-anything-v2-small/` | 27.3 MB | Apache-2.0 | `onnx-community/depth-anything-v2-small` |
| Surface | SegFormer-B0 ADE20K quantised | `segformer/` | 4.4 MB | NVIDIA SegFormer | `Xenova/segformer-b0-finetuned-ade-512-512` |
| Signal | Autoware pedestrian MobileNetV2 | `traffic-light/` | 8.9 MB | Apache-2.0 | `AutowareFoundation/traffic_light_classifier` |
| Open-vocab search | **MobileCLIP2-S2** fp16 (optional `--vision`) | `mobileclip2-s2/` | 198 MB | `apple-amlr` | `AX1Y2JP/MobileCLIP2-S2-ONNX` |
| VLM | **SmolVLM2-500M-Video-Instruct** q4 ONNX (optional `--vision`) | `smolvlm2-500m/` | 485 MB | Apache-2.0 | `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` |

Learned details:

- YOLO26n's ONNX export returns pre-NMS `logits [1,300,80]` and normalised
  `cx,cy,w,h` `pred_boxes [1,300,4]`; sigmoid + letterbox inverse in
  `adapters/detection/yolo_onnx.py`. It is markedly faster than YOLO11n on CPU
  and keeps the same 80 COCO labels.
- The RuteNL MobileCLIP2-B and S2 ONNX exports were numerically broken (image
  tower output collapsed to a constant vector after activation overflow). The
  AX1Y2JP S2 export (fp16, opset 23, ORT ≥1.22) is verified: green pedestrian
  light 0.39 vs red 0.32 on the test photo, street lamp 0.30 vs bus stop 0.21
  on the lamp photo, bus stop 0.33 vs lamp 0.20 on the bus-stop photo. S2 uses
  256×256 inputs and pads token ids with 0, not EOS. The reference gallery was
  rebuilt with S2.
- SmolVLM2 uses a fixed 512×512 SigLIP encoder producing 64 image tokens
  (pixel-shuffle 4), separate token-embedding graph (Llama-style vocab 49280),
  and a merged decoder with KV cache. Greedy decoding takes ~1.0–1.5 s on this
  CPU. `vlm_detail` caps effective source resolution before the 512 canvas.
  A repetition guard discards token loops (e.g. "E, E, E …") as unreadable.
- PP-OCRv6-small runs at ~0.15–0.4 s per frame; the recognition ONNX embeds its
  character list. `rapidocr` supplies pre/post-processing only and is pointed
  at the bundled files explicitly. On the sample MTR exit sign it reads
  `EXIT A / New Jade Gardens` even when the VLM fails; the sign harness prefers
  OCR fields and only calls the VLM when fields are missing.
- Paradee is torch-free and Android-ready; the fetch script extracts lexicons
  from misaki's data directory so misaki's `Python<3.13` pin never applies.
- Only four English voices are usable with bundled lexicons; Hindi/French/
  Spanish need eSpeak NG on device.
- Parakeet is both more accurate and faster than the streaming zipformer on the
  73-clip corpus (4.6 % vs 9.2 % WER, RTF 0.055 vs 0.129). Zipformer remains
  opt-in for live partials.

### Deferred or rejected

| Model | Why not now |
| --- | --- |
| YOLO11n | replaced by YOLO26n; retired. |
| MobileCLIP2-B | replaced by S2 (198 MB vs 578 MB, faster); retired. |
| Qwen3.5-0.8B VLM | replaced by SmolVLM2-500M (485 MB vs 737 MB, ~1–1.5 s vs 3–5 s); retired, old settings alias to SmolVLM2. |
| Qwen3-ASR-0.6B | superseded for English by Parakeet 110M; revisit for multilingual. |
| Quantised MobileCLIP2-S0/S2 RuteNL exports | S0 untouched/untested; RuteNL S2 export collapsed numerically; use verified AX1Y2JP S2. |
| Kokoro-82M / Piper | redundant: Paradee is 8.5 MB and integrated. |
| `qualcomm/YOLOv11-Detection` | AGPL + QNN export path; plain YOLO26n ONNX runs on CPU. |
| OWLv2-base int8 | true open-vocab boxes; only if CLIP gallery + COCO labels fail P4. |
| LFM3-Omni-2B Q4 + mmproj | too large and no llama.cpp wheels for 3.14 / no cmake. |
| DFC2023 nDSM | satellite building height, not personal altitude; rejected. |
| Traffic-signal Full dataset/model | only 7 usable crops; policy/schema ready in `docs/traffic-signals.md`. |

Size budget, smallest useful demo first:

| Bundle | Contents | Size |
| --- | --- | --- |
| **Default / apk** | YOLO26n 9.9 + MoveNet 9.4 + Paradee 8.5 + g2p 12.6 + VAD 0.6 + Parakeet 136 + PP-OCRv6-small 31.7 + depth 27.3 + SegFormer 4.4 + traffic light 8.9 | **≈250 MB** |
| `apk-vision` | + SmolVLM2-500M (485 MB) | ≈739 MB |
| `apk-full` | + MobileCLIP2-S2 (198 MB) | ≈939 MB |
| `full` | + streaming zipformer if fetched (`--partials`, 73 MB) | ≈1.0 GB |

No model is committed to git. Old bundles are parked in
`models-optional/_retired/` (gitignored) and ignored by `package_models.py`.

### Asset layout and rules

```
src/assets/models/           # gitignored except README.md
  yolo26n/ movenet/ paradee/ g2p/ silero-vad/ asr-parakeet-110m/
  ppocr-v6-small/ depth-anything-v2-small/ segformer/ traffic-light/
  mobileclip2-s2/ smolvlm2-500m/   # optional, --vision
  README.md                  # provenance, size, licence per model
tools/fetch_models.py        # copies Paradee/g2p siblings, downloads canonical sources
```

- Weights live under the app root so `flet build` bundles the selected
  profile; `tools/package_models.py` parks optional/retired bundles.
- Paths resolve through `adapters/paths.py` (`FLET_ASSETS_DIR`,
  `VISIONASSIST_MODELS_DIR`, `VISIONASSIST_YOLO_MODEL`,
  `VISIONASSIST_SMOLVLM_DIR` legacy overrides).
- Each fetch entry has exact byte counts; stale files are refreshed.

### Language

English-only for v1 end to end (both ASR models are English; Paradee only has
English lexicons bundled). Hindi/French/Spanish would need eSpeak NG on device
plus a multilingual ASR.

## Runtime shape

Three loops with separate latency budgets.

| Loop | Cadence | Models | Output | Budget |
| --- | --- | --- | --- | --- |
| Reflex | ~6 Hz, always on | YOLO26n + tracker + band policy | chime/haptic only | <200 ms |
| Cognition (reading) | on request | live VAD endpoint → Parakeet final → rules → PP-OCRv6-small → SmolVLM2 only if needed → Paradee | one or two sentences | ~0.8 s endpoint + 0.1–0.4 s OCR |
| Cognition (VLM) | on request | SmolVLM2-500M crop/frame | one sentence | ~1–1.5 s on CPU |
| Search | panning | labels first, MobileCLIP2-S2 for open vocab | one announcement | <15 s to find |

Measured on this laptop (640×360 webcam): YOLO26n detect ~20–40 ms/frame
(decode; model load once), MobileCLIP2-S2 image tower ~60–80 ms, SmolVLM2
~1.0–1.5 s/answer, PP-OCRv6-small ~0.15–0.4 s/frame, Paradee ≈62× realtime.

### Alerts are not speech

Speech is serial, slow, masks the ambient sound a blind user navigates by, and
is conspicuous in public. So:

| Information | Signal |
| --- | --- |
| distance | **silent beyond 1.0 m**; one quiet chime at 0.6–1.0 m; quick chime + haptic under 0.6 m |
| direction | stereo `balance` (-1 left … 1 right) |
| floor vs head hazard | pitch (G4 / C5 / E5); ticks use 240/320/420 Hz |
| new object | one soft double blip |
| found / not found | rising / falling two-note cue |
| imminent | haptic pulse, not a louder siren |

Styles: `soft` (default), `ticks`, `voice`, `haptic`, `off`. Continuous tones
and buzzers are rejected. `tools/audition_alerts.py` renders every cue to WAV.

### Activation and wake word

Implemented: **"Hey Vision"** via VAD-segmented transcripts, wake-only earcon,
8 s command window, 6 s follow-up, shake-to-talk and Talk button as non-voice
paths, startup greeting once detector/TTS/ASR are loaded ("Hi, Vision Assistance is ready."). Always-on hands-free listening is **on** by default (no wake phrase required); path alerts default **off**. "alarm on/off", "turn on/off alarm", "wake up on/off", "turn on/off wake up" toggle them and "is alarm/wake up on/off?" returns yes/no; old settings with wake disabled migrate once. Alert chime ducks to 12 % while the user
speaks. **Hands-free is default** for recognized commands; the nearby-voice
gate rejects far voices; unknown speech is ignored and control commands stay
behind wake/follow-up. Target: openWakeWord (Apache-2.0, ONNX) with a 2 s
pre-roll buffer; acceptance criteria in `docs/wake-word.md`. Do not claim an
acoustic trigger until it passes those tests.

### Distance policy

Monocular ground-plane pinhole geometry:
`Z = h / tan(pitch + atan((y_bottom - cy) / f))`, with `f` from horizontal FOV.
A contact point at/above the horizon returns no finite distance and never
alerts. Calibration in Settings: `camera_height_m` (default 1.1),
`camera_pitch_deg` (20°), `camera_hfov_deg` (65°), `distance_scale` and
`surface_height_m` (0.75 for the laptop desk; applied only to surface objects,
never hazards). Alert range: sound only at **≤1.0 m**, escalate at **≤0.6 m**,
0.1 m hysteresis; object must sit in the middle corridor (`corridor = 0.35`).
Clipping (≥75 % frame height, or ≥50 % height with bottom in lowest ~1.5 %)
forces `Band.CLOSE` / "very close" because the contact point is off-frame.
`domain/distance.py` owns hysteresis; `domain/hazards.py` the policy;
`app/assistant.py` chooses one sound per event.

### Reading, reasoning and safety guards

- `Intent.READ` runs PP-OCRv6-small first and parses dates (`BEST BEFORE
  12/2027`), prices (`HK$24.50`), temperatures and bus routes; answers are
  short observations ("It says…", "The display reads…"). VLM only if no text.
- `Intent.REASON` asks SmolVLM2 short state/attribute questions with a cautious
  prompt (say you cannot tell rather than guess) for stove/lock/blind/door/
  store/wet-floor/one-way/empty-seat/crosswalk/dropped-item questions.
- `Intent.SIGN`/`PLACE` stay in the harness and must abstain rather than guess:
  OCR fields are typed; weak shape candidates need CLIP support or concrete
  OCR/VLM fields; error/negative readings become unreadable.
- `Intent.LIGHT` reads the pedestrian classifier and always adds a "check
  traffic yourself" caveat; never says safe to cross.
- `Intent.GROUND` uses Depth Anything relative profile and never claims the
  path is clear.
- `Intent.ROUTE` navigates the bundled OSM snapshot; there is no GPS/live data.
