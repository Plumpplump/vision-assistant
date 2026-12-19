# Vertical motion (TinyHAR-style) and floor-sign OCR

This note covers two floor-context helpers:

1. a TinyHAR-style 1D CNN over IMU + barometer windows (optional);
2. PP-OCRv6-small to read floor numbers from a sign and text from labels,
   panels, plates and screens (bundled).

Without TinyHAR the motion pipeline falls back to a deterministic rule
classifier. Without the PP-OCR weights or the `rapidocr` post-processing
package the OCR reader reports unavailable.

## TinyHAR-style vertical motion

### Why
A barometer measures pressure, not intent. It cannot distinguish a lift from
stairs from a ventilation gust. A small motion classifier turns a 2 s window
into `still / walk / stairs_up / stairs_down / lift / escalator`, which lets
`domain/altitude.py` correct the floor estimate instead of guessing.

### Data
- 50 Hz samples, 2 s windows (T=100), 0.5 s hop.
- Channels: `ax, ay, az, gx, gy, gz, altitude` (7). Six IMU channels are enough
  if the model config says `channels: 6`.
- Labels in `labels.json`, e.g. `["still","walk","stairs_up","stairs_down","lift","escalator"]`.
- Collect at least 10–20 minutes per class from the actual device and mounting
  position. Include lift doors opening, escalator starts/stops, phone in pocket
  vs chest-worn, and a few pressure-gust negatives.
- Split by recording session, not by random window; adjacent windows leak.

### Train
```bash
# dev environment only (the app runtime never imports torch)
pip install torch
python tools/train_vertical_motion.py \
  --data data/vertical_motion \
  --out src/assets/models/tinyhar
```

The script exports `model.onnx` with input `(1, C, T)` and output `(1, classes)`,
plus `labels.json` and `config.json` (window, channels, mean/std). The adapter
in `adapters/sensors/motion.py` normalises with the saved mean/std and falls
back to per-window standardisation when they are absent.

### Run
`adapters/sensors/motion.py` is chosen by `Settings.motion_backend`:

- `auto` → TinyHAR if the bundle exists, otherwise the rule classifier;
- `tinyhar` → unavailable if the bundle is missing;
- `rule` → force the deterministic fallback.

The UI subscribes to `ft.Accelerometer` and `ft.Gyroscope` (20 ms interval,
about 50 Hz), queues the samples, and a background `_motion_loop` calls
`Assistant.add_motion_samples(...)` via `asyncio.to_thread`; the barometer
supplies the altitude channel. ONNX inference must stay off the Flet event
loop. `MotionPipeline` emits one prediction per 0.5 s hop; the assistant stores
it as `last_motion` and passes it to `NavigationSession.set_motion()`.

### Evaluation
Report a confusion matrix, not overall accuracy. The dangerous confusion is
`lift ↔ stairs` and `stairs_up ↔ stairs_down`; a wrong direction changes the
floor advice. Keep a held-out building/session. The rule classifier is a
baseline, not a replacement for measured data.

## OCR (PP-OCRv6-small)

### Why
Barometry gives relative height; a floor sign gives an absolute floor. OCR is
a correction, not the primary altitude source. The same reader also handles
product labels, expiry dates, prices, mail, menus, address plates, bus route
plates and screen text.

### Models and install
The ONNX weights are bundled under `src/assets/models/ppocr-v6-small/`
(downloaded by `tools/fetch_models.py`):

- `PP-OCRv6_det_small.onnx` — text detection (9.9 MB)
- `PP-OCRv6_rec_small.onnx` — text recognition (21.2 MB, character list embedded)
- `ch_ppocr_mobile_v2.0_cls_mobile.onnx` — 180° line classifier (0.6 MB)

`rapidocr>=3.10.0` is a runtime dependency for pre/post-processing only; the
adapter passes the bundled paths explicitly, so RapidOCR never downloads
anything. **Do not keep both OpenCV wheels installed** — use
`opencv-python-headless` only.

### Use
```python
reply = await assistant.read_floor_sign()
# "I read floor 12. You are on floor 12; ..."
```
Floor numbers are also a voice/text intent: **“what floor am I on?”**,
“which floor is this?”, “read the floor sign”, “am I upstairs?”.

OCR-first reading intents (`Intent.READ` in `domain/intents.py`) cover:
- labels, packages, mail, bills, receipts, menus, address plates;
- expiry dates and cooking/heating instructions;
- bus route/number plates and “does this train/bus go to …”;
- thermostat/oven/display temperature, washing-machine cycle, screen errors.

`domain/ocr.py` parses `12/F`, `Level 3`, `G`, `地下`, `B1`, `地庫2`, dates
(`BEST BEFORE 12/2027`, `2027-01-15`, `15 Jan 2027`), prices (`$24.50`,
`HK$ 24.50`), temperatures and bus routes. If OCR finds no text, the assistant
falls back to SmolVLM2-500M for a cautious answer. Sign questions run OCR on
the sign crop inside `app/harness.py` before any VLM pass.

### Safety
- Never use a floor sign as permission to move. It only corrects the estimate.
- If the sign is ambiguous or low-confidence, say “I can’t read a floor number”
  and keep the barometer estimate.
- Reading answers are phrased as observations (“I read…”, “It says…”) and
  remind the user to check dates/locks/appliances when it matters.
- The user can always ask “where is the lift/exit”; the app should answer with
  a request to staff or the green exit signs, not a guessed route.

## Model evaluation note

The suggested `AmmarAlmzayek/dfc2023-crosscity-bins-e2s0` is a satellite
building-height model (nDSM from a 512×512 RGB tile). It predicts roof height,
not the wearer’s floor, and needs PyTorch/CUDA plus georeferenced imagery.
It is rejected for runtime. Use barometry + motion + bundled PP-OCRv6-small.

## Licences

- TinyHAR-style training/export code here: Apache-2.0.
- PP-OCRv6-small / RapidOCR models: Apache-2.0; keep RapidOCR notices.
- Training data is yours; do not commit it to `src/assets/models`.
