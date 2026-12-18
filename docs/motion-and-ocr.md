# Vertical motion (TinyHAR-style) and floor-sign OCR

This note covers the two optional models for floor context:

1. a TinyHAR-style 1D CNN over IMU + barometer windows;
2. PP-OCR/RapidOCR to read floor numbers from a sign.

Both are optional. The app runs without either: the motion pipeline falls back
to a deterministic rule classifier and the OCR reader reports unavailable.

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

## Floor-sign OCR (PP-OCR / RapidOCR)

### Why
Barometry gives relative height; a floor sign gives an absolute floor. OCR is
a correction, not the primary altitude source.

### Install
RapidOCR packages the PP-OCR ONNX detection + recognition models:

```bash
pip install rapidocr onnxruntime
# RapidOCR declares opencv-python, but this project uses the headless build:
pip uninstall -y opencv-python
```

**Do not keep both OpenCV wheels installed.** `opencv-python` and
`opencv-python-headless` both own `cv2`; installing them together can break
image preprocessing (including the CLIP tower). Keep only
`opencv-python-headless`.

RapidOCR 3.x supports Python 3.13/3.14; the older
`rapidocr-onnxruntime` package is capped below 3.13. Verify the wheel's models
are cached (or point the engine at local model files) before shipping — the
runtime must not download anything.

It is not a runtime dependency of the app. Without it,
`Assistant.read_floor_sign()` says “Floor-sign reading is not installed.”
PP-OCRv5 mobile det+rec can be used through the same `TextLine` interface if
you export/serve it yourself; measure the size/quality trade-off on real HK
lift panels first.

### Use
```python
reply = await assistant.read_floor_sign()
# "I read floor 12. You are on floor 12; ..."
```

It is also a voice/text intent: **“what floor am I on?”**, “which floor is
this?”, “read the floor sign”, “am I upstairs?” all route to the OCR reader.

The parser in `domain/ocr.py` understands:

- `12/F`, `12 / F`
- `Level 3`, `Floor 7`, `L3`
- `3rd floor`
- `12樓` / `12楼`
- `G`, `GF`, `Ground Floor`, `地下`
- `B1`, `Basement 2`, `地庫2`
- `LG` / `Lower Ground`, `UG` / `Upper Ground`

It rejects non-floor text (“Exit B”, “Fire exit”). `floor_from_lines()` picks
the most confident matching line. A reading below 0.4 confidence is ignored.

### Safety
- Never use a floor sign as permission to move. It only corrects the estimate.
- If the sign is ambiguous or low-confidence, say “I can’t read a floor number”
  and keep the barometer estimate.
- The user can always ask “where is the lift/exit”; the app should answer with
  a request to staff or the green exit signs, not a guessed route.

## Model evaluation note

The suggested `AmmarAlmzayek/dfc2023-crosscity-bins-e2s0` is a satellite
building-height model (nDSM from a 512×512 RGB tile). It predicts roof height,
not the wearer’s floor, and needs PyTorch/CUDA plus georeferenced imagery.
It is rejected for runtime. Use barometry + motion + optional floor-sign OCR.

## Licences

- TinyHAR-style training/export code here: Apache-2.0.
- RapidOCR / PP-OCR models: Apache-2.0; the `rapidocr` wheel carries
  its own notices.
- Training data is yours; do not commit it to `src/assets/models`.
