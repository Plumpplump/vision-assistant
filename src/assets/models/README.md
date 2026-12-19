<!-- Author: David Li, SISHK -->

# Bundled AI models

Weights live here but are **gitignored**; only this README is tracked. Populate
the tree with `python tools/fetch_models.py` (add `--vision` for MobileCLIP2-S2
and SmolVLM2-500M). `tools/package_models.py` decides which bundles ship in an
APK; `full` restores everything for local work.

**Runtime is fully offline.** These files are loaded directly by ONNX Runtime
and sherpa-onnx; the app never downloads a model or sends camera/audio data to
a server. Downloading is a one-time installation step.

| Bundle | Role | Files | Size | Licence / source |
| --- | --- | --- | ---: | --- |
| `yolo26n/` | Object detection (80 COCO classes, end-to-end NMS-free) | `yolo26n.onnx`, `config.json`, `preprocessor_config.json` | 9.9 MB | AGPL-3.0, Ultralytics; export [`onnx-community/yolo26n-ONNX`](https://huggingface.co/onnx-community/yolo26n-ONNX) |
| `movenet/` | Person pose → walking/standing/sitting/waving/fallen | `model.onnx` | 9.4 MB | Apache-2.0; [`Xenova/movenet-singlepose-lightning`](https://huggingface.co/Xenova/movenet-singlepose-lightning) |
| `silero-vad/` | Voice activity detection / endpointing | `silero_vad.onnx` (int8) | 0.6 MB | MIT; [`onnx-community/silero-vad`](https://huggingface.co/onnx-community/silero-vad) |
| `asr-parakeet-110m/` | Speech recognition (default) | `encoder.int8.onnx`, `decoder.int8.onnx`, `joiner.int8.onnx`, `tokens.txt` | 136 MB | **CC-BY-4.0, NVIDIA**; [`akm9191/sherpa-onnx-parakeet-tdt-110m-int8`](https://huggingface.co/akm9191/sherpa-onnx-parakeet-tdt-110m-int8) |
| `paradee/` | Text to speech (24 kHz) | `paradee_int8.onnx`, `config.json`, `LICENSE` | 8.5 MB | Apache-2.0; [`sahilmahendrakar/Paradee-8M-v1.3`](https://huggingface.co/sahilmahendrakar/Paradee-8M-v1.3) |
| `g2p/` | English grapheme-to-phoneme lexicons | `us_gold.json`, `us_silver.json`, `gb_gold.json`, `gb_silver.json` | 12.6 MB | Apache-2.0; [`hexgrad/misaki`](https://github.com/hexgrad/misaki) |
| `ppocr-v6-small/` | OCR: text detection/recognition + line orientation for labels, signs, plates, screens | `PP-OCRv6_det_small.onnx`, `PP-OCRv6_rec_small.onnx`, `ch_ppocr_mobile_v2.0_cls_mobile.onnx` | 31.7 MB | Apache-2.0; [`RapidAI/RapidOCR`](https://www.modelscope.cn/models/RapidAI/RapidOCR) v3.10.0 |
| `depth-anything-v2-small/` | Relative depth for step/kerb questions | `model_quantized.onnx` | 27.3 MB | Apache-2.0; [`onnx-community/depth-anything-v2-small`](https://huggingface.co/onnx-community/depth-anything-v2-small) |
| `segformer/` | Coarse road/pavement/stairs surface shares | `model_quantized.onnx`, `config.json` | 4.4 MB | NVIDIA SegFormer (see upstream); [`Xenova/segformer-b0-finetuned-ade-512-512`](https://huggingface.co/Xenova/segformer-b0-finetuned-ade-512-512) |
| `traffic-light/` | Pedestrian red/green/unknown signal classifier | `ped_traffic_light.onnx`, `lamp_labels_ped.txt` | 8.9 MB | Apache-2.0; [`AutowareFoundation/traffic_light_classifier`](https://huggingface.co/AutowareFoundation/traffic_light_classifier) |
| `mobileclip2-s2/` | Open-vocabulary image/text search + sign classification (optional, `--vision`) | `image.onnx` (fp16 vision), `text.onnx` (fp16 text), `tokenizer.json`, configs, `LICENSE` | 198 MB | `apple-amlr`; [`AX1Y2JP/MobileCLIP2-S2-ONNX`](https://huggingface.co/AX1Y2JP/MobileCLIP2-S2-ONNX) |
| `smolvlm2-500m/` | Vision-language descriptions and reasoning (optional, `--vision`) | `decoder_model_merged_q4.onnx`, `embed_tokens_q4.onnx`, `vision_encoder_q4.onnx`, tokenizer/config/chat files | 485 MB | Apache-2.0; [`HuggingFaceTB/SmolVLM2-500M-Video-Instruct`](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct) |
| `tinyhar/` | Vertical motion (optional, trained locally) | `model.onnx`, `labels.json`, `config.json` | 0.1–1 MB | Your training data; TinyHAR-style code Apache-2.0 |

Notes:

- **YOLO26n** is the replacement for YOLO11n. The export returns `logits`
  `[1,300,80]` and normalised `cx,cy,w,h` `pred_boxes`; `adapters/detection/yolo_onnx.py`
  applies sigmoid, filters by confidence and maps boxes back through the
  letterbox. Ultralytics models are AGPL-3.0.
- **MobileCLIP2-S2** is smaller than MobileCLIP2-B (198 MB vs 578 MB) and uses a
  256 px image input. The fp16 export keeps float32 I/O; `image.onnx` is the
  vision tower and `text.onnx` the text tower. The reference gallery in
  `src/assets/vision/` was rebuilt with S2.
- **SmolVLM2-500M** uses a 512 px SigLIP vision encoder (64 image tokens after
  pixel shuffle), a Llama-style decoder and separate token embeddings. Inference
  is greedy with a repetition guard; if the model produces repetitive garbage
  the adapter abstains instead of speaking it.
- **PP-OCRv6-small** is loaded through the `rapidocr` Python package for
  preprocessing/postprocessing, but the ONNX det/rec/cls weights are bundled
  here so nothing is downloaded at runtime. `Rec` has its character list
  embedded in the ONNX graph, so no separate dictionary file is needed.
- MoveNet uses the full float export (`model.onnx`); the int8 export gave
  near-zero keypoint scores on test crops.
- A partial tree is not a valid bundle: adapters check exact filenames and
  degrade to `UnavailableDescriber` / template speech / no OCR when missing.
- The optional streaming zipformer (`asr-zipformer-en/`, 73 MB, Apache-2.0) is
  fetched with `--partials`; it is not in the default profile.
- `tinyhar/` is produced by `tools/train_vertical_motion.py`, not downloaded.
- Retired bundles (YOLO11n, MobileCLIP2-B, Qwen3.5-0.8B) are not downloaded by
  the fetch script; old copies are parked under `models-optional/_retired/`
  instead of `src/assets/models/` so they do not ship.
