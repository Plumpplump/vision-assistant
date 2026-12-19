#!/usr/bin/env python3
# Author: David Li, SISHK

"""Populate ``src/assets/models`` for vision-assist.

    python tools/fetch_models.py            # core models (offline demo)
    python tools/fetch_models.py --vision   # + MobileCLIP2-S2 + SmolVLM2-500M
    python tools/fetch_models.py --verify   # also exercise each model once
    python tools/fetch_models.py --force    # refresh downloaded files

Everything is downloaded from canonical public sources, except Paradee/g2p
which are copied from sibling projects when present. Runtime is fully offline;
this script is only needed once during installation.

Model swaps (2026-12):

* detection: YOLO26n ONNX (``onnx-community/yolo26n-ONNX``)
* open-vocabulary search: MobileCLIP2-S2 fp16 ONNX (``AX1Y2JP/MobileCLIP2-S2-ONNX``)
* vision-language: SmolVLM2-500M-Video-Instruct q4 ONNX
* OCR: PP-OCRv6 small det + rec + mobile angle classifier
* ground/surface/light helpers: Depth Anything V2 Small, SegFormer-B0,
  Autoware pedestrian traffic light classifier
"""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
MODELS = SRC / "assets" / "models"

SIBLINGS = Path.home() / "Coding" / "pyprojects"
SAT_WORDS = SIBLINGS / "SAT-Words" / "src" / "assets"

HF = "https://huggingface.co"
GITHUB = "https://raw.githubusercontent.com"
MODELSCOPE = "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0"

# Core downloads: detection, pose, speech, OCR and small navigation helpers.
CORE_DOWNLOADS = [
    # Detection: YOLO26n end-to-end NMS-free graph + COCO label map.
    ("onnx-community/yolo26n-ONNX", "onnx/model.onnx", "yolo26n/yolo26n.onnx", "AGPL-3.0"),
    ("onnx-community/yolo26n-ONNX", "config.json", "yolo26n/config.json", "AGPL-3.0"),
    (
        "onnx-community/yolo26n-ONNX",
        "preprocessor_config.json",
        "yolo26n/preprocessor_config.json",
        "AGPL-3.0",
    ),
    # Person pose (full float export; int8 keypoint scores collapsed).
    ("Xenova/movenet-singlepose-lightning", "onnx/model.onnx", "movenet/model.onnx", "Apache-2.0"),
    # Speech gating.
    ("onnx-community/silero-vad", "onnx/model_int8.onnx", "silero-vad/silero_vad.onnx", "MIT"),
    # Default ASR: Parakeet TDT 110M int8 (offline, 4.6 % WER on the benchmark).
    (
        "akm9191/sherpa-onnx-parakeet-tdt-110m-int8",
        "encoder.int8.onnx",
        "asr-parakeet-110m/encoder.int8.onnx",
        "CC-BY-4.0 (NVIDIA)",
    ),
    (
        "akm9191/sherpa-onnx-parakeet-tdt-110m-int8",
        "decoder.int8.onnx",
        "asr-parakeet-110m/decoder.int8.onnx",
        "CC-BY-4.0 (NVIDIA)",
    ),
    (
        "akm9191/sherpa-onnx-parakeet-tdt-110m-int8",
        "joiner.int8.onnx",
        "asr-parakeet-110m/joiner.int8.onnx",
        "CC-BY-4.0 (NVIDIA)",
    ),
    (
        "akm9191/sherpa-onnx-parakeet-tdt-110m-int8",
        "tokens.txt",
        "asr-parakeet-110m/tokens.txt",
        "CC-BY-4.0 (NVIDIA)",
    ),
    # Relative depth for step/kerb questions (not metric distance).
    (
        "onnx-community/depth-anything-v2-small",
        "onnx/model_quantized.onnx",
        "depth-anything-v2-small/model_quantized.onnx",
        "Apache-2.0",
    ),
    # Coarse road/pavement/stairs surface shares.
    (
        "Xenova/segformer-b0-finetuned-ade-512-512",
        "onnx/model_quantized.onnx",
        "segformer/model_quantized.onnx",
        "Apache-2.0",
    ),
    (
        "Xenova/segformer-b0-finetuned-ade-512-512",
        "config.json",
        "segformer/config.json",
        "Apache-2.0",
    ),
    # Pedestrian traffic-light state classifier (never permission to cross).
    (
        "AutowareFoundation/traffic_light_classifier",
        "ped_traffic_light_classifier_mobilenetv2_batch_1.onnx",
        "traffic-light/ped_traffic_light.onnx",
        "Apache-2.0",
    ),
    (
        "AutowareFoundation/traffic_light_classifier",
        "lamp_labels_ped.txt",
        "traffic-light/lamp_labels_ped.txt",
        "Apache-2.0",
    ),
]

# Optional streaming pass: live partials at 0.13 s, but 2x the WER and 2.4x the
# compute of Parakeet. Add it only if word-by-word feedback is worth 73 MB.
OPTIONAL_DOWNLOADS = [
    (
        "csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26",
        "encoder-epoch-99-avg-1-chunk-16-left-64.int8.onnx",
        "asr-zipformer-en/encoder.int8.onnx",
        "Apache-2.0",
    ),
    (
        "csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26",
        "decoder-epoch-99-avg-1-chunk-16-left-64.int8.onnx",
        "asr-zipformer-en/decoder.int8.onnx",
        "Apache-2.0",
    ),
    (
        "csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26",
        "joiner-epoch-99-avg-1-chunk-16-left-64.int8.onnx",
        "asr-zipformer-en/joiner.int8.onnx",
        "Apache-2.0",
    ),
    (
        "csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26",
        "tokens.txt",
        "asr-zipformer-en/tokens.txt",
        "Apache-2.0",
    ),
]

# Optional open-vocabulary search + vision-language description (--vision).
VISION_DOWNLOADS = [
    # MobileCLIP2-S2 fp16: same canonical layout as the app expects
    # (image.onnx = vision tower, text.onnx = text tower, tokenizer.json).
    (
        "AX1Y2JP/MobileCLIP2-S2-ONNX",
        "onnx/vision_model_fp16.onnx",
        "mobileclip2-s2/image.onnx",
        "apple-amlr",
    ),
    (
        "AX1Y2JP/MobileCLIP2-S2-ONNX",
        "onnx/text_model_fp16.onnx",
        "mobileclip2-s2/text.onnx",
        "apple-amlr",
    ),
    ("AX1Y2JP/MobileCLIP2-S2-ONNX", "tokenizer.json", "mobileclip2-s2/tokenizer.json", "apple-amlr"),
    (
        "AX1Y2JP/MobileCLIP2-S2-ONNX",
        "preprocessor_config.json",
        "mobileclip2-s2/preprocessor_config.json",
        "apple-amlr",
    ),
    (
        "AX1Y2JP/MobileCLIP2-S2-ONNX",
        "open_clip_config.json",
        "mobileclip2-s2/open_clip_config.json",
        "apple-amlr",
    ),
    ("AX1Y2JP/MobileCLIP2-S2-ONNX", "LICENSE", "mobileclip2-s2/LICENSE", "apple-amlr"),
    # SmolVLM2-500M-Video-Instruct q4 ONNX: decoder + embedding + vision encoder.
    (
        "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
        "onnx/decoder_model_merged_q4.onnx",
        "smolvlm2-500m/decoder_model_merged_q4.onnx",
        "Apache-2.0",
    ),
    (
        "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
        "onnx/embed_tokens_q4.onnx",
        "smolvlm2-500m/embed_tokens_q4.onnx",
        "Apache-2.0",
    ),
    (
        "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
        "onnx/vision_encoder_q4.onnx",
        "smolvlm2-500m/vision_encoder_q4.onnx",
        "Apache-2.0",
    ),
    (
        "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
        "tokenizer.json",
        "smolvlm2-500m/tokenizer.json",
        "Apache-2.0",
    ),
    (
        "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
        "config.json",
        "smolvlm2-500m/config.json",
        "Apache-2.0",
    ),
    (
        "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
        "generation_config.json",
        "smolvlm2-500m/generation_config.json",
        "Apache-2.0",
    ),
    (
        "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
        "preprocessor_config.json",
        "smolvlm2-500m/preprocessor_config.json",
        "Apache-2.0",
    ),
    (
        "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
        "processor_config.json",
        "smolvlm2-500m/processor_config.json",
        "Apache-2.0",
    ),
    (
        "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
        "chat_template.json",
        "smolvlm2-500m/chat_template.json",
        "Apache-2.0",
    ),
    (
        "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
        "special_tokens_map.json",
        "smolvlm2-500m/special_tokens_map.json",
        "Apache-2.0",
    ),
    (
        "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
        "tokenizer_config.json",
        "smolvlm2-500m/tokenizer_config.json",
        "Apache-2.0",
    ),
    (
        "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
        "added_tokens.json",
        "smolvlm2-500m/added_tokens.json",
        "Apache-2.0",
    ),
]

# English G2P data from misaki + PP-OCRv6-small models from RapidOCR.
DIRECT_DOWNLOADS = [
    (
        f"{GITHUB}/hexgrad/misaki/main/misaki/data/{name}",
        f"g2p/{name}",
        "Apache-2.0",
    )
    for name in ("us_gold.json", "us_silver.json", "gb_gold.json", "gb_silver.json")
] + [
    (
        f"{MODELSCOPE}/onnx/PP-OCRv6/det/PP-OCRv6_det_small.onnx",
        "ppocr-v6-small/PP-OCRv6_det_small.onnx",
        "Apache-2.0",
    ),
    (
        f"{MODELSCOPE}/onnx/PP-OCRv6/rec/PP-OCRv6_rec_small.onnx",
        "ppocr-v6-small/PP-OCRv6_rec_small.onnx",
        "Apache-2.0",
    ),
    (
        f"{MODELSCOPE}/onnx/PP-OCRv4/cls/ch_ppocr_mobile_v2.0_cls_mobile.onnx",
        "ppocr-v6-small/ch_ppocr_mobile_v2.0_cls_mobile.onnx",
        "Apache-2.0",
    ),
]

# Remote fallbacks for bundles normally copied from sibling projects.
FALLBACK_DOWNLOADS = [
    (
        "sahilmahendrakar/Paradee-8M-v1.3",
        "onnx/paradee_int8.onnx",
        "paradee/paradee_int8.onnx",
        "Apache-2.0",
    ),
    (
        "sahilmahendrakar/Paradee-8M-v1.3",
        "config.json",
        "paradee/config.json",
        "Apache-2.0",
    ),
    (
        "sahilmahendrakar/Paradee-8M-v1.3",
        "LICENSE",
        "paradee/LICENSE",
        "Apache-2.0",
    ),
]

COPIES = [
    (SAT_WORDS / "paradee", MODELS / "paradee", ("paradee_int8.onnx", "config.json", "LICENSE")),
    (
        SAT_WORDS / "g2p",
        MODELS / "g2p",
        ("us_gold.json", "us_silver.json", "gb_gold.json", "gb_silver.json"),
    ),
]


def copy_group(source: Path, destination: Path, names: tuple[str, ...], force: bool) -> None:
    if not source.is_dir():
        print(f"  skip  {destination.name}: {source} not found")
        return
    destination.mkdir(parents=True, exist_ok=True)
    for name in names:
        src_file = source / name
        if not src_file.is_file():
            print(f"  skip  {destination.name}/{name}: missing at source")
            continue
        dst_file = destination / name
        if dst_file.is_file() and not force:
            print(f"  ok    {destination.name}/{name}")
            continue
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, dst_file)
        print(f"  copy  {destination.name}/{name}")


# Exact byte counts, so a model upgrade replaces stale files.
EXPECTED_BYTES: dict[str, int] = {
    # detection / pose / speech
    "yolo26n/yolo26n.onnx": 9890454,
    "yolo26n/config.json": 3264,
    "yolo26n/preprocessor_config.json": 251,
    "movenet/model.onnx": 9413268,
    "silero-vad/silero_vad.onnx": 639383,
    "asr-zipformer-en/encoder.int8.onnx": 71082637,
    "asr-zipformer-en/decoder.int8.onnx": 1307236,
    "asr-zipformer-en/joiner.int8.onnx": 259335,
    "asr-zipformer-en/tokens.txt": 5048,
    "asr-parakeet-110m/encoder.int8.onnx": 131113202,
    "asr-parakeet-110m/decoder.int8.onnx": 3955863,
    "asr-parakeet-110m/joiner.int8.onnx": 1411403,
    "asr-parakeet-110m/tokens.txt": 9953,
    "paradee/paradee_int8.onnx": 8462503,
    "paradee/config.json": 2103,
    "paradee/LICENSE": 11358,
    "g2p/us_gold.json": 3000469,
    "g2p/us_silver.json": 3099517,
    "g2p/gb_gold.json": 2838552,
    "g2p/gb_silver.json": 3663898,
    # OCR PP-OCRv6 small
    "ppocr-v6-small/PP-OCRv6_det_small.onnx": 9929594,
    "ppocr-v6-small/PP-OCRv6_rec_small.onnx": 21234383,
    "ppocr-v6-small/ch_ppocr_mobile_v2.0_cls_mobile.onnx": 585532,
    # depth / surface / traffic light
    "depth-anything-v2-small/model_quantized.onnx": 27258801,
    "segformer/model_quantized.onnx": 4418863,
    "segformer/config.json": 6957,
    "traffic-light/ped_traffic_light.onnx": 8885654,
    "traffic-light/lamp_labels_ped.txt": 17,
    # MobileCLIP2-S2 fp16
    "mobileclip2-s2/image.onnx": 71548081,
    "mobileclip2-s2/text.onnx": 126925017,
    "mobileclip2-s2/tokenizer.json": 1878452,
    "mobileclip2-s2/preprocessor_config.json": 450,
    "mobileclip2-s2/open_clip_config.json": 725,
    "mobileclip2-s2/LICENSE": 5816,
    # SmolVLM2-500M q4
    "smolvlm2-500m/decoder_model_merged_q4.onnx": 229119396,
    "smolvlm2-500m/embed_tokens_q4.onnx": 189235518,
    "smolvlm2-500m/vision_encoder_q4.onnx": 66734064,
    "smolvlm2-500m/tokenizer.json": 3548256,
    "smolvlm2-500m/config.json": 3767,
    "smolvlm2-500m/generation_config.json": 136,
    "smolvlm2-500m/preprocessor_config.json": 599,
    "smolvlm2-500m/processor_config.json": 67,
    "smolvlm2-500m/chat_template.json": 517,
    "smolvlm2-500m/special_tokens_map.json": 868,
    "smolvlm2-500m/tokenizer_config.json": 28713,
    "smolvlm2-500m/added_tokens.json": 4739,
}


def download_url(
    url: str, local: str, force: bool, only_if_missing: bool = False
) -> None:
    target = MODELS / local
    expected = EXPECTED_BYTES.get(local, 0)
    if target.is_file() and not force:
        if only_if_missing:
            print(f"  ok    {local}")
            return
        actual = target.stat().st_size
        if not expected or actual == expected:
            print(f"  ok    {local}")
            return
        print(f"  stale {local} ({actual} != {expected} bytes), refreshing")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    print(f"  get   {local}")
    request = urllib.request.Request(url, headers={"User-Agent": "vision-assist-fetch"})
    with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as handle:
        shutil.copyfileobj(response, handle, length=1024 * 1024)
    partial.replace(target)


def download(
    repo: str, remote: str, local: str, force: bool, only_if_missing: bool = False
) -> None:
    download_url(
        f"{HF}/{repo}/resolve/main/{remote}",
        local,
        force,
        only_if_missing=only_if_missing,
    )


def verify() -> int:
    sys.path.insert(0, str(SRC))
    failures = 0

    try:
        from adapters.detection import YoloDetector

        detector = YoloDetector()
        detector.load()
        print(f"  yolo  yolo26n loaded, {len(detector.labels)} labels")
    except Exception as exc:
        print(f"  yolo  FAILED: {exc}")
        failures += 1

    try:
        from adapters.pose import MoveNetPose

        pose = MoveNetPose()
        print(f"  pose  {'present' if pose.available() else pose.error}")
    except Exception as exc:
        print(f"  pose  FAILED: {exc}")
        failures += 1

    try:
        from adapters.speech import ParadeeTts

        tts = ParadeeTts()
        wav = tts.synthesize("Vision assist is ready.")
        print(f"  tts   {len(wav)} bytes for one sentence")
    except Exception as exc:
        print(f"  tts   FAILED: {exc}")
        failures += 1

    try:
        import io
        import wave

        import numpy as np
        import sherpa_onnx

        from adapters.speech import ParadeeTts

        tts = ParadeeTts()
        wav = tts.synthesize("Chair, close, on your left.")
        handle = wave.open(io.BytesIO(wav))
        pcm = np.frombuffer(
            handle.readframes(handle.getnframes()), dtype=np.int16
        ).astype(np.float32) / 32768.0
        audio = np.interp(
            np.arange(int(len(pcm) * 16000 / handle.getframerate()))
            * handle.getframerate()
            / 16000,
            np.arange(len(pcm)),
            pcm,
        ).astype(np.float32)

        recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(MODELS / "asr-parakeet-110m" / "encoder.int8.onnx"),
            decoder=str(MODELS / "asr-parakeet-110m" / "decoder.int8.onnx"),
            joiner=str(MODELS / "asr-parakeet-110m" / "joiner.int8.onnx"),
            tokens=str(MODELS / "asr-parakeet-110m" / "tokens.txt"),
            model_type="nemo_transducer",
            num_threads=2,
            sample_rate=16000,
        )
        stream = recognizer.create_stream()
        stream.accept_waveform(16000, audio)
        recognizer.decode_stream(stream)
        text = stream.result.text.strip()
        print(f"  asr   {text!r}")
        if not text:
            failures += 1
    except Exception as exc:
        print(f"  asr   FAILED: {exc}")
        failures += 1

    try:
        from adapters.ocr import create_text_reader

        reader = create_text_reader("auto")
        print(f"  ocr   {'ppocr-v6-small present' if reader.available() else reader.error}")
        if not reader.available():
            failures += 1
    except Exception as exc:
        print(f"  ocr   FAILED: {exc}")
        failures += 1

    try:
        from adapters.models.clip import ClipSearch

        clip = ClipSearch()
        print(f"  clip  {'MobileCLIP2-S2 present' if clip.available() else clip.error}")
    except Exception as exc:
        print(f"  clip  FAILED: {exc}")
        failures += 1

    try:
        from adapters.models.smolvlm_runner import bundle_available, find_model_dir

        if bundle_available():
            print(f"  vlm   SmolVLM2 bundle present at {find_model_dir()}")
        else:
            print("  vlm   SmolVLM2 bundle missing (template descriptions only)")
    except Exception as exc:
        print(f"  vlm   FAILED: {exc}")
        failures += 1

    return failures


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--vision",
        action="store_true",
        help="also fetch MobileCLIP2-S2 + SmolVLM2-500M (~660 MB)",
    )
    parser.add_argument(
        "--partials",
        action="store_true",
        help="also download the streaming zipformer (73 MB) for live partials",
    )
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    MODELS.mkdir(parents=True, exist_ok=True)
    print("Sibling copies (Paradee + G2P):")
    for source, destination, names in COPIES:
        copy_group(source, destination, names, args.force)

    print("Fallback downloads (missing sibling bundles):")
    for repo, remote, local, _licence in FALLBACK_DOWNLOADS:
        download(repo, remote, local, args.force, only_if_missing=True)

    print("Direct downloads (G2P lexicons + PP-OCRv6-small):")
    for url, local, _licence in DIRECT_DOWNLOADS:
        download_url(url, local, args.force)

    print("Core downloads (YOLO26n, pose, speech, depth/seg/lights):")
    for repo, remote, local, _licence in CORE_DOWNLOADS:
        download(repo, remote, local, args.force)

    if args.partials:
        print("Optional (streaming partials):")
        for repo, remote, local, _licence in OPTIONAL_DOWNLOADS:
            download(repo, remote, local, args.force)
    else:
        print("Skipping streaming zipformer (pass --partials for live partials).")

    if args.vision:
        print("Optional (MobileCLIP2-S2 + SmolVLM2-500M):")
        for repo, remote, local, _licence in VISION_DOWNLOADS:
            download(repo, remote, local, args.force, only_if_missing=True)
    else:
        print("Skipping MobileCLIP2-S2 + SmolVLM2 (pass --vision to fetch them).")

    if args.verify:
        print("Verification:")
        return verify()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
