#!/usr/bin/env python3
# Author: David Li, SISHK

"""Crop traffic-signal candidates and build a train/val folder.

    python tools/label_signals.py --auto
    python tools/label_signals.py --split
    python tools/label_signals.py --file 16b_n.jpg --rect 20,40,190,300

The manifest is the source of truth:

    file,label,kind,state,box,source,licence,conditions,notes

``box`` is ``x1,y1,x2,y2`` in source-image pixels. ``--auto`` fills in boxes it
can find from the brightest red/green/amber blob and writes
``crops/manifest_auto.csv`` for review; ``--split`` uses the reviewed boxes and
a deterministic hash of the source file, so one scene cannot appear in both
train and val.

Rows whose licence says ``DO NOT TRAIN`` are skipped. That is deliberate:
watermarked stock photos are useful visual references, not training data.
"""

from __future__ import annotations

import argparse
import csv
import re
import unicodedata
import zlib
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = ROOT / "sample_photos" / "traffic_signs"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MANIFEST_FIELDS = (
    "file",
    "label",
    "kind",
    "state",
    "box",
    "source",
    "licence",
    "conditions",
    "notes",
)
AUTO_FIELDS = MANIFEST_FIELDS + ("crop", "score")
# "not_signal" is a real classifier class (hard negatives). A row with
# kind=not_signal and no box means "not data" (e.g. the UI screenshot) and is
# skipped by --auto; a trainable negative uses kind=negative, label=not_signal.
SKIP_LABELS = {"", "none", "unlabelled"}


def name_key(name: str) -> str:
    """Compare file names across macOS narrow/no-break spaces and NFC/NFD."""
    return (
        unicodedata.normalize("NFC", name)
        .replace("\u202f", " ")
        .replace("\u00a0", " ")
    )


def find_source(folder: Path, name: str) -> Path | None:
    direct = folder / name
    if direct.is_file():
        return direct
    wanted = name_key(name)
    for candidate in folder.iterdir():
        if candidate.is_file() and name_key(candidate.name) == wanted:
            return candidate
    return None


def iter_images(folder: Path) -> list[Path]:
    return sorted(
        path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def read_image(path: Path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buffer = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise RuntimeError(f"could not encode {path}")
    buffer.tofile(str(path))


def parse_box(text: str | None) -> tuple[int, int, int, int] | None:
    if not text:
        return None
    parts = re.split(r"[,;\s]+", text.strip())
    if len(parts) != 4:
        return None
    try:
        x1, y1, x2, y2 = (int(round(float(part))) for part in parts)
    except ValueError:
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def format_box(box: tuple[int, int, int, int]) -> str:
    return ",".join(str(int(value)) for value in box)


def label_slug(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (label or "").strip().lower()).strip("_")


def load_manifest(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def write_manifest(path: Path, rows: list[dict[str, str]], fields) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def auto_box(
    image: np.ndarray,
    min_area: float = 0.0002,
    max_area: float = 0.35,
) -> tuple[tuple[int, int, int, int], str, float, float] | None:
    """Propose a box around the most signal-like saturated blob.

    This is a helper, not a detector: it finds the lit lens of a red, green or
    amber light and expands it. It does not know whether the housing is a
    pedestrian or vehicle signal, so the manifest label still needs a human.
    """
    height, width = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    masks = {
        "red": cv2.bitwise_or(
            cv2.inRange(hsv, (0, 110, 110), (10, 255, 255)),
            cv2.inRange(hsv, (170, 110, 110), (180, 255, 255)),
        ),
        "green": cv2.inRange(hsv, (35, 80, 80), (90, 255, 255)),
        "amber": cv2.inRange(hsv, (12, 110, 140), (35, 255, 255)),
    }
    kernel = np.ones((5, 5), np.uint8)
    best: tuple[float, tuple[int, int, int, int], str, float] | None = None
    for kind, mask in masks.items():
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for contour in contours:
            area = float(cv2.contourArea(contour))
            fraction = area / float(height * width)
            if fraction < min_area or fraction > max_area:
                continue
            x, y, box_w, box_h = cv2.boundingRect(contour)
            if box_h <= 0 or box_w <= 0:
                continue
            aspect = box_w / float(box_h)
            # A signal lens is roughly square or round; a red shop sign or a
            # reflection on the pavement is usually a long strip.
            if not 0.35 <= aspect <= 2.8:
                continue
            compactness = area / float(box_w * box_h)
            score = fraction * compactness
            if best is None or score > best[0]:
                best = (score, (x, y, x + box_w, y + box_h), kind, fraction)
    if best is None:
        return None
    score, box, kind, fraction = best
    return box, kind, score, fraction


def expand_box(
    box: tuple[int, int, int, int],
    shape: tuple[int, ...],
    pad: float = 0.25,
) -> tuple[int, int, int, int]:
    height, width = shape[:2]
    x1, y1, x2, y2 = box
    pad_x = int(round((x2 - x1) * pad))
    pad_y = int(round((y2 - y1) * pad))
    return (
        max(0, x1 - pad_x),
        max(0, y1 - pad_y),
        min(width, x2 + pad_x),
        min(height, y2 + pad_y),
    )


def crop_square(
    image: np.ndarray,
    box: tuple[int, int, int, int],
    size: int = 224,
    pad: float = 0.20,
) -> np.ndarray | None:
    height, width = image.shape[:2]
    x1, y1, x2, y2 = expand_box(box, image.shape, pad)
    center_x = (x1 + x2) // 2
    center_y = (y1 + y2) // 2
    side = int(min(max(x2 - x1, y2 - y1), min(height, width)))
    if side <= 1:
        return None
    left = max(0, min(center_x - side // 2, width - side))
    top = max(0, min(center_y - side // 2, height - side))
    crop = image[top : top + side, left : left + side]
    if crop.size == 0:
        return None
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


def is_unlicensed(row: dict[str, str]) -> bool:
    return "do not train" in (row.get("licence") or "").lower()


def is_signal(row: dict[str, str]) -> bool:
    label = (row.get("label") or "").strip().lower()
    return label not in SKIP_LABELS


def is_non_data(row: dict[str, str]) -> bool:
    """The screenshot marker: kind=not_signal with no reviewed box."""
    return (row.get("kind") or "").strip().lower() == "not_signal" and not parse_box(
        row.get("box")
    )


def guess_label(row: dict[str, str], colour: str) -> str:
    label = (row.get("label") or "").strip()
    if label:
        return label
    kind = (row.get("kind") or "signal").strip() or "signal"
    state = (row.get("state") or colour).strip() or colour
    return f"{kind}_{state}"


def run_auto(args) -> int:
    input_dir = Path(args.input)
    out_dir = Path(args.out or input_dir / "crops")
    manifest_path = Path(args.manifest or input_dir / "manifest.csv")
    rows = load_manifest(manifest_path)
    by_file = {name_key(row.get("file", "")): row for row in rows}
    out_dir.mkdir(parents=True, exist_ok=True)

    proposed: list[dict[str, str]] = []
    for path in iter_images(input_dir):
        key = name_key(path.name)
        known = key in by_file
        row = dict(by_file.get(key, {"file": path.name}))
        row.setdefault("file", path.name)
        if known and not is_signal(row):
            print(f"skip  {path.name}: not a signal ({row.get('kind') or row.get('label')})")
            continue
        if is_non_data(row):
            print(f"skip  {path.name}: not training data (kind=not_signal, no box)")
            continue
        if not args.include_unlicensed and is_unlicensed(row):
            print(f"skip  {path.name}: {row.get('licence')}")
            continue
        image = read_image(path)
        if image is None:
            print(f"skip  {path.name}: could not read image")
            continue

        box = parse_box(row.get("box"))
        score = 1.0
        fraction = 0.0
        source = row.get("source") or "manifest"
        if box is None:
            proposal = auto_box(
                image, min_area=args.min_area, max_area=args.max_area
            )
            if proposal is None:
                print(f"miss  {path.name}: no red/green/amber blob found")
                continue
            box, colour, score, fraction = proposal
            source = f"auto:{colour}"
            row["state"] = (row.get("state") or colour).strip() or colour
            row["label"] = guess_label(row, colour)

        crop = crop_square(image, box, size=args.size)
        if crop is None:
            print(f"skip  {path.name}: empty crop")
            continue
        label = row.get("label") or "unlabelled"
        crop_name = f"{path.stem}__{label_slug(label)}.jpg"
        write_image(out_dir / crop_name, crop)
        proposed.append(
            {
                **row,
                "box": format_box(box),
                "crop": crop_name,
                "score": f"{score:.3f}",
                "source": source,
                "notes": (
                    f"{row.get('notes', '')} "
                    f"area={fraction * 100:.2f}% of frame"
                ).strip(),
            }
        )
        print(f"crop  {path.name} -> {crop_name}  ({source}, {score:.3f})")

    if not proposed:
        print("Nothing cropped. Check --input, --manifest and the licence column.")
        return 1
    write_manifest(out_dir / "manifest_auto.csv", proposed, AUTO_FIELDS)
    print(f"\n{len(proposed)} crops -> {out_dir}")
    print(f"Review {out_dir / 'manifest_auto.csv'}, then run --split.")
    return 0


def choose_splits(rows: list[dict[str, str]], val_fraction: float) -> dict[str, str]:
    """Deterministic, label-stratified, scene-safe split.

    All crops from one source file share a split, so a scene cannot leak into
    both train and val. Small classes stay in train: a class with one or two
    examples has no validation copy, because an empty training class is worse
    than an optimistic validation score.
    """
    by_file: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        if not is_signal(row):
            continue
        by_file.setdefault(name_key(row.get("file", "")), []).append(row)

    by_label: dict[str, list[str]] = {}
    for key, group in by_file.items():
        label = (group[0].get("label") or "").strip()
        by_label.setdefault(label, []).append(key)

    assignment: dict[str, str] = {}
    for keys in by_label.values():
        ordered = sorted(keys, key=lambda key: zlib.crc32(key.encode("utf-8")) % 1000)
        count = len(ordered)
        val_count = 0
        if count >= 3:
            val_count = max(1, int(round(count * val_fraction)))
            val_count = min(val_count, count - 2)
        for index, key in enumerate(ordered):
            assignment[key] = "val" if index < val_count else "train"
    return assignment


def run_split(args) -> int:
    input_dir = Path(args.input)
    out_dir = Path(args.out or input_dir / "dataset")
    if args.manifest:
        manifest_path = Path(args.manifest)
    else:
        # Prefer the reviewed manifest, but fall back to (or update from) the
        # auto-proposed one that --auto writes next to the crops.
        candidates = [
            input_dir / "manifest.csv",
            Path(args.out or input_dir / "crops") / "manifest_auto.csv",
        ]
        existing = [path for path in candidates if path.is_file()]
        manifest_path = (
            max(existing, key=lambda path: path.stat().st_mtime)
            if existing
            else candidates[0]
        )
    rows = load_manifest(manifest_path)
    if not rows:
        print(f"No manifest at {manifest_path}. Run --auto first.")
        return 1
    print("Manifest:", manifest_path)

    usable: list[dict[str, str]] = []
    for row in rows:
        if not is_signal(row) or is_non_data(row):
            continue
        if not args.include_unlicensed and is_unlicensed(row):
            print(f"skip  {row.get('file')}: {row.get('licence')}")
            continue
        usable.append(row)
    assignment = choose_splits(usable, args.val)

    counts: dict[tuple[str, str], int] = {}
    for row in usable:
        label = (row.get("label") or "").strip()
        source_name = row.get("file") or ""
        split = assignment.get(name_key(source_name), "train")

        crop_name = (row.get("crop") or "").strip()
        crop_path = manifest_path.parent / crop_name if crop_name else None
        if crop_path is not None and crop_path.is_file():
            crop = read_image(crop_path)
        else:
            source_path = find_source(input_dir, source_name)
            image = read_image(source_path) if source_path is not None else None
            box = parse_box(row.get("box"))
            if image is None or box is None:
                print(f"skip  {source_name}: missing image or box")
                continue
            crop = crop_square(image, box, size=args.size)
        if crop is None:
            print(f"skip  {source_name}: empty crop")
            continue

        target = out_dir / split / label_slug(label) / (
            f"{Path(source_name).stem}__{label_slug(label)}.jpg"
        )
        write_image(target, crop)
        counts[(split, label_slug(label))] = counts.get((split, label_slug(label)), 0) + 1

    if not counts:
        print("No labelled crops. Fill in the manifest boxes and labels first.")
        return 1
    print("Dataset written to", out_dir)
    for (split, label), count in sorted(counts.items()):
        print(f"  {split:5s} {label:24s} {count:4d}")
    thin = [label for (split, label), count in counts.items() if split == "train" and count < 20]
    if thin:
        print("\nWarning: fewer than 20 training crops for:", ", ".join(sorted(set(thin))))
        print("Treat these classes as smoke tests, not a trained model.")
    return 0


def run_one(args) -> int:
    input_dir = Path(args.input)
    path = Path(args.file)
    if not path.is_absolute():
        path = input_dir / path
    image = read_image(path)
    if image is None:
        print(f"Could not read {path}")
        return 1
    box = parse_box(args.rect)
    source = "rect"
    if box is None:
        proposal = auto_box(image, min_area=args.min_area, max_area=args.max_area)
        if proposal is None:
            print("No rect given and no red/green/amber blob found.")
            return 1
        box, colour, score, _fraction = proposal
        source = f"auto:{colour} ({score:.3f})"
    crop = crop_square(image, box, size=args.size)
    if crop is None:
        print("Empty crop.")
        return 1
    out_dir = Path(args.out or input_dir / "crops")
    target = out_dir / f"{path.stem}__crop.jpg"
    write_image(target, crop)
    print(f"{path.name}: box={format_box(box)} source={source}")
    print("Wrote", target)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--manifest", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--min-area", type=float, default=0.0002)
    parser.add_argument("--max-area", type=float, default=0.35)
    parser.add_argument("--val", type=float, default=0.2)
    parser.add_argument("--auto", action="store_true", help="propose crops + boxes")
    parser.add_argument("--split", action="store_true", help="write train/val folders")
    parser.add_argument("--file", help="one source image for a manual crop")
    parser.add_argument("--rect", help="x1,y1,x2,y2 for --file")
    parser.add_argument(
        "--include-unlicensed",
        action="store_true",
        help="include rows whose licence says DO NOT TRAIN",
    )
    args = parser.parse_args(argv)

    if args.file:
        return run_one(args)
    if args.auto:
        return run_auto(args)
    if args.split:
        return run_split(args)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
