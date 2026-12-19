#!/usr/bin/env python3
# Author: David Li, SISHK

"""Build the local image-reference gallery with MobileCLIP2-S2.

The app compares a live frame with a handful of reference photos to avoid
guessing a skyline/landmark and to separate a bus stop from a street lamp.
Only the embeddings and a small manifest are shipped; the source photos stay in
``sample_photos/`` and are not copied into the app bundle.

    python tools/build_reference_gallery.py

Requires the MobileCLIP2-S2 bundle and the sample photos. Re-run after replacing
the references. Verify the source photo licences before distributing the
gallery; the embeddings are derived from them.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from adapters.models.clip import ClipSearch  # noqa: E402

# (relative path, spoken label, kind)
REFERENCES = [
    ("sample_photos/HK/Hong_Kong_Night_Skyline.jpg", "Hong Kong Island night skyline", "city"),
    ("sample_photos/HK/images5.jpeg", "Central and Victoria Harbour from above", "city"),
    ("sample_photos/HK/images7.jpeg", "Central skyline at dusk", "city"),
    ("sample_photos/HK/pexels-willianjusten-35568036.jpg", "Bank of China Tower and Central", "landmark"),
    ("sample_photos/HK/PY241216TST006.jpg", "Tsim Sha Tsui street with a Canton Road sign", "city"),
    ("sample_photos/HK/HK_QWB_traffic.jpg", "Queensway in Admiralty with glass towers and buses", "city"),
    ("sample_photos/HK/Ki-Lung-Street.jpg", "Ki Lung Street shophouses and stalls", "city"),
    ("sample_photos/HK/HK_Admiralty_Drake_Street_Admiralty_Centre_sidewalk_visitors_waiting_Nov-2012.jpg", "Admiralty Centre sidewalk", "city"),
    ("sample_photos/HK/images1.jpeg", "Hong Kong street junction with old buildings", "city"),
    ("sample_photos/HK/images2.jpeg", "Hong Kong street corner with old tenements", "city"),
    ("sample_photos/HK/images3.jpeg", "bus stop outside a shopping mall", "bus_stop"),
    ("sample_photos/HK/images4.jpeg", "busy street with double-decker buses and neon signs", "city"),
    ("sample_photos/HK/images6.jpeg", "view over a Hong Kong park and harbour", "city"),
    ("sample_photos/HK/ywCraPc9YWa94qnX3eT5FY.jpg", "Hong Kong street canyon with shops and pedestrians", "city"),
    ("sample_photos/Lamps/50076269indexPhoto.jpg", "green decorative street lamp", "lamp"),
    ("sample_photos/Lamps/decorative-road-light.jpg", "double street lamp between towers", "lamp"),
    ("sample_photos/Lamps/images.jpeg", "row of decorative lamps at night", "lamp"),
    ("sample_photos/Lamps/images2.jpeg", "tall grey street lamp", "lamp"),
    ("sample_photos/Lamps/README.jpeg", "green street lamp beside a tree", "lamp"),
    ("sample_photos/bus/bustop02_20250213.jpg", "KMB bus stop sign and shelter", "bus_stop"),
    ("sample_photos/bus/HK_Central_Man_Kwong_Street_Harbour_Building_Bus_Stop_KMB_n_Citybus_1.JPG", "KMB and Citybus stop signs", "bus_stop"),
    ("sample_photos/bus/South_Horizons_Public_Transport_Interchange.jpg", "covered bus terminus", "bus_stop"),
    ("sample_photos/bus/images.jpeg", "bus stop shelter", "bus_stop"),
    ("sample_photos/bus/images (1).jpeg", "bus stop sign", "bus_stop"),
    ("sample_photos/bus/images (2).jpeg", "bus stop", "bus_stop"),
    ("sample_photos/bus/bus-shelter-advertising.jpg", "bus shelter with advertising", "bus_stop"),
    ("sample_photos/bus/caption.jpg", "bus stop", "bus_stop"),
    ("sample_photos/bus/Bus-4-scaled.webp", "bus stop", "bus_stop"),
    ("sample_photos/Ocean Promenade/Avenue-Stars-5.renditionimage.900.900.jpeg", "waterfront promenade with the harbour skyline", "promenade"),
    ("sample_photos/Ocean Promenade/af14ae58-cf3b-4435-a299-1a049bebdc64_75ba2df3.jpg.webp", "harbourfront promenade beside a raised road", "promenade"),
    ("sample_photos/Ocean Promenade/deep-water-bay-hong-kong-6.jpg", "seaside promenade with a railing and lamp", "promenade"),
    ("sample_photos/Ocean Promenade/images.jpeg", "paved waterfront promenade along the harbour", "promenade"),
    ("sample_photos/Ocean Promenade/images2.jpeg", "paved promenade with palm trees and a clock tower", "promenade"),
    ("sample_photos/HK/HK_QWB_traffic.jpg", "multi-lane road with buses and trams", "road"),
    ("sample_photos/HK/PY241216TST006.jpg", "Canton Road with vehicles and shops", "road"),
    ("sample_photos/HK/images4.jpeg", "busy road with double-decker buses", "road"),
    ("sample_photos/HK/images1.jpeg", "street junction with traffic", "road"),
    ("sample_photos/HK/images2.jpeg", "street corner with traffic and pedestrians", "road"),
    # Room examples: these give the toilet/bathroom class a strong local
    # anchor so a tiled bathroom is not misdescribed as a kitchen.
    ("sample_photos/Toilet/10-beautiful-hong-kong-bathrooms-youll-want-to-linger-in-274-2.webp", "a toilet or bathroom", "toilet"),
    ("sample_photos/Toilet/HK+Toilet+Room+Toilet+1.jpeg.webp", "a toilet or bathroom", "toilet"),
    ("sample_photos/Toilet/Pasted 2026-12-19 at 9.01.38 PM.png", "a toilet or bathroom", "toilet"),
    ("sample_photos/Toilet/images.jpeg", "a toilet or bathroom", "toilet"),
    ("sample_photos/Toilet/toilet.jpg", "a toilet or bathroom", "toilet"),
]


def main() -> int:
    clip = ClipSearch()
    if not clip.available():
        print(f"MobileCLIP2-S2 unavailable: {clip.error}", file=sys.stderr)
        return 1
    embeddings = []
    rows = []
    for relative, label, kind in REFERENCES:
        path = ROOT / relative
        if not path.is_file():
            print(f"skip  {relative}: missing")
            continue
        image = __import__("cv2").imread(str(path))
        if image is None:
            print(f"skip  {relative}: unreadable")
            continue
        embedding = clip.encode_image(image)
        embeddings.append(embedding)
        rows.append({"file": relative, "label": label, "kind": kind})
        print(f"embed {relative} -> {label}")
    if not embeddings:
        print("No references embedded.", file=sys.stderr)
        return 1
    out = ROOT / "src" / "assets" / "vision"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "reference_gallery.npz",
        embeddings=np.stack(embeddings).astype(np.float32),
    )
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "note": "Embeddings derived from sample_photos; verify source photo licences before distribution.",
                "model": "MobileCLIP2-S2",
                "entries": rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(rows)} references to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
