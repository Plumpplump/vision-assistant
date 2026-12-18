#!/usr/bin/env python3
# Author: David Li, SISHK

"""Train the TinyHAR-style vertical-motion classifier and export ONNX.

Dev-only: the runtime never imports torch. The exported model is a small
``(1, C, T)`` 1D CNN used by ``adapters/sensors/motion.py``.

Data format (one or more ``.npz`` files):

    x       float32 (N, T, C)   T = window samples, C = channels
    y       int64   (N,)        class index
    labels  list[str]           class names, e.g. ["still","walk","stairs_up",...]

Channels are ``ax, ay, az, gx, gy, gz, altitude``. Use 50 Hz, 2 s windows
(T=100) and a 0.5 s hop when recording.

    python tools/train_vertical_motion.py --data data/vertical_motion --out src/assets/models/tinyhar

Requires ``torch`` in the *training* environment (not in the app runtime).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def load_dataset(folder: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    files = sorted(folder.glob("*.npz"))
    if not files:
        raise SystemExit(f"No .npz files under {folder}")
    xs = []
    ys = []
    labels: list[str] = []
    for path in files:
        data = np.load(path, allow_pickle=True)
        x = np.asarray(data["x"], dtype=np.float32)
        y = np.asarray(data["y"], dtype=np.int64)
        file_labels = [str(label) for label in data["labels"].tolist()]
        if not labels:
            labels = file_labels
        elif labels != file_labels:
            raise SystemExit(f"{path}: labels differ from the first file")
        if x.ndim != 3:
            raise SystemExit(f"{path}: x must be (N, T, C), got {x.shape}")
        if x.shape[0] != y.shape[0]:
            raise SystemExit(f"{path}: x/y length mismatch")
        xs.append(x)
        ys.append(y)
    return np.concatenate(xs), np.concatenate(ys), labels


def build_model(torch, channels: int, classes: int, window: int):
    nn = torch.nn

    class SqueezeExcite(nn.Module):
        def __init__(self, channel_count: int) -> None:
            super().__init__()
            hidden = max(8, channel_count // 4)
            self.pool = nn.AdaptiveAvgPool1d(1)
            self.fc = nn.Sequential(
                nn.Linear(channel_count, hidden),
                nn.ReLU(),
                nn.Linear(hidden, channel_count),
                nn.Sigmoid(),
            )

        def forward(self, x):
            scale = self.fc(self.pool(x).squeeze(-1)).unsqueeze(-1)
            return x * scale

    class TinyHarNet(nn.Module):
        """Compact TinyHAR-style 1D CNN: conv blocks + squeeze-excite."""

        def __init__(self) -> None:
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv1d(channels, 32, kernel_size=7, padding=3),
                nn.BatchNorm1d(32),
                nn.ReLU(),
                nn.MaxPool1d(2),
                nn.Conv1d(32, 64, kernel_size=5, padding=2),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.MaxPool1d(2),
                nn.Conv1d(64, 128, kernel_size=3, padding=1),
                nn.BatchNorm1d(128),
                nn.ReLU(),
                SqueezeExcite(128),
            )
            self.head = nn.Sequential(
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(),
                nn.Dropout(0.2),
                nn.Linear(128, classes),
            )

        def forward(self, x):
            return self.head(self.features(x))

    return TinyHarNet()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(ROOT / "data" / "vertical_motion"))
    parser.add_argument("--out", default=str(ROOT / "src" / "assets" / "models" / "tinyhar"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    try:
        import torch
        from torch.utils.data import DataLoader, TensorDataset
    except Exception:
        print(
            "torch is not installed in this environment. Install it only in the "
            "training environment, then re-run:\n"
            "  pip install torch\n"
            "The app runtime uses ONNX Runtime and never imports torch.",
            file=sys.stderr,
        )
        return 1

    data_dir = Path(args.data)
    x, y, labels = load_dataset(data_dir)
    if x.shape[2] not in (6, 7):
        raise SystemExit(f"expected 6 or 7 channels, got {x.shape[2]}")
    classes = len(labels)
    if y.max(initial=0) >= classes:
        raise SystemExit("y contains a class index outside labels")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    order = np.random.permutation(len(x))
    x, y = x[order], y[order]
    val_count = max(1, int(round(len(x) * args.val))) if len(x) > 5 else 0
    x_val, y_val = x[:val_count], y[:val_count]
    x_train, y_train = x[val_count:], y[val_count:]

    mean = x_train.mean(axis=(0, 1))
    std = x_train.std(axis=(0, 1)) + 1e-5
    x_train = (x_train - mean) / std
    x_val = (x_val - mean) / std

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(torch, x.shape[2], classes, x.shape[1]).to(device)
    counts = np.bincount(y_train, minlength=classes).astype(np.float32)
    weights = torch.tensor(
        (counts.sum() / np.maximum(counts, 1)) / classes,
        dtype=torch.float32,
        device=device,
    )
    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(x_train),
            torch.from_numpy(y_train),
        ),
        batch_size=min(args.batch_size, max(1, len(x_train))),
        shuffle=True,
    )

    best_state = None
    best_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimiser.zero_grad()
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            optimiser.step()
            total += float(loss.item()) * len(batch_x)
        train_loss = total / max(1, len(x_train))
        if len(x_val):
            model.eval()
            with torch.no_grad():
                logits = model(torch.from_numpy(x_val).to(device))
                val_loss = float(
                    torch.nn.functional.cross_entropy(
                        logits, torch.from_numpy(y_val).to(device)
                    ).item()
                )
            if val_loss < best_loss:
                best_loss = val_loss
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
        else:
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        if epoch == 1 or epoch % 10 == 0:
            print(
                f"epoch {epoch:3d}  train {train_loss:.4f}"
                + (f"  val {val_loss:.4f}" if len(x_val) else "")
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval().cpu()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, x.shape[2], x.shape[1], dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(out_dir / "model.onnx"),
        input_names=["input"],
        output_names=["logits"],
        opset_version=17,
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    )
    (out_dir / "labels.json").write_text(
        json.dumps(labels, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "window": int(x.shape[1]),
                "channels": int(x.shape[2]),
                "mean": [float(value) for value in mean],
                "std": [float(value) for value in std],
                "labels": labels,
                "sample_rate_hz": 50,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {out_dir / 'model.onnx'}, labels.json and config.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
