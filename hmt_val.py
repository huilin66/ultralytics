"""Re-evaluate every trained HMT checkpoint with one validation protocol.

Loads ``runs/detect/hmt-<dataset>-v6.2-<arch>/weights/best.pt`` for the three single-modality datasets and
the merged two-modality dataset, validates at 960 px with ``conf=0.001``, and writes one CSV/JSON summary.

Usage::

    python hmt_val.py
    python hmt_val.py --dataset rgb merged --arch yolov8x yolo26x
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import demo_multimodal_base as mm_base
import hmt_common
from ultralytics import YOLO

OUT_DIR = Path("runs/hmt_val")


def checkpoint(dataset: str, arch: str) -> Path:
    """Return the best checkpoint path for one run."""
    return Path("runs/detect") / f"hmt-{dataset}-v6.2-{arch}-{hmt_common.IMGSZ}" / "weights" / "best.pt"


def evaluate(dataset: str, arch: str) -> dict:
    """Validate one checkpoint and return its metrics."""
    weights = checkpoint(dataset, arch)
    if not weights.exists():
        return {"dataset": dataset, "arch": arch, "error": "missing best.pt"}
    kwargs = {
        "data": hmt_common.DATASETS[dataset],
        "imgsz": hmt_common.IMGSZ,
        "conf": 0.001,
        "batch": hmt_common.ARCHS[arch].get("batch", hmt_common.BATCH),
        "device": hmt_common.DEVICE,
        "plots": False,
        "verbose": False,
    }
    model = mm_base.build_model(weights) if dataset == "merged" else YOLO(str(weights))
    metrics = model.val(**kwargs)
    names = metrics.names
    box = metrics.box
    per_class = {}
    for position, class_index in enumerate(box.ap_class_index):
        per_class[names[int(class_index)]] = {
            "P": round(float(box.p[position]), 4),
            "R": round(float(box.r[position]), 4),
            "AP50": round(float(box.ap50[position]), 4),
            "AP50-95": round(float(box.ap[position]), 4),
        }
    return {
        "dataset": dataset,
        "arch": arch,
        "mAP50-95": round(float(box.map), 4),
        "mAP50": round(float(box.map50), 4),
        "per_class": per_class,
    }


def main() -> None:
    """Evaluate the requested runs and write the summary files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", nargs="*", default=["rgb", "cube", "t", "merged"], choices=list(hmt_common.DATASETS))
    parser.add_argument("--arch", nargs="*", default=list(hmt_common.ARCHS), choices=sorted(hmt_common.ARCHS))
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for dataset in args.dataset:
        for arch in args.arch:
            print(f"[VAL] {dataset} / {arch}", flush=True)
            row = evaluate(dataset, arch)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            rows.append(row)

    (OUT_DIR / "summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    with (OUT_DIR / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dataset", "arch", "mAP50-95", "mAP50", "per_class"])
        for row in rows:
            writer.writerow(
                [
                    row["dataset"],
                    row["arch"],
                    row.get("mAP50-95", ""),
                    row.get("mAP50", ""),
                    json.dumps(row.get("per_class", {}), ensure_ascii=False),
                ]
            )
    print(f"saved {OUT_DIR / 'summary.csv'}")


if __name__ == "__main__":
    main()
