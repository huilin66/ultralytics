"""Shared configuration for the HMT v6.2 single- and two-modality training runs.

Every run (single modality, merged two-modality) uses the same optimizer, schedule, image size and batch so the
results stay comparable. Only the model family and the dataset change.
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

DATASETS = {
    "rgb": "ultralytics/cfg/datasets_hmt/hmt_rgb_update_v6.2.yaml",
    "cube": "ultralytics/cfg/datasets_hmt/hmt_cube_update_v6.2.yaml",
    "t": "ultralytics/cfg/datasets_hmt/hmt_t_update_v6.2.yaml",
    "merged": "ultralytics/cfg/datasets_hmt/hmt_merged_v6.2.yaml",
}

ARCHS = {
    "yolov8x": {
        "fn": "yolo8",
        "cfg": "yolov8x.yaml",
        "weights": "yolov8x.pt",
        "mm": "ultralytics/cfg/mmodels/yolov8x-mm2-31-bf.yaml",
    },
    "yolov9e": {
        "fn": "yolo9",
        "cfg": "yolov9e.yaml",
        "weights": "yolov9e.pt",
        "mm": "ultralytics/cfg/mmodels/yolov9e-mm2-31-bf.yaml",
    },
    "yolov10x": {
        "fn": "yolo10",
        "cfg": "yolov10x.yaml",
        "weights": "yolov10x.pt",
        "mm": "ultralytics/cfg/mmodels/yolov10x-mm2-31-bf.yaml",
    },
    "yolo11x": {
        "fn": "yolo11",
        "cfg": "yolo11x.yaml",
        "weights": "yolo11x.pt",
        "mm": "ultralytics/cfg/mmodels/yolo11x-mm2-31-bf.yaml",
    },
    "yolo12x": {
        "fn": "yolo12",
        "cfg": "yolo12x.yaml",
        "weights": "yolo12x.pt",
        "mm": "ultralytics/cfg/mmodels/yolo12x-mm2-31-bf.yaml",
    },
    "yolo26x": {
        "fn": "yolo26",
        "cfg": "yolo26x.yaml",
        "weights": "yolo26x.pt",
        "mm": "ultralytics/cfg/mmodels/yolo26x-mm2-31-bf.yaml",
    },
}

DEVICE = "cuda:0"
SEED = 0
IMGSZ = int(os.environ.get("HMT_IMGSZ", "640"))
BATCH = int(os.environ.get("HMT_BATCH", "4"))
EPOCHS = int(os.environ.get("HMT_EPOCHS", "100"))
WORKERS = 8

# One recipe for every run: explicit AdamW instead of the auto optimizer so single- and two-modality
# runs differ only in the model/data pair.
TRAIN_ARGS = {
    "imgsz": IMGSZ,
    "batch": BATCH,
    "epochs": EPOCHS,
    "device": DEVICE,
    "workers": WORKERS,
    "seed": SEED,
    "val": True,
    "plots": False,
    "deterministic": True,
    "patience": EPOCHS,
    "optimizer": "AdamW",
    "lr0": 1e-3,
    "lrf": 0.01,
    "cos_lr": True,
    "warmup_epochs": 0.5,
    "momentum": 0.937,
    "weight_decay": 5e-4,
    "close_mosaic": 10,
}

# Smoke pass: same recipe, one epoch over the full split, so a mid-training failure shows up before the
# long runs start.
SMOKE_ARGS = {
    **TRAIN_ARGS,
    "epochs": 1,
    "patience": 1,
}


def run_single(dataset: str, archs: list[str], smoke: bool = False) -> None:
    """Train every requested architecture on one single-modality HMT dataset."""
    import demo_base

    demo_base.TASK = "detect"
    demo_base.DEVICE = DEVICE
    suffix = "-smoke" if smoke else ""
    for arch in archs:
        spec = ARCHS[arch]
        args = dict(SMOKE_ARGS if smoke else TRAIN_ARGS)
        args["batch"] = spec.get("batch", args["batch"])
        print(f"[HMT] single {dataset} / {arch} / {'smoke' if smoke else 'train'}", flush=True)
        getattr(demo_base, spec["fn"])(
            spec["cfg"],
            weight_path=spec["weights"],
            auto_optim=False,
            data=DATASETS[dataset],
            name=f"hmt-{dataset}-v6.2-{arch}-{IMGSZ}{suffix}",
            **args,
        )


def run_merged(archs: list[str], smoke: bool = False) -> None:
    """Train every requested two-modality architecture on the merged HMT dataset."""
    import demo_multimodal_base as base
    from ultralytics import YOLO

    args = dict(SMOKE_ARGS if smoke else TRAIN_ARGS)
    suffix = "-smoke" if smoke else ""
    for arch in archs:
        spec = ARCHS[arch]
        args["batch"] = spec.get("batch", args["batch"])
        print(f"[HMT] merged / {arch} / {'smoke' if smoke else 'train'}", flush=True)
        # Checkpoints store a rescaled YAML, so rebuild the donor from the canonical config before
        # loading the weights; the copy plan is derived from the canonical graph.
        donor = YOLO(spec["cfg"], task="detect")
        donor.load(spec["weights"])
        base.model_train(
            spec["mm"],
            DATASETS["merged"],
            pretrain_path=donor.model,
            task="detect",
            name=f"hmt-merged-v6.2-{arch}-{IMGSZ}{suffix}",
            **args,
        )

