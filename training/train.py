#!/usr/bin/env python
"""Fine-tune YOLOv8 Nano on the PlasticVision-BD dataset.

Usage:
    python training/train.py
    python training/train.py --epochs 3 --batch 8   # quick CPU smoke test

What the script does:
    1. Verifies that the dataset exists in training/datasets/.
    2. Loads training/data.yaml and validates the five class names.
    3. Fine-tunes yolov8n.pt, automatically using CUDA when available.
    4. Runs validation on the best checkpoint and prints mAP, precision and
       recall per class.
    5. Copies the best weights to detector/weights/best.pt.

The Ultralytics calls below use the current Python API (Ultralytics 8.x):
``YOLO(...)``, ``model.train(...)``, ``model.val(...)`` and the ``metrics.box``
object. Arguments that were renamed or removed in older releases are not used.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer

TRAINING_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TRAINING_DIR.parent
DATASET_DIR = TRAINING_DIR / "datasets"
DATA_YAML = TRAINING_DIR / "data.yaml"
RUNS_DIR = TRAINING_DIR / "runs"
RUN_NAME = "plastic_v1"
DETECTOR_WEIGHTS = PROJECT_ROOT / "detector" / "weights" / "best.pt"
MAX_VALIDATION_BATCH = 8

EXPECTED_CLASSES = [
    "Plastic-Bottle",
    "Plastic-Cup",
    "Plastic-Packet",
    "Plastic-Straw",
    "Polythene",
]
DOWNLOAD_URL = "https://data.mendeley.com/public-api/zip/wsxmhf8sgv/download/2"


class PlasticDetectionTrainer(DetectionTrainer):
    """Keep validation memory independent of the training batch size."""

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
        if mode == "val":
            # Ultralytics normally validates with twice the training batch.
            batch_size = min(batch_size, MAX_VALIDATION_BATCH)
        return super().get_dataloader(dataset_path, batch_size, rank, mode)


def parse_args() -> argparse.Namespace:
    """Parse command-line overrides for the training run."""
    parser = argparse.ArgumentParser(
        description="Fine-tune YOLOv8n on the PlasticVision-BD dataset."
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs (default: 50).",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=8,
        help=(
            "Batch size; lower it if you run out of memory (default: 8). "
            "GPU users can usually raise this to 16-32."
        ),
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help=(
            "Training image size (default: 640). Use 512 to cut memory use "
            "and speed up CPU training."
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help=(
            "Dataloader worker processes (default: 0). Zero is safest on "
            "Windows with limited RAM because each worker duplicates memory."
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Resume the most recent run from training/runs/plastic_v1/weights/"
            "last.pt instead of starting over."
        ),
    )
    return parser.parse_args()


def fail(message: str) -> None:
    """Print an actionable error and exit with a non-zero status."""
    print(f"\nERROR: {message}\n", file=sys.stderr)
    sys.exit(1)


def ensure_dataset() -> None:
    """Exit with download instructions when the dataset is absent."""
    if not DATASET_DIR.is_dir():
        fail(
            "Dataset not found at training/datasets/.\n\n"
            f"Download PlasticVision-BD from:\n    {DOWNLOAD_URL}\n\n"
            "Extract it so that the five expected class folders (labels) and "
            "images live under training/datasets/. See README.md for the "
            "expected layout."
        )

    image_patterns = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")
    has_images = any(
        next(DATASET_DIR.rglob(pattern), None) is not None for pattern in image_patterns
    )
    if not has_images:
        fail(
            "training/datasets/ exists but contains no JPG/PNG images.\n"
            f"Download the dataset from:\n    {DOWNLOAD_URL}\n"
            "and extract it into training/datasets/."
        )


def load_data_config() -> dict:
    """Load data.yaml, validate class names, and make paths absolute.

    Ultralytics resolves a relative ``path`` against its own datasets directory,
    not against the YAML file, so we always pass an absolute dataset path.
    """
    if not DATA_YAML.is_file():
        fail(f"Dataset configuration not found: {DATA_YAML}")

    with DATA_YAML.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    if not isinstance(config, dict):
        fail(f"{DATA_YAML} must contain a YAML mapping.")

    raw_names = config.get("names")
    if isinstance(raw_names, dict):
        try:
            class_names = [str(raw_names[key]) for key in sorted(raw_names, key=int)]
        except (TypeError, ValueError):
            fail("The 'names' mapping in data.yaml must use numeric keys.")
    elif isinstance(raw_names, list):
        class_names = [str(name) for name in raw_names]
    else:
        fail("data.yaml is missing a valid 'names' list or mapping.")

    if class_names != EXPECTED_CLASSES:
        fail(
            "Class names in data.yaml do not match PlasticVision-BD.\n"
            f"  Expected: {EXPECTED_CLASSES}\n"
            f"  Found:    {class_names}"
        )

    for split in ("train", "val"):
        if split not in config:
            fail(f"data.yaml is missing the '{split}' split.")

    # Check the split paths exist so layout mistakes fail fast with a clear
    # message instead of deep inside the Ultralytics data loader.
    for split in ("train", "val"):
        value = config[split]
        if not isinstance(value, str) or value.endswith(".txt"):
            continue  # Lists of paths / txt manifests are valid YOLO inputs.
        split_path = Path(value)
        resolved = split_path if split_path.is_absolute() else DATASET_DIR / split_path
        if not resolved.exists():
            fail(
                f"The '{split}' path in data.yaml does not exist: {resolved}\n"
                "Edit training/data.yaml so 'train' and 'val' point at the "
                "image folders extracted from the dataset."
            )

    config = dict(config)
    config["path"] = str(DATASET_DIR)
    config["names"] = {index: name for index, name in enumerate(EXPECTED_CLASSES)}
    return config


def write_resolved_data_yaml(config: dict) -> Path:
    """Write a temporary YAML with an absolute dataset path.

    Ultralytics' ``check_det_dataset`` accepts a YAML file path, not a dict, and
    resolves a relative ``path`` against its own datasets directory. Writing a
    resolved copy keeps the checked-in ``training/data.yaml`` portable while
    guaranteeing that training and validation use the same absolute paths.
    """
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    resolved_path = RUNS_DIR / "data_resolved.yaml"
    with resolved_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False, allow_unicode=True)
    return resolved_path


def select_device() -> str:
    """Use CUDA when available, otherwise fall back to CPU."""
    if torch.cuda.is_available():
        return "0"
    return "cpu"


def resolve_best_weights(model: YOLO) -> Path:
    """Return the best checkpoint produced by the training run."""
    candidates = [RUNS_DIR / RUN_NAME / "weights" / "best.pt"]

    trainer = getattr(model, "trainer", None)
    trainer_best = getattr(trainer, "best", None) if trainer else None
    if trainer_best:
        candidates.append(Path(trainer_best))

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    fail(
        "Training finished but no best.pt checkpoint was found. Check the "
        f"run directory: {RUNS_DIR / RUN_NAME}"
    )


def print_metrics(metrics) -> None:
    """Print overall and per-class validation metrics."""
    box = metrics.box
    names = metrics.names

    print("\n" + "=" * 66)
    print("VALIDATION METRICS (best checkpoint)")
    print("=" * 66)
    print(f"  mAP@0.50        : {float(box.map50):.4f}")
    print(f"  mAP@0.50:0.95   : {float(box.map):.4f}")
    print(f"  Precision (mean): {float(box.mp):.4f}")
    print(f"  Recall (mean)   : {float(box.mr):.4f}")
    print("-" * 66)
    print(f"{'Class':<20}{'Precision':>11}{'Recall':>9}{'mAP50':>9}{'mAP50-95':>11}")
    print("-" * 66)

    for position, class_id in enumerate(box.ap_class_index):
        class_name = (
            names.get(int(class_id), str(class_id))
            if isinstance(names, dict)
            else names[int(class_id)]
        )
        print(
            f"{class_name:<20}"
            f"{float(box.p[position]):>11.4f}"
            f"{float(box.r[position]):>9.4f}"
            f"{float(box.ap50[position]):>9.4f}"
            f"{float(box.ap[position]):>11.4f}"
        )

    print("=" * 66 + "\n")


def main() -> None:
    """Run the full training and validation pipeline."""
    args = parse_args()

    if args.epochs < 1:
        fail("--epochs must be at least 1.")
    if args.batch < 1:
        fail("--batch must be at least 1.")
    if args.imgsz < 32:
        fail("--imgsz must be at least 32.")
    if args.workers < 0:
        fail("--workers cannot be negative.")

    ensure_dataset()
    data_config = load_data_config()
    resolved_data_yaml = write_resolved_data_yaml(data_config)
    device = select_device()

    print("=" * 66)
    print("PlasticVision-BD - YOLOv8n fine-tuning")
    print("=" * 66)
    print(f"  Dataset : {DATASET_DIR}")
    print(f"  Config  : {DATA_YAML}")
    print(f"  Resolved: {resolved_data_yaml}")
    print(f"  Classes : {', '.join(EXPECTED_CLASSES)}")
    print(f"  Epochs  : {args.epochs}")
    print(f"  Batch   : {args.batch}")
    print(f"  Img size: {args.imgsz}")
    print(f"  Workers : {args.workers}")
    print(f"  Device  : {device}")
    if device == "0":
        print(f"  GPU     : {torch.cuda.get_device_name(0)}")
    else:
        print("  Note    : No CUDA GPU detected; training on CPU will be slow.")
    print("=" * 66 + "\n")

    last_weights = RUNS_DIR / RUN_NAME / "weights" / "last.pt"

    if args.resume:
        if not last_weights.is_file():
            fail(
                "Cannot resume: no last.pt found at "
                f"{last_weights}. Start a fresh run without --resume."
            )
        print(f"Resuming from {last_weights} ...")
        model = YOLO(str(last_weights))
        # Ultralytics restores the saved training arguments when resuming, but
        # workers are overridden so a low-memory setting is respected.
        model.train(
            trainer=PlasticDetectionTrainer,
            resume=True,
            device=device,
            workers=args.workers,
        )
        best_weights = resolve_best_weights(model)
    else:
        # Prefer a locally supplied yolov8n.pt (offline use); otherwise
        # Ultralytics downloads the COCO-pretrained checkpoint automatically.
        local_weights = TRAINING_DIR / "yolov8n.pt"
        starting_weights = (
            str(local_weights) if local_weights.is_file() else "yolov8n.pt"
        )

        start_time = time.time()
        model = YOLO(starting_weights)

        model.train(
            trainer=PlasticDetectionTrainer,
            data=str(resolved_data_yaml),
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            workers=args.workers,
            project=str(RUNS_DIR),
            name=RUN_NAME,
            cache=False,
            exist_ok=True,
            device=device,
            plots=True,
            verbose=True,
        )

        best_weights = resolve_best_weights(model)
        print(f"Training complete in {(time.time() - start_time) / 60:.1f} min.")
        print(f"Best checkpoint: {best_weights}")

    # Validate the best checkpoint explicitly rather than relying on whichever
    # weights happen to be loaded in memory after training.
    best_model = YOLO(str(best_weights))
    metrics = best_model.val(
        data=str(resolved_data_yaml),
        device=device,
        split="val",
        batch=MAX_VALIDATION_BATCH,
        imgsz=args.imgsz,
        workers=0,
        project=str(RUNS_DIR),
        name=f"{RUN_NAME}_val",
        exist_ok=True,
    )
    print_metrics(metrics)

    DETECTOR_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_weights, DETECTOR_WEIGHTS)
    print(f"Copied best weights to: {DETECTOR_WEIGHTS}")
    print("The Django app is now ready to run detections.")


if __name__ == "__main__":
    main()
