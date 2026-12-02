"""Export the current or another trained checkpoint for Render."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from ultralytics import YOLO

from detector.onnx_detector import ONNXDetector

WEIGHTS = Path(__file__).resolve().parents[1] / "detector" / "weights"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=WEIGHTS / "best.pt")
    args = parser.parse_args()
    if not args.checkpoint.is_file() or args.checkpoint.suffix.lower() != ".pt":
        parser.error(f"Expected a trained .pt file: {args.checkpoint}")

    output = WEIGHTS / "best.onnx"
    # Only replace the deployable model after a successful export and CPU run.
    with TemporaryDirectory(dir=WEIGHTS) as folder:
        checkpoint = Path(folder) / "model.pt"
        shutil.copyfile(args.checkpoint, checkpoint)
        exported = YOLO(str(checkpoint), task="detect").export(
            format="onnx",
            imgsz=640,
            device="cpu",
            batch=1,
            dynamic=False,
            simplify=False,
            nms=True,
            conf=0.001,
            iou=0.7,
        )
        graph = Path(exported)
        model = ONNXDetector(graph)
        model.detect(np.zeros((640, 640, 3), dtype=np.uint8), 0.4)
        del model  # Release ONNX Runtime's file handles before replacing on Windows.
        graph.replace(output)
    print(f"Verified CPU export: {output} ({output.stat().st_size / 1024**2:.1f} MiB)")


if __name__ == "__main__":
    main()
