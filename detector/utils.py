"""YOLOv8 inference helpers with a process-wide model cache.

Written against the current Ultralytics Python API (8.x):
    * ``YOLO(weights_path)`` loads a model.
    * ``model.predict(source=..., conf=..., verbose=False)`` returns a list of
      ``Results`` objects.
    * ``Results.plot()`` returns a BGR NumPy array with boxes and labels drawn.

The model is loaded lazily and only once per process. Inference is serialised
with a lock because a single Ultralytics model instance is not guaranteed to be
thread-safe when Django's development server handles concurrent requests.
"""

from __future__ import annotations

import os
import threading
from functools import cache
from pathlib import Path
from typing import Any

# Resolve weights relative to this module, never from a hardcoded path.
WEIGHTS_PATH = Path(__file__).resolve().parent / "weights" / "best.pt"
ONNX_WEIGHTS_PATH = WEIGHTS_PATH.with_suffix(".onnx")

# Default confidence threshold. Lower values find more objects but increase
# false positives; higher values are stricter. Callers may override per request.
DEFAULT_CONFIDENCE = 0.4

_model = None
_model_lock = threading.Lock()
_inference_lock = threading.Lock()


class ModelNotAvailableError(FileNotFoundError):
    """Raised when the trained weights file is missing."""


@cache
def get_onnx_model():
    if not ONNX_WEIGHTS_PATH.is_file():
        raise ModelNotAvailableError(
            "No best.onnx found. Run 'python -m training.export_onnx' locally."
        )
    from .onnx_detector import ONNXDetector

    return ONNXDetector(ONNX_WEIGHTS_PATH)


def get_model():
    """Load and return the cached YOLO model (thread-safe singleton).

    Raises:
        ModelNotAvailableError: If ``detector/weights/best.pt`` is missing.
    """
    global _model

    if _model is None:
        with _model_lock:
            # Double-checked locking: avoid importing Ultralytics (slow, heavy)
            # and reloading weights while another thread is already doing it.
            if _model is None:
                if not WEIGHTS_PATH.is_file():
                    raise ModelNotAvailableError(
                        f"No trained model weights found at {WEIGHTS_PATH}. "
                        "Run 'python training/train.py' to fine-tune YOLOv8, or "
                        "copy a trained best.pt into detector/weights/."
                    )
                from ultralytics import YOLO

                _model = YOLO(str(WEIGHTS_PATH))

    return _model


def run_detection(
    image_path: str | Path, conf_threshold: float = DEFAULT_CONFIDENCE
) -> tuple[Any, list[dict[str, Any]]]:
    """Run plastic waste detection on an image.

    Args:
        image_path: Path to the image on disk.
        conf_threshold: Minimum confidence (0.0-1.0) for a detection to count.

    Returns:
        A tuple ``(annotated_image, detections)`` where ``annotated_image`` is
        a BGR NumPy array (as returned by Ultralytics ``Results.plot()``) and
        ``detections`` is a list of dictionaries with the keys ``class_name``,
        ``confidence`` and ``bbox`` (``[x1, y1, x2, y2]`` in pixels).

    Raises:
        ValueError: If ``conf_threshold`` is out of range.
        FileNotFoundError: If the image or model weights do not exist.
        RuntimeError: If YOLO does not return any result for the image.
    """
    if not 0.0 <= conf_threshold <= 1.0:
        raise ValueError("conf_threshold must be between 0.0 and 1.0")

    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    if os.environ.get("DETECTOR_BACKEND") == "onnx":
        with _inference_lock:
            return get_onnx_model().predict(path, conf_threshold)

    # Load weights before taking the inference lock so the first request does
    # not hold both locks while the model is read from disk.
    model = get_model()

    with _inference_lock:
        results = model.predict(
            source=str(path),
            conf=conf_threshold,
            verbose=False,
        )

    annotated_image = None
    detections: list[dict[str, Any]] = []

    for result in results:
        # Results.plot() draws XYXY boxes, labels and confidences on a copy of
        # the image and returns it in OpenCV's BGR channel order.
        annotated_image = result.plot()

        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            # A valid image with zero detections is a normal outcome.
            continue

        names = result.names
        xyxy = boxes.xyxy.detach().cpu().numpy()
        confidences = boxes.conf.detach().cpu().numpy()
        class_ids = boxes.cls.detach().cpu().numpy().astype(int)

        for coordinates, confidence, class_id in zip(xyxy, confidences, class_ids):
            class_name = (
                names.get(int(class_id), str(class_id))
                if isinstance(names, dict)
                else names[int(class_id)]
            )
            detections.append(
                {
                    "class_name": str(class_name),
                    "confidence": round(float(confidence), 4),
                    "bbox": [round(float(value), 2) for value in coordinates],
                }
            )

    if annotated_image is None:
        raise RuntimeError(
            "YOLO did not return a result for this image. The file may be "
            "corrupt or use an unsupported format."
        )

    return annotated_image, detections
