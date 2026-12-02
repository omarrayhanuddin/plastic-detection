"""Run a YOLOv8 export on the CPU without importing the training stack."""

from ast import literal_eval
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

CLASS_COLORS = {
    "Plastic-Bottle": (235, 120, 37),
    "Plastic-Cup": (69, 158, 21),
    "Plastic-Packet": (22, 113, 234),
    "Plastic-Straw": (235, 58, 147),
    "Polythene": (107, 99, 91),
}


class ONNXDetector:
    """Load a fixed-size export with duplicate-box filtering in its graph."""

    def __init__(self, path: Path):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        (model_input,) = self.session.get_inputs()
        (model_output,) = self.session.get_outputs()
        batch, channels, height, width = model_input.shape
        metadata = self.session.get_modelmeta().custom_metadata_map
        self.names = literal_eval(metadata["names"])
        if (
            (batch, channels) != (1, 3)
            or not isinstance(height, int)
            or not isinstance(width, int)
            or model_output.shape[-1] != 6
            or set(self.names.values()) != CLASS_COLORS.keys()
        ):
            raise ValueError(
                "Expected the five-class export from training.export_onnx."
            )
        self.input_name = model_input.name
        self.height = height
        self.width = width

    def predict(self, path: Path, threshold: float):
        # imdecode also handles Unicode file paths on Windows.
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not decode image: {path.name}")
        return self.detect(image, threshold)

    def detect(self, image, threshold: float):
        """Letterbox the input, then map the predicted boxes back to the photo."""
        height, width = image.shape[:2]
        ratio = min(self.width / width, self.height / height)
        resized_width = max(1, round(width * ratio))
        resized_height = max(1, round(height * ratio))
        left = (self.width - resized_width) // 2
        top = (self.height - resized_height) // 2
        padded = np.full((self.height, self.width, 3), 114, dtype=np.uint8)
        padded[top : top + resized_height, left : left + resized_width] = cv2.resize(
            image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR
        )
        inputs = np.ascontiguousarray(
            padded[None, :, :, ::-1].transpose(0, 3, 1, 2), dtype=np.float32
        )
        inputs /= 255
        (predictions,) = self.session.run(None, {self.input_name: inputs})

        detections = []
        for x1, y1, x2, y2, score, class_id in predictions[0]:
            # The export pads unused rows with zeros.
            if score <= threshold:
                continue
            box = (np.array([x1, y1, x2, y2]) - [left, top, left, top]) / ratio
            box = np.clip(box, 0, [width, height, width, height])
            class_name = self.names[int(class_id)]
            confidence = float(score)
            detections.append(
                {
                    "class_name": class_name,
                    "confidence": round(confidence, 4),
                    "bbox": [round(float(value), 2) for value in box],
                }
            )

            x1, y1, x2, y2 = (round(value) for value in box)
            color = CLASS_COLORS[class_name]
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            label = f"{class_name} {confidence:.0%}"
            origin = (x1, max(16, y1 - 5))
            cv2.putText(
                image,
                label,
                origin,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (24, 24, 24),
                3,
                cv2.LINE_AA,
            )
            cv2.putText(
                image,
                label,
                origin,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        return image, detections
