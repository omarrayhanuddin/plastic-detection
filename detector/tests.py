"""Smoke tests for the upload, result, and history views.

The YOLO inference call is mocked so these tests run quickly without loading
Torch or the trained weights. They still exercise image validation, result
image writing, JSON persistence, redirects, and template rendering.
"""

import io
import json
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from django.urls import reverse
from PIL import Image

from .models import DetectionHistory

TEST_MEDIA_ROOT = Path(tempfile.mkdtemp(prefix="plasticvision-tests-"))


def make_image_file(name="sample.jpg", color=(120, 200, 80)):
    """Create a small valid image suitable for SimpleUploadedFile."""
    buffer = io.BytesIO()
    Image.new("RGB", (64, 48), color=color).save(buffer, format="JPEG")
    buffer.seek(0)
    return SimpleUploadedFile(name, buffer.read(), content_type="image/jpeg")


@override_settings(MEDIA_ROOT=TEST_MEDIA_ROOT)
class DetectorViewTests(TestCase):
    """End-to-end view tests with mocked inference."""

    @classmethod
    def tearDownClass(cls):
        super().tearDownClass()
        shutil.rmtree(TEST_MEDIA_ROOT, ignore_errors=True)

    def test_index_get_renders_upload_form(self):
        response = self.client.get(reverse("detector:index"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Detect Plastic Waste")
        self.assertContains(response, "Drag &amp; drop an image here")

    def test_non_image_upload_is_rejected(self):
        bad_file = SimpleUploadedFile(
            "notes.txt", b"not an image", content_type="text/plain"
        )
        response = self.client.post(
            reverse("detector:index"), {"image": bad_file}, follow=True
        )
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Only JPG, JPEG, and PNG images")
        self.assertEqual(DetectionHistory.objects.count(), 0)

    def test_spoofed_image_upload_is_rejected(self):
        fake_image = SimpleUploadedFile(
            "fake.jpg", b"this is not a jpeg", content_type="image/jpeg"
        )
        response = self.client.post(
            reverse("detector:index"), {"image": fake_image}, follow=True
        )
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "not a valid image")
        self.assertEqual(DetectionHistory.objects.count(), 0)

    @patch("detector.views.run_detection")
    def test_successful_detection_creates_record_and_result(self, mock_detect):
        annotated = np.full((48, 64, 3), 100, dtype=np.uint8)
        detections = [
            {
                "class_name": "Plastic-Bottle",
                "confidence": 0.8765,
                "bbox": [1.0, 2.0, 30.0, 40.0],
            }
        ]
        mock_detect.return_value = (annotated, detections)

        response = self.client.post(
            reverse("detector:index"),
            {"image": make_image_file()},
            follow=True,
        )

        self.assertEqual(response.status_code, 200)
        record = DetectionHistory.objects.get()
        self.assertTrue(record.result_image.name.startswith("results/"))
        self.assertTrue((TEST_MEDIA_ROOT / record.result_image.name).is_file())
        self.assertEqual(json.loads(record.detections_json), detections)
        self.assertContains(response, "Plastic-Bottle")
        self.assertContains(response, "87.6%")
        self.assertContains(response, "Detection summary")

    @patch("detector.views.run_detection")
    def test_zero_detections_shows_empty_state(self, mock_detect):
        annotated = np.full((48, 64, 3), 255, dtype=np.uint8)
        mock_detect.return_value = (annotated, [])

        response = self.client.post(
            reverse("detector:index"),
            {"image": make_image_file()},
            follow=True,
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "No plastic waste detected in this image.")

    @patch("detector.views.run_detection")
    def test_missing_weights_cleans_up_record(self, mock_detect):
        from .utils import ModelNotAvailableError

        mock_detect.side_effect = ModelNotAvailableError("weights missing")

        response = self.client.post(
            reverse("detector:index"),
            {"image": make_image_file()},
            follow=True,
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "detection model is not available")
        self.assertEqual(DetectionHistory.objects.count(), 0)

    def test_history_lists_existing_records(self):
        DetectionHistory.objects.create(original_image=make_image_file())
        response = self.client.get(reverse("detector:history"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Detection #")
        self.assertContains(response, "1 saved run")
