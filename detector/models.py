"""Database models for PlasticVision."""

import json

from django.db import models


class DetectionHistory(models.Model):
    """One uploaded image plus the detection results produced for it."""

    original_image = models.ImageField(upload_to="uploads/")
    result_image = models.ImageField(upload_to="results/", blank=True, null=True)
    detections_json = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
        verbose_name = "Detection history entry"
        verbose_name_plural = "Detection history"

    def __str__(self):
        return f"Detection #{self.pk} - {self.created_at:%Y-%m-%d %H:%M}"

    @property
    def detections(self):
        """Return the stored detections as a list of dictionaries.

        Corrupt or legacy data should never break a page, so invalid JSON is
        treated as "no detections".
        """
        try:
            data = json.loads(self.detections_json or "[]")
        except (TypeError, ValueError):
            return []
        return data if isinstance(data, list) else []

    @property
    def detection_count(self):
        """Number of items found in this image."""
        return len(self.detections)

    @property
    def display_image(self):
        """Annotated image when available, otherwise the original upload."""
        return self.result_image or self.original_image
