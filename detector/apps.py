"""Configuration for the detector app."""

from django.apps import AppConfig


class DetectorConfig(AppConfig):
    """App config for plastic waste detection."""

    default_auto_field = "django.db.models.BigAutoField"
    name = "detector"
    verbose_name = "Plastic Waste Detector"
