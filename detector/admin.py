"""Admin registration for detection history."""

from django.contrib import admin

from .models import DetectionHistory


@admin.register(DetectionHistory)
class DetectionHistoryAdmin(admin.ModelAdmin):
    """Read-only-friendly admin listing for past detection runs."""

    list_display = ("id", "created_at", "detection_count")
    list_filter = ("created_at",)
    search_fields = ("detections_json",)
    readonly_fields = ("created_at", "detections_json")
    date_hierarchy = "created_at"
    ordering = ("-created_at",)

    @admin.display(description="Detections")
    def detection_count(self, obj):
        """Show how many objects were found for this upload."""
        return obj.detection_count
