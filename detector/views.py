"""Views for uploading images, viewing results, and browsing history."""

from __future__ import annotations

import json
import logging
import uuid
from pathlib import Path

import cv2
from django.conf import settings
from django.contrib import messages
from django.core.paginator import Paginator
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_http_methods
from PIL import Image, UnidentifiedImageError

from .models import DetectionHistory
from .utils import ModelNotAvailableError, run_detection

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

# Tailwind classes used for the colour-coded class badges on the result page.
CLASS_BADGE_CLASSES = {
    "Plastic-Bottle": "bg-blue-100 text-blue-800 ring-blue-600/20",
    "Plastic-Cup": "bg-green-100 text-green-800 ring-green-600/20",
    "Plastic-Packet": "bg-orange-100 text-orange-800 ring-orange-600/20",
    "Plastic-Straw": "bg-purple-100 text-purple-800 ring-purple-600/20",
    "Polythene": "bg-gray-100 text-gray-800 ring-gray-600/20",
}
DEFAULT_BADGE_CLASS = "bg-emerald-100 text-emerald-800 ring-emerald-600/20"


class InvalidUploadError(ValueError):
    """Raised when an uploaded file is not an acceptable image."""


def _validate_image_upload(upload) -> None:
    """Validate extension, size and actual image contents.

    The extension check is a fast rejection; Pillow's ``verify()`` is the real
    gate because content types and filenames can both be spoofed.
    """
    suffix = Path(upload.name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise InvalidUploadError("Only JPG, JPEG, and PNG images are supported.")

    if upload.size > MAX_UPLOAD_BYTES:
        raise InvalidUploadError(
            "The image is larger than 10 MB. Please upload a smaller file."
        )

    try:
        with Image.open(upload, formats=["JPEG", "PNG"]) as image:
            width, height = image.size
            image.verify()
    except (
        UnidentifiedImageError,
        Image.DecompressionBombError,
        OSError,
        ValueError,
    ) as exc:
        raise InvalidUploadError(
            "The uploaded file is not a valid image. Please choose a JPG or PNG file."
        ) from exc
    finally:
        # verify() consumes the stream; rewind so Django can save it later.
        upload.seek(0)

    megapixel_limit = settings.DETECTOR_MAX_IMAGE_MEGAPIXELS
    if megapixel_limit and width * height > megapixel_limit * 1_000_000:
        raise InvalidUploadError(
            f"This demo supports images up to {megapixel_limit} megapixels. "
            "Try a smaller image, such as 1600 × 1200 pixels."
        )


def _save_annotated_image(annotated_bgr) -> str:
    """Write a BGR NumPy array to MEDIA_ROOT/results and return its name."""
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    result_image = Image.fromarray(annotated_rgb)

    filename = f"{uuid.uuid4().hex}.jpg"
    relative_path = Path("results") / filename
    absolute_path = Path(settings.MEDIA_ROOT) / relative_path
    absolute_path.parent.mkdir(parents=True, exist_ok=True)
    result_image.save(absolute_path, format="JPEG", quality=92, optimize=True)

    # Store a POSIX-style relative name, which is what FileField expects.
    return relative_path.as_posix()


def _discard_failed_record(record: DetectionHistory) -> None:
    """Remove a record and its uploaded file after a failed detection run."""
    stored_name = record.original_image.name if record.original_image else ""
    record.delete()
    if stored_name:
        try:
            (Path(settings.MEDIA_ROOT) / stored_name).unlink(missing_ok=True)
        except OSError:
            logger.warning("Could not remove orphaned upload %s", stored_name)


@require_http_methods(["GET", "POST"])
def index(request):
    """Show the upload form, or process an uploaded image (POST)."""
    if request.method == "POST":
        upload = request.FILES.get("image")
        if upload is None:
            messages.error(request, "Please choose an image to upload.")
            return redirect("detector:index")

        try:
            _validate_image_upload(upload)
        except InvalidUploadError as exc:
            messages.error(request, str(exc))
            return redirect("detector:index")

        record = DetectionHistory.objects.create(original_image=upload)

        try:
            annotated_bgr, detections = run_detection(record.original_image.path)
            result_name = _save_annotated_image(annotated_bgr)
            record.result_image.name = result_name
            record.detections_json = json.dumps(detections)
            record.save(update_fields=["result_image", "detections_json"])
        except ModelNotAvailableError:
            logger.exception("Detection model weights are missing")
            _discard_failed_record(record)
            messages.error(
                request,
                "The detection model is not available yet. "
                "Check the model setup in the project README, then try again.",
            )
            return redirect("detector:index")
        except Exception:
            logger.exception("Detection failed for record %s", record.pk)
            _discard_failed_record(record)
            messages.error(
                request,
                "Something went wrong while processing the image. Please try "
                "another image.",
            )
            return redirect("detector:index")

        count = len(detections)
        if count:
            messages.success(
                request,
                f"Detection complete: {count} plastic "
                f"item{'s' if count != 1 else ''} found.",
            )
        else:
            messages.info(request, "No plastic waste was detected in this image.")

        return redirect("detector:result", pk=record.pk)

    return render(
        request,
        "detector/index.html",
        {"max_image_megapixels": settings.DETECTOR_MAX_IMAGE_MEGAPIXELS},
    )


@require_http_methods(["GET"])
def result(request, pk):
    """Show the annotated image and a summary of one detection run."""
    record = get_object_or_404(DetectionHistory, pk=pk)

    detections = []
    for item in record.detections:
        try:
            confidence = float(item.get("confidence", 0.0))
            bbox = [float(value) for value in item.get("bbox", [])]
        except (TypeError, ValueError):
            # Skip malformed rows rather than failing the whole page.
            continue

        class_name = str(item.get("class_name", "Unknown"))
        bbox_display = ", ".join(f"{value:.1f}" for value in bbox)
        detections.append(
            {
                "class_name": class_name,
                "confidence": confidence,
                "confidence_pct": f"{confidence * 100:.1f}",
                "bbox": bbox,
                "bbox_display": f"[{bbox_display}]",
                "badge_class": CLASS_BADGE_CLASSES.get(class_name, DEFAULT_BADGE_CLASS),
            }
        )

    context = {
        "record": record,
        "detections": detections,
        "detection_count": len(detections),
    }
    return render(request, "detector/result.html", context)


@require_http_methods(["GET"])
def history(request):
    """List past detections, newest first, with pagination."""
    queryset = DetectionHistory.objects.all()
    paginator = Paginator(queryset, 12)
    page_obj = paginator.get_page(request.GET.get("page"))
    return render(
        request,
        "detector/history.html",
        {"page_obj": page_obj, "total_count": paginator.count},
    )
