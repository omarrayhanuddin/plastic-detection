# DESIGN.md — PlasticVision

Design notes and viva preparation for the Plastic Waste Detection system
(YOLOv8 + Django).

---

## 1. Problem statement

Plastic waste is difficult to monitor at scale. Manual inspection of photos or
camera feeds is slow, inconsistent, and does not produce structured records.
PlasticVision automates the first step: given a single image, locate plastic
items, classify them into five waste categories, and present a reproducible,
saved report.

Goals:

1. Detect multiple plastic objects in one image with bounding boxes.
2. Classify each object into one of five categories.
3. Show confidence scores and coordinates so results are auditable.
4. Keep a persistent history of runs.
5. Run on ordinary CPU hardware without a cloud service.

Non-goals for this version: video streams, instance segmentation, user
accounts, and production-scale multi-tenant deployment.

---

## 2. Dataset — PlasticVision-BD

| Property | Value |
| --- | --- |
| Source | Mendeley Data, DOI 10.17632/wsxmhf8sgv.2 |
| Images | 6,356 source images; 15,104 augmented images in the v2 Roboflow export |
| Bounding boxes | 7,918 source annotations; 18,862 in the v2 export |
| Classes | 5 |
| Annotation format | YOLO (one `.txt` per image, normalized `class x y w h`) |
| Splits (v2) | 13,206 train / 1,269 valid / 629 test images |

### The five classes

| ID | Class | Why it is included |
| --- | --- | --- |
| 0 | Plastic-Bottle | The most common beverage container in urban waste; rigid and visually distinct. |
| 1 | Plastic-Cup | Very common at tea stalls, events, and food courts; often found in mixed litter. |
| 2 | Plastic-Packet | Sachets and snack wrappers are ubiquitous and a major source of film waste. |
| 3 | Plastic-Straw | Small, thin items that are hard to detect and useful for testing model limits. |
| 4 | Polythene | Carry bags and low-density film; a major contributor to urban drainage blockage. |

These categories reflect the plastic waste streams commonly seen in
Bangladeshi urban environments, which is the dataset's context. They also give
a useful spread: rigid objects (bottles, cups), flat flexible items (packets,
polythene), and thin small objects (straws). This variety tests both
localisation and classification.

---

## 3. Why YOLOv8 Nano?

**YOLO (You Only Look Once)** is a single-stage object detector: one network
pass predicts class probabilities and bounding boxes. Unlike two-stage
detectors (for example Faster R-CNN), it does not need a separate region
proposal step, so inference is fast and the architecture is simpler to deploy.

**YOLOv8** adds an anchor-free, decoupled detection head and a modern
backbone/neck. It is well supported by Ultralytics, has an active ecosystem, and
fine-tunes cleanly from COCO-pretrained weights.

**Nano (`yolov8n`)** is the smallest variant:

- Roughly 3 million parameters and a low computational cost at 640×640,
  suitable for CPU inference in a web demo.
- Fast enough for interactive uploads; larger variants (`s`, `m`, `l`, `x`)
  improve accuracy but need much more compute.
- Easier to train on a single consumer GPU or a CPU for a smoke test.
- Good baseline for a proof-of-concept; the architecture can be upgraded by
  changing the weights filename in `training/train.py` if accuracy is
  insufficient.

The accuracy/speed trade-off is deliberate: a slightly lower mAP is acceptable
in exchange for a demo that responds quickly without dedicated hardware.

---

## 4. Training design

### Transfer learning

Training starts from `yolov8n.pt`, pretrained on COCO. The backbone already
knows generic visual features (edges, textures, object parts), so the model
needs fewer epochs and less data than training from scratch. The detection head
is adapted to the five plastic classes.

### Pipeline (`training/train.py`)

1. **Dataset guard** — verify `training/datasets/` exists and contains images;
   otherwise print the Mendeley URL and exit.
2. **Config validation** — load `training/data.yaml`, normalise `names` (list or
   mapping), and require exactly the five expected class names. Also check that
   the `train`/`val` paths exist.
3. **Resolved config** — Ultralytics resolves a relative `path` against its own
   datasets directory and requires a YAML file rather than a dict, so the
   script writes `training/runs/data_resolved.yaml` with the absolute
   `training/datasets/` path and passes that to both training and validation.
   This avoids a common "dataset not found" failure and keeps the checked-in
   config portable with no hardcoded machine path.
4. **Device selection** — `torch.cuda.is_available()` chooses GPU (`"0"`)
   otherwise CPU. Batch size and epochs are CLI-overridable.
5. **Fine-tune** — 640×640 input, standard Ultralytics augmentation, early
   stopping, and plots written to `training/runs/plastic_v1/`. The default
   `workers=0` and `batch=8` keep system-RAM use low on Windows; users with
   spare memory can raise both. Interrupted runs can be continued with
   `--resume` from `last.pt`.
6. **Validate best checkpoint** — the best weights are reloaded explicitly and
   `model.val()` reports overall and per-class mAP@0.50, mAP@0.50:0.95,
   precision, and recall.
7. **Deploy weights** — copy `best.pt` to `detector/weights/best.pt`, the only
   path the web app reads.

### Metrics explained

- **Precision** = true positives / (true positives + false positives). High
  precision means few false alarms.
- **Recall** = true positives / (true positives + false negatives). High recall
  means few missed objects.
- **mAP@0.50** — mean average precision with an IoU threshold of 0.50; a
  detection counts as correct if it overlaps the ground truth by at least 50%.
- **mAP@0.50:0.95** — averaged over IoU thresholds from 0.50 to 0.95 in steps
  of 0.05; stricter and more informative about box quality.

Per-class numbers matter because class frequencies are imbalanced: a high
overall mAP can hide a weak class such as straws. The script prints both.

---

## 5. Inference design (`detector/utils.py`)

### Singleton model loading

Loading YOLO weights is expensive: it reads a checkpoint from disk, builds the
network, and initialises PyTorch. Doing that per request would add seconds to
every upload and waste memory.

`get_model()` uses a module-level cache with double-checked locking:

```text
if cache is empty:
    acquire model lock
        if still empty:
            load YOLO(best.pt)
    release lock
return cache
```

- **Lazy** — the model loads on the first detection request, so the server can
  start and render pages even when weights are absent.
- **Thread-safe** — two simultaneous first requests cannot load two models.
- **Fast** — subsequent requests reuse the in-memory network.

A second lock serialises `model.predict()` calls. Django's development server
is threaded, and a single Ultralytics model is not guaranteed to be safe under
concurrent inference. Serialising inference prevents race conditions and
unpredictable GPU/CPU memory use at the cost of queuing requests; for higher
throughput, run one process per GPU/worker or move inference to a task queue.

Each worker process in a production WSGI server has its own cache. That is fine
(functional, just more memory), but it is the reason weights should be loaded
per worker, not assumed to be shared.

### Output contract

`run_detection(image_path, conf_threshold=0.4)` returns:

1. `annotated_image` — a BGR NumPy array produced by `Results.plot()`.
2. `detections` — a list of dictionaries:
   ```python
   {"class_name": "Plastic-Bottle", "confidence": 0.87, "bbox": [x1, y1, x2, y2]}
   ```
   All values are plain Python types, so the list can be serialised directly to
   JSON and stored in SQLite.

The BGR-to-RGB conversion happens in the view, immediately before Pillow writes
a JPEG. The annotated array is never saved to the DB; only the file path is.

Zero detections is normal: the list is empty and the annotated image is still
returned (the original with no boxes). The template shows a dedicated empty
state.

---

## 6. Confidence threshold

`DEFAULT_CONFIDENCE = 0.4`.

The threshold is a precision/recall dial:

- **Lower (0.25)** — more boxes survive, catching dim or partially occluded
  items, but labels may include shadows, patterns, or background clutter.
- **Higher (0.6)** — only strong detections remain, reducing false positives but
  missing small or unusual items.
- **0.4** — a practical middle ground for a demo; the dataset contains small
  straws and crumpled packets where an aggressive threshold would hurt recall.

A single global threshold is simpler than per-class thresholds. In a production
system, thresholds would be tuned per class using the precision-recall curves
(e.g. lower for straws to raise recall, higher for polythene to suppress
background false positives). The function signature already accepts a custom
value, so per-class tuning can be added without changing the model layer.

Non-maximum suppression (NMS) is handled by Ultralytics with its default IoU
threshold; overlapping boxes for the same object are removed.

---

## 7. Django application design

### Data model

`DetectionHistory`:

| Field | Purpose |
| --- | --- |
| `original_image` | Uploaded file, stored under `media/uploads/`. |
| `result_image` | Annotated JPEG, stored under `media/results/`, nullable. |
| `detections_json` | Serialised list of detections; a document store per run. |
| `created_at` | Automatic timestamp; ordering is newest-first. |

A JSON column was chosen over a `Detection` child table because the data is
read as a whole report, rows are never queried individually, and a single text
field keeps the schema simple for a demo. The trade-off is that per-class SQL
aggregation would require parsing JSON (or a migration) later; a production
analytics system would normalise it.

### Request flow

```text
GET  /              -> upload form (index)
POST /              -> validate file
                       save original image
                       run YOLO
                       convert BGR -> RGB
                       save annotated JPEG
                       persist JSON + record
                       redirect -> result page
GET  /result/<id>/  -> annotated image + summary table
GET  /history/      -> paginated cards, newest first
```

The POST/Redirect/GET pattern prevents duplicate submissions and keeps messages
correct on refresh.

### Validation layers

1. **Browser** — `accept` attribute, file extension and size checks, live
   preview. This is convenience only and is never trusted.
2. **View** — extension allow-list, 10 MB size limit, and Pillow `verify()` to
   prove the bytes are a real image. A text file renamed to `.jpg` is rejected.
3. **Settings** — `DATA_UPLOAD_MAX_MEMORY_SIZE` provides a second limit at the
   request layer.
4. **Failure handling** — a detection error deletes the just-created record and
   its orphaned upload so failed runs do not pollute history. The exception is
   logged with a traceback; the user sees a friendly message.

The original upload is saved before inference so YOLO can read it from disk and
the file is preserved if processing succeeds. Result filenames are random UUIDs
to avoid collisions; Django's storage handles duplicate original names.

### URL design

Django 5.x `path()` with a typed `<int:pk>` converter. Routes are namespaced
(`detector:index`, `detector:result`, `detector:history`) so templates never
hardcode URLs. No deprecated `url()` calls.

### Templates and styling

- One `base.html` with navbar, flash messages, and footer attribution.
- Tailwind via CDN keeps the build step zero: convenient for a student project
  and easy to run anywhere. The trade-off is a runtime dependency and a larger
  download; production would compile Tailwind and remove the CDN.
- Server-side rendering keeps the UI accessible and simple; only the upload
  preview and loading state use JavaScript.
- Colour-coded class badges match the specification: bottle blue, cup green,
  packet orange, straw purple, polythene gray.
- The result page stacks on mobile and becomes two columns on large screens.
- Empty states are explicit rather than showing a blank table.

### Model notes and error states

If `best.pt` is missing, `get_model()` raises `ModelNotAvailableError` with the
expected path and training instructions. The view converts it into a friendly
flash message. The server still starts; only detection is blocked. This is
better than crashing at import time and makes first-run setup friendlier.

### Admin

`DetectionHistory` is registered with a detection count column, date hierarchy,
and read-only JSON, so the stored data can be inspected without uploading
through the UI.

---

## 8. Security and production considerations

Implemented:

- CSRF protection on the upload form (Django middleware + `{% csrf_token %}`).
- File extension, size, and content verification.
- ORM-based queries (no raw SQL) and autoescaping templates (no stored XSS).
- Randomised result filenames.
- Configurable secret key, debug flag, and allowed hosts via environment.
- Media served by Django only in `DEBUG`; production should serve it via
  Nginx/object storage.
- No secrets or weights committed; `.gitignore` covers media, datasets, and
  `*.pt`.

Limitations to address before public deployment:

- Upload and history pages are public; add authentication/ownership if images
  are sensitive.
- SQLite is not suited to concurrent production traffic; move to PostgreSQL.
- Synchronous inference blocks a worker; use a queue (Celery/RQ) or a separate
  inference service for scale.
- Add rate limiting to prevent abuse of expensive inference.
- Serve static files with WhiteNoise or a CDN; compile Tailwind.
- Add object storage and retention policies for media.
- Add upload malware scanning if the app accepts files from untrusted users.

---

## 9. Library versions and upgrade policy

The project deliberately leaves `requirements.txt` unpinned. On the user's
machine, pip resolves the latest stable Django, Ultralytics, PyTorch,
torchvision, OpenCV, Pillow, NumPy, and PyYAML. This avoids stale pins that
break on new Python versions and follows the brief's instruction not to copy
old tutorials.

The code is written against:

- **Django 5.x** — `path()`, `re_path()`, `BASE_DIR` as `pathlib.Path`,
  `static()` helper, current ORM and templates. No `url()`.
- **Ultralytics 8.x** — `YOLO`, `model.train`, `model.val`, `model.predict`,
  `Results.plot`, `metrics.box`; no legacy flags.
- **PyTorch 2.x** — `torch.cuda.is_available()`, tensor `.detach().cpu().numpy()`.

Safe upgrade procedure:

```bash
pip install --upgrade -r requirements.txt
python manage.py test detector
python training/train.py --epochs 1   # optional compatibility smoke test
```

If a new release renames an argument, check its release notes and update
`train.py`/`utils.py`; the web layer and data contract stay stable. Retraining
may be required if a new Ultralytics version cannot load an older checkpoint.
Record the exact versions used for a report with `pip freeze > versions.txt`.

---

## 10. Evaluation and testing

The project includes view-level tests (`detector/tests.py`) with inference
mocked, so they run in seconds without Torch:

- upload page renders;
- non-image and spoofed-image uploads are rejected;
- successful detection creates a record, writes a result image, persists JSON,
  and renders the summary;
- zero detections renders the empty state;
- missing weights cleans up the record and shows a friendly error;
- history lists existing records.

Model quality is measured separately by `train.py` on the validation split
(mAP@0.50, mAP@0.50:0.95, precision, recall per class). The final report should
include those numbers, a confusion matrix, and sample annotated images.

Manual verification covers upload, invalid input, "Detect Another Image",
history navigation, and the empty state. See the README checklist.

---

## 11. Limitations and future work

- **Small objects** — straws and distant items are hard at 640×640; tiling or a
  larger input size could help.
- **Occlusion and clutter** — overlapping waste and busy backgrounds reduce
  accuracy.
- **Domain shift** — the model is trained on PlasticVision-BD; performance on
  other cities, cameras, or lighting will drop without fine-tuning.
- **Single image only** — no video, live camera, or batch upload.
- **No instance segmentation** — boxes do not give item area, which matters for
  quantifying waste.
- **Class imbalance** — per-class metrics should guide augmentation or
  reweighting.
- **No user accounts** — history is global to the deployment.

Possible extensions:

1. Batch upload and ZIP processing with a progress view.
2. Video/webcam inference using Ultralytics streaming mode.
3. Counts and estimated area per class, exported to CSV.
4. Active learning: flag low-confidence images for manual review.
5. Authentication and per-user history; PostgreSQL + S3 storage.
6. A REST API (Django REST Framework) for mobile or edge clients.
7. Model comparison: YOLOv8s/m, RT-DETR, or a newer YOLO release.
8. Quantisation/ONNX export for faster CPU inference.
9. Grad-CAM/SHAP-style explainability overlays for reports.

---

## 12. Viva questions and short answers

**Why YOLO instead of a classifier?**
A classifier only labels a cropped object; YOLO finds where each object is and
labels it in one pass, producing the bounding boxes the app needs.

**Why YOLOv8 Nano?**
It is the smallest YOLOv8 variant — fast enough for CPU demos, easy to
fine-tune from COCO weights, and accurate enough for a proof of concept.

**Why fine-tune instead of training from scratch?**
Transfer learning reuses generic features, converges faster, and needs less
data and compute. COCO pretraining gives a strong starting point.

**What is a bounding box?**
A rectangle around a detected object, stored as `[x1, y1, x2, y2]` pixel
coordinates in this app. Training labels use normalised `[x_center, y_center,
width, height]`; Ultralytics converts between formats.

**What do confidence and mAP mean?**
Confidence is the model's estimated probability that a box contains the
predicted class. mAP averages precision over recall across classes and IoU
thresholds; higher is better.

**Why mAP@0.50 and mAP@0.50:0.95?**
The first is lenient (50% overlap counts as correct) and useful for comparison;
the second is stricter and reflects precise localisation.

**Why cache the model?**
Loading weights is slow and memory-heavy. A singleton loads once per process,
so requests are fast and memory is stable.

**Why is inference locked?**
Django's dev server is threaded and one model instance is not guaranteed to be
thread-safe. Serialising calls avoids races and memory spikes.

**Why store detections as JSON?**
The summary is read as one document. JSON avoids a join-heavy child table for a
demo. The trade-off is weaker SQL analytics.

**What happens if the model file is missing?**
`get_model()` raises a specific error; the view deletes the incomplete record,
shows a friendly message, and the app keeps running. Users are told how to train
or install weights.

**How do you prevent bad uploads?**
Extension allow-list, 10 MB limit, and Pillow `verify()` on the actual bytes.
Client-side checks are only for convenience.

**Why Django?**
It provides ORM, migrations, admin, CSRF protection, templating, and a clear
URL/view structure with very little boilerplate — a good fit for a
database-backed demo.

**How would you scale it?**
Use PostgreSQL, a production WSGI server, object storage, and an asynchronous
queue or dedicated inference service; compile Tailwind; add authentication and
rate limits; consider ONNX/GPU batching.

**What are the biggest failure modes?**
Small or occluded objects, domain shift to new environments, class imbalance,
and confidence-threshold tuning. Evaluation per class and representative test
images are essential.

---

## 13. File map

| File | Responsibility |
| --- | --- |
| `training/train.py` | Dataset/config validation, fine-tuning, validation, weight export. |
| `training/data.yaml` | Five classes and YOLO split paths. |
| `detector/utils.py` | Thread-safe model singleton and `run_detection`. |
| `detector/models.py` | `DetectionHistory` schema and JSON helpers. |
| `detector/views.py` | Upload validation, inference orchestration, result/history pages. |
| `detector/urls.py` | Namespaced Django 5 routes. |
| `detector/admin.py` | Admin inspection of runs. |
| `detector/tests.py` | View smoke tests with mocked inference. |
| `detector/templates/` | Base, upload, result, and history UI. |
| `static/css/style.css` | Drag state, motion, scrollbar, focus tweaks. |
| `plastic_detector/settings.py` | Paths, apps, media/static, upload limits, DB. |
| `plastic_detector/urls.py` | Admin, app include, development media serving. |
