# PlasticVision

**Plastic waste detection with a fine-tuned YOLOv8 model and Django.**

Upload an image, the app runs YOLOv8 inference, draws bounding boxes around
plastic waste, and shows a summary table of every detected category with its
confidence score and box coordinates. Every run is saved to a browsable
history.

Dataset: [PlasticVision-BD](https://doi.org/10.17632/wsxmhf8sgv.2) (Mendeley
Data) — the original benchmark describes 6,356 source images and 7,918
bounding boxes; the current v2 archive is a Roboflow export containing 15,104
augmented images (18,862 boxes) across five plastic classes.

---

## Features

- Drag-and-drop image upload with live client-side preview.
- Server-side validation of file type, size, and actual image contents.
- YOLOv8 Nano fine-tuned on five plastic waste classes:
  `Plastic-Bottle`, `Plastic-Cup`, `Plastic-Packet`, `Plastic-Straw`, `Polythene`.
- Annotated result image plus a sortable summary table (class, confidence,
  bounding box).
- Colour-coded class badges and a friendly empty state when nothing is found.
- Persisted detection history with thumbnails, timestamps, and pagination.
- Django admin for inspecting stored runs.
- CPU-first: works without a GPU; CUDA is detected automatically during
  training.
- Process-wide model cache so weights are loaded once, not per request.

## Tech stack

| Layer | Technology |
| --- | --- |
| Web framework | Django 5.x (latest stable when installed) |
| Detection | Ultralytics YOLOv8 (`yolov8n`) |
| Deep learning | PyTorch (latest stable) |
| Image handling | Pillow, OpenCV (headless), NumPy |
| Database | SQLite (development default) |
| Styling | Tailwind CSS via CDN, small custom CSS |

**Verified environment:** Python 3.12, Django 6.1.3, Ultralytics 8.4.225,
PyTorch 2.15.0 (CPU), NumPy 2.5.5, Pillow 13.0.0, and OpenCV 5.1.0 on Windows.
The code uses Django 5.x-compatible APIs, so the Django 5.2 LTS line also works.
Requirements remain unpinned so a fresh install resolves the newest stable
releases.

---

## Prerequisites

- Python **3.11 or newer**.
- pip.
- Optional: an NVIDIA GPU with a recent driver for faster training. Inference
  and the web app run fine on CPU.

## Installation

```bash
cd plastic_detector

python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1
# Windows CMD
.venv\Scripts\activate.bat
# macOS / Linux
source .venv/bin/activate

python -m pip install --upgrade pip
pip install --upgrade -r requirements.txt
```

> **PowerShell activation blocked?** Run
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then activate
> again.

### GPU setup (optional)

PyPI's default PyTorch wheel is CPU-only on Windows. For GPU training, install
the CUDA build that matches your driver **first**, using the selector at
<https://pytorch.org/get-started/locally/>, then install the rest:

```bash
# Example only - replace the index URL with the one from pytorch.org.
pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cuXXX
pip install --upgrade -r requirements.txt
```

Verify GPU detection:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

The training script and the Django app both work without a GPU.

---

## 1. Dataset setup

Download PlasticVision-BD from Mendeley Data:

**<https://data.mendeley.com/public-api/zip/wsxmhf8sgv/download/2>**

Extract it into `training/datasets/`. The current v2 download is a two-layer
archive: extract the outer ZIP, then the inner `plastic waste.zip`, and place
the resulting folder at `training/datasets/PlasticVision-BD/`. The expected
layout is:

```text
training/
├── data.yaml
└── datasets/
    └── PlasticVision-BD/
        ├── train/
        │   ├── images/
        │   └── labels/
        ├── valid/
        │   ├── images/
        │   └── labels/
        ├── test/
        │   ├── images/
        │   └── labels/
        ├── data.yaml            # Roboflow's copy (not used directly)
        ├── metadata.csv
        └── README.roboflow.txt
```

The v2 export contains 15,104 augmented images: 13,206 train, 1,269 valid,
and 629 test images (18,862 boxes total). The original benchmark describes
6,356 source images and 7,918 boxes; the additional copies come from Roboflow
augmentation (rotation and resizing). `training/data.yaml` already points at
the `PlasticVision-BD/` layout.

If your extracted archive uses a different layout (for example
`images/train` instead of `train/images`), edit the `train`, `val`, and `test`
paths in `training/data.yaml` to match. The class names must stay exactly:

```yaml
names:
  0: Plastic-Bottle
  1: Plastic-Cup
  2: Plastic-Packet
  3: Plastic-Straw
  4: Polythene
```

`training/train.py` validates the class list and the split paths before
training, so layout mistakes fail fast with a clear message.

The dataset is **not** committed to Git (`training/datasets/` is ignored).

---

## 2. Train the model

Quick pipeline check (CPU-friendly, but still slow on the full dataset):

```bash
python training/train.py --epochs 3
```

A full fine-tuning run:

```bash
python training/train.py --epochs 50 --batch 8
```

Defaults: **50 epochs, batch 8, 640×640, 0 dataloader workers**. Batch 8 and
workers 0 keep memory use down on Windows. Increase `--batch` to make use of
available GPU memory. Validation uses at most 8 images per batch regardless
of the training batch size. Use `--imgsz 512` for a lower-memory run.

What the script does:

1. Checks that `training/datasets/` exists and contains images, otherwise prints
   the download URL and exits.
2. Loads `training/data.yaml` and validates the five class names.
3. Fine-tunes `yolov8n.pt` using the current Ultralytics API.
4. Uses CUDA when available; otherwise CPU.
5. Runs validation on the best checkpoint and prints **mAP@0.50**,
   **mAP@0.50:0.95**, **precision**, and **recall**, overall and per class.
6. Copies `best.pt` to `detector/weights/best.pt`.

Notes:

- The first run downloads the COCO-pretrained `yolov8n.pt` (~6 MB). To work
  offline, place `yolov8n.pt` in `training/` first.
- Training artefacts go to `training/runs/plastic_v1/`.
- `train.py` writes `training/runs/data_resolved.yaml` with an absolute dataset
  path because Ultralytics resolves a relative `path` against its own datasets
  directory. This keeps the checked-in `training/data.yaml` portable.
- On CPU, use a smaller batch size if you run out of memory. Training the full
  dataset on CPU can take a long time; the 3-epoch command above is only a
  pipeline smoke test.
- **Out of memory?** Keep `--workers 0` (the default), lower `--batch` to 4,
  and/or use `--imgsz 512`. On Windows, also set virtual memory (pagefile) to
  system-managed or at least 16 GB; a tiny pagefile can trigger system commit
  failures even when the GPU has free VRAM.
- If a run is interrupted, continue from the last epoch instead of starting over:

  ```bash
  python training/train.py --resume
  ```

- `detector/weights/best.pt` is ignored by Git. Never commit large weights.

---

## 3. Run the web app

```bash
python manage.py migrate
python manage.py runserver
```

Open **<http://127.0.0.1:8000>**.

Optional admin account:

```bash
python manage.py createsuperuser
```

Then visit <http://127.0.0.1:8000/admin/> to inspect detection records.

> The app starts even if `detector/weights/best.pt` is missing, but uploads
> show a friendly "model is not available" message. Train the model first, or
> copy an existing checkpoint to `detector/weights/best.pt`.
>
> The model is cached per process. If you replace `best.pt`, **restart the
> server** so the new weights are loaded.

---

## Free online demo on Render

[`render.yaml`](render.yaml) configures a single-worker Free web service.
It installs [`requirements-render.txt`](requirements-render.txt) and uses the
exported `detector/weights/best.onnx` for CPU detection. The training dataset
and PyTorch aren't needed by the web service.

**Publish the demo:** Put the contents of this `plastic_detector/` project
folder in a Git provider repository, with `manage.py` and `render.yaml` at the
repository root. Include `detector/weights/best.onnx`, which is the deployable
model. The dataset, `.pt` checkpoints, uploads, and local database are ignored
by Git. In Render, create a **New Blueprint Instance**, connect that repository,
and apply the blueprint. Once it deploys, open the `.onrender.com` address and
try a real upload so you can check detection speed on the free instance.

**Update the model after more training:** Keep training locally. When you're
happy with a new `best.pt`, run these commands from the same project folder:

```bash
python -m pip install onnx onnxruntime
python -m training.export_onnx
```

Install the export packages once in your training environment. The command
checks that the export can run on the CPU before replacing `best.onnx`. To
choose another saved checkpoint, run
`python -m training.export_onnx --checkpoint path/to/best.pt`. Upload a sample
photo to check the new model, then commit and push `detector/weights/best.onnx`
to update the hosted demo on the next deploy. To try it locally, set
`DETECTOR_BACKEND=onnx` in your shell before starting Django. Without that
setting, local Django keeps using `best.pt`.

**Free-tier limits:** Accepts images up to 4 megapixels (for example,
1600 × 1200). The free service sleeps after 15 minutes of inactivity, and
its local uploads and SQLite history are temporary. The model is included
with the deployment, so it is available again after a restart.

## Verification checklist

Run these steps in order:

1. **Training pipeline**
   ```bash
   python training/train.py --epochs 3
   ```
   Confirm the dataset check passes, training starts, validation metrics print,
   and `detector/weights/best.pt` is created.

2. **Database**
   ```bash
   python manage.py migrate
   ```
   Confirm the migration applies without errors.

3. **Server**
   ```bash
   python manage.py runserver
   ```

4. **Open <http://127.0.0.1:8000> and verify:**
   - Uploading a valid JPG/PNG shows the annotated image and a detection table.
   - Uploading a non-image (for example a `.txt` file renamed to `.jpg`, or a
     plain text file) shows a friendly error and no saved record.
   - "Detect Another Image" returns to the upload page.
   - The History page lists past detections newest first and links back to each
     result.

5. **Dependency upgrade** — if you hit an API mismatch after installing newer
   libraries, run:
   ```bash
   pip install --upgrade -r requirements.txt
   ```

Run the automated view tests at any time:

```bash
python manage.py test detector
```

---

## Project structure

```text
plastic_detector/
├── manage.py
├── requirements.txt
├── README.md
├── DESIGN.md
├── .gitignore
├── training/
│   ├── train.py              # fine-tuning + validation + weight copy
│   ├── data.yaml             # 5 classes, YOLO dataset paths
│   └── datasets/             # local dataset (gitignored)
├── detector/
│   ├── __init__.py
│   ├── apps.py
│   ├── models.py             # DetectionHistory
│   ├── views.py              # upload, result, history
│   ├── urls.py               # Django 5.x path() routes
│   ├── utils.py              # cached YOLO loader + run_detection()
│   ├── admin.py
│   ├── tests.py              # view smoke tests (inference mocked)
│   ├── migrations/
│   ├── weights/
│   │   ├── README.md
│   │   └── best.pt           # produced by training (gitignored)
│   └── templates/
│       └── detector/
│           ├── base.html
│           ├── index.html
│           ├── result.html
│           └── history.html
├── media/
│   ├── uploads/              # original uploads (gitignored)
│   └── results/              # annotated images (gitignored)
├── static/
│   └── css/
│       └── style.css
└── plastic_detector/
    ├── settings.py
    ├── urls.py
    ├── wsgi.py
    └── asgi.py
```

---

## Configuration

| Setting | Location | Default |
| --- | --- | --- |
| Confidence threshold | `detector/utils.py` → `DEFAULT_CONFIDENCE` | `0.4` |
| Upload size limit | `detector/views.py` → `MAX_UPLOAD_BYTES` and `settings.py` | 10 MB |
| Allowed formats | `detector/views.py` → `ALLOWED_EXTENSIONS` | `.jpg`, `.jpeg`, `.png` |
| Media paths | `settings.py` → `MEDIA_URL`, `MEDIA_ROOT` | `/media/`, `media/` |
| Time zone | `settings.py` → `TIME_ZONE` | `Asia/Dhaka` |
| Database | `settings.py` → `DATABASES` | SQLite |

Environment variables (all optional for local development):

- `DJANGO_SECRET_KEY` — use a strong value in production.
- `DJANGO_DEBUG` — `0` disables debug mode.
- `DJANGO_ALLOWED_HOSTS` — comma-separated hostnames.
- `DJANGO_LOG_LEVEL` — defaults to `INFO`.

### Confidence threshold

`run_detection(image_path, conf_threshold=0.4)` is defined in
`detector/utils.py`. Lower values (for example `0.25`) find more items but
increase false positives; higher values (for example `0.6`) are stricter. The
web views use the default. Restart the server after changing it.

---

## Troubleshooting

**`No trained model weights found at .../detector/weights/best.pt`**
Train first (`python training/train.py`) or copy a checkpoint named `best.pt`
into `detector/weights/`. Restart the server afterward.

**Training stops with "Dataset not found" or "path does not exist"**
Download the dataset and check the folder layout against `training/data.yaml`.
The exact download link is printed by the script.

**`torch.cuda.is_available()` is `False`**
You installed the CPU wheel or your CUDA/driver version does not match. Install
the correct wheel from <https://pytorch.org/get-started/locally/>.

**Out of memory / MemoryError during training (Windows)**
This is usually **system RAM**, not VRAM. Ultralytics starts several dataloader
worker processes, and each one duplicates batches in memory. Fixes, in order:

1. Keep `--workers 0` (the default in this project).
2. Lower `--batch` (for example `--batch 4`) and/or `--imgsz 512`.
3. Set Windows virtual memory to system-managed, or at least 16 GB, then
   reboot. A 1 GB pagefile can cause commit-limit failures on a 16 GB machine.
4. Close background applications before a long run.

If a run stops, continue from its last checkpoint with
`python training/train.py --resume` instead of starting over.

**Training is extremely slow**
Expected on CPU. Use a GPU, reduce `--epochs`/`--batch`, or train on a subset
for a smoke test. Inference on CPU is still fine for a demo.

**A detection request returns 500**
Check the server console. The view logs the full traceback. Common causes are a
corrupt `best.pt`, missing Ultralytics dependencies, or an image format that
OpenCV cannot decode.

**No objects detected**
The model only knows five plastic classes. Very small, blurry, or occluded
items may fall below the confidence threshold. Try a clearer image or lower
the threshold.

**New weights are not being used**
The model is cached for the lifetime of the process. Restart `runserver`.

**PowerShell says running scripts is disabled**
Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then reactivate the
virtual environment.

---

## Upgrading dependencies

All packages in `requirements.txt` are intentionally unpinned so a fresh
install resolves the newest stable releases. To upgrade an existing
environment:

```bash
pip install --upgrade -r requirements.txt
pip list --outdated
```

Best practice:

1. Upgrade inside the project's virtual environment only.
2. Re-run `python manage.py test detector` and the verification checklist.
3. Check the Ultralytics release notes if training arguments change.
4. Retrain if a new Ultralytics release cannot load the existing checkpoint.

The code targets the current documented APIs as of generation:

- **Django 5.x**: `path()`, `re_path()`, `Path`-based settings, current
  templating and ORM APIs.
- **Ultralytics 8.x**: `YOLO(...)`, `model.train(...)`, `model.val(...)`,
  `model.predict(...)`, `Results.plot()`, and the `metrics.box` metric object.
- **PyTorch 2.x**: `torch.cuda.is_available()` and standard tensor `.cpu()` /
  `.numpy()` conversions.

If a future release renames something, prefer the documented replacement and
run the tests. The app never imports deprecated `url()` or legacy Ultralytics
flags.

---

## Attribution

- Dataset: **PlasticVision-BD**, Mendeley Data,
  DOI [10.17632/wsxmhf8sgv.2](https://doi.org/10.17632/wsxmhf8sgv.2).
- Pretrained detector: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
  (AGPL-3.0).
- The dataset is not redistributed with this repository. Follow the dataset's
  license and cite the DOI in any publication or deployment.
