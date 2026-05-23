# hand-yolo-tracker

A Python desktop app for real-time hand detection and tracking using YOLO and
OpenCV.  Includes a **GUI dashboard** for training custom models on different
objects/scenarios, running live webcam inference, and recording annotated
video files.

---

## Project Structure

```
hand-yolo-tracker/
├── dashboard.bat           # Double-click to open the GUI dashboard
├── run.bat                 # Run the CLI webcam tracker
├── install.bat             # First-time venv + dependency setup
├── add-packages.bat        # Add a pip package to the venv
├── update-requirements.bat # Refresh requirements.txt from venv
├── requirements.txt        # Python dependencies
├── run-commands.txt        # Copy-paste command reference
│
├── src/
│   ├── main.py             # CLI webcam tracker (YOLO / MediaPipe)
│   └── dashboard.py        # Tkinter GUI dashboard
│
├── datasets/
│   ├── DATASETS.md         # Curated list of public hand/finger datasets
│   ├── hand_detect.yaml    # YOLO dataset config – hand detection (1 class)
│   ├── finger_detect.yaml  # YOLO dataset config – finger detection (5 classes)
│   ├── download_egohands.py    # Download EgoHands via Roboflow
│   └── prepare_yolo_dataset.py # Validate / auto-split dataset folders
│
├── models/                 # Place trained .pt model files here
├── captures/               # Screenshots and recorded videos
├── runs/                   # Ultralytics training output (auto-created)
└── docs/                   # Reference notes
```

---

## Quick Start

### 1. Install

```powershell
.\install.bat
```

This creates a `.venv`, installs `opencv-python`, `ultralytics`, `numpy`,
and `mediapipe`.

### 2. Run the webcam tracker

```powershell
.\run.bat
```

If no custom hand model is found at `models\hand-yolo.pt`, the app
automatically falls back to **YOLO-World** with a `"hand"` prompt.

### 3. Open the dashboard

```powershell
.\dashboard.bat
```

The dashboard GUI opens with three tabs: **Train**, **Live / Record**, and
**Video File** (see below).

---

## Dashboard

Launch with `dashboard.bat` (double-click or run from terminal).

### Train tab

- Pick a **scenario**: Hand Detection, Finger Detection, or Custom Object.
- Choose a **model size**: YOLOv8 Nano → Large, or YOLO11 Nano → Medium.
- Set **epochs**, **batch size**, **image size**, and a **run name**.
- See a live **command preview** before launching.
- Click **Start Training** — training runs in the background.
- Results are saved to `runs\detect\<run-name>\`.

### Live / Record tab

- Select an inference model (YOLO-World or browse for a trained `.pt`).
- Pick the **camera index** and **confidence threshold**.
- **Start Live** opens a webcam window with real-time detection.
- **Record Video** saves the annotated feed to `captures\recording-<timestamp>.mp4`.
- **Screenshot** grabs a single frame to `captures\`.

### Video File tab

- Browse for an **input video** and a **model file**.
- Click **Process Video** to run detection on every frame.
- Output is saved as `captures\<input-name>-detected.mp4`.

---

## CLI Usage

All commands assume you are in the project root folder.

### Detection modes

```powershell
# Auto mode (uses hand-yolo.pt if found, else YOLO-World)
.\run.bat

# Force YOLO-World with custom prompts
.\run.bat --mode world --world-classes "hand,human hand,palm"

# MediaPipe hand landmarks (no YOLO needed)
.\run.bat --mode mediapipe

# Custom trained model
.\run.bat --mode yolo --model models\hand-yolo.pt
```

### Recording and video processing

```powershell
# Record webcam session to MP4
.\run.bat --record captures\my-session.mp4

# Process an existing video file
.\run.bat --source my-video.mp4
# Output: captures\my-video-detected.mp4
```

### Keyboard controls (live window)

- **q** / **Esc** — quit
- **1–4** — switch camera index
- **s** — save screenshot to `captures\`

---

## Training a Custom Model

### 1. Get a dataset

The easiest starting point is the EgoHands dataset (\~4,800 images, CC BY 4.0):

```powershell
python datasets\download_egohands.py --api-key YOUR_ROBOFLOW_KEY
```

Or place your own images + YOLO-format labels in `datasets\hand_yolo\`
(see `datasets\DATASETS.md` for more public datasets).

### 2. Verify the dataset layout

```powershell
python datasets\prepare_yolo_dataset.py
```

Expected folder structure:

```
datasets\hand_yolo\
├── images\train\   images\val\
└── labels\train\   labels\val\
```

### 3. Train

Use the dashboard **Train** tab, or copy a command from `run-commands.txt`:

```powershell
yolo detect train model=yolov8n.pt data=datasets\hand_detect.yaml epochs=50 imgsz=640 batch=16 name=hand-yolov8n
```

Available model sizes: `yolov8n`, `yolov8s`, `yolov8m`, `yolov8l`,
`yolo11n`, `yolo11s`, `yolo11m`.

### 4. Use the trained model

```powershell
copy runs\detect\hand-yolov8n\weights\best.pt models\hand-yolo.pt
.\run.bat
```

### 5. Export for deployment (optional)

```powershell
yolo export model=models\hand-yolo.pt format=onnx imgsz=640
```

Supported formats: `onnx`, `engine` (TensorRT), `tflite`.

---

## Scenarios

| Scenario | Dataset YAML | Classes | Notes |
|---|---|---|---|
| Hand Detection | `datasets\hand_detect.yaml` | `hand` | Best for general hand bounding boxes |
| Finger Detection | `datasets\finger_detect.yaml` | `thumb, index, middle, ring, pinky` | Needs keypoint-derived labels |
| Custom Object | Your own `.yaml` | Anything | Use the dashboard "Custom Object" scenario |

See `datasets\DATASETS.md` for a curated list of public datasets including
EgoHands, HaGRID, Oxford Hands, COCO-WholeBody, FreiHAND, and more.

---

## Managing Packages

```powershell
# Add a new package
.\add-packages.bat some-package

# Refresh requirements.txt from current venv
.\update-requirements.bat
```

---

## Models

Place `.pt` files in the `models\` folder.  Model files are git-ignored by
default since they can be large.  Use Git LFS if you want to track them.

---

## Tips

- **Nano** models (`yolov8n`, `yolo11n`) train fast and work well for webcam demos.
- Reduce `batch=` if you run out of GPU memory.
- Add `device=cpu` to any `yolo` command to force CPU inference (slower).
- All training results go to `runs\detect\<name>\` with metrics, plots, and weights.
- The full command reference is in `run-commands.txt`.

