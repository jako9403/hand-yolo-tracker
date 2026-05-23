# Public Datasets for Hand Detection & Finger Tracking

Below are curated, openly-available datasets suitable for training
and evaluating the hand-yolo-tracker project.  **No images are
committed to this repo** — the helper scripts download/convert them
into the local `datasets/` folder which is git-ignored.

---

## Hand Detection (bounding boxes)

### 1. EgoHands (Roboflow / generic version)
- **Images**: ~4 800 (first-person, 4 activities)
- **Class**: `hand` (single class version)
- **Format**: YOLO-ready exports on Roboflow
- **License**: CC BY 4.0
- **URL**: https://universe.roboflow.com/brad-dwyer/egohands-public
- **Download**: Use Roboflow export → YOLOv8 format, or the
  `download_egohands.py` helper.

### 2. HaGRID (v2) — Hand Gesture Recognition Image Dataset
- **Images**: 1 086 158 FullHD (33 gesture classes + no_gesture)
- **Annotations**: bounding boxes around hands
- **License**: CC BY-SA 4.0 variant
- **URL**: https://github.com/hukenovs/hagrid
- **Notes**: Very large (1.5 TB total). For hand detection only you
  can use a small subset exported to YOLO format.

### 3. Oxford Hands → YOLO converter
- **Images**: ~13 050 hand instances from mixed sources
- **URL (converter)**: https://github.com/SignusRobotics/oxford-hands-to-yolo
- **License**: see original VGG terms

---

## Hand / Finger Keypoints

### 4. COCO-WholeBody — Hand subset
- **Images**: COCO 2017 images (~200 K)
- **Hand keypoints**: 21 per hand (42 total for left+right)
- **URL**: https://github.com/jin-s13/COCO-WholeBody
- **License**: CC BY 4.0 (annotations)

### 5. FreiHAND
- **Images**: 32 560 training + 3 960 eval (224×224)
- **Annotations**: 21 3D keypoints + MANO shape
- **URL**: https://lmb.informatik.uni-freiburg.de/resources/datasets/FreihandDataset.en.html
- **License**: research only

### 6. OneHand10K
- **Images**: 11 703 (in-the-wild)
- **Annotations**: 21 2D hand keypoints
- **URL**: (via MMPose docs)
- **License**: research

---

## Gesture / Trajectory / Tracing

### 7. IPN Hand (video)
- **Clips**: 50 videos, 13 gesture classes (640×480 @ 30 fps)
- **URL**: https://gibranbenitez.github.io/IPN_Hand/
- **License**: CC BY 4.0

### 8. SFINGE3D — Finger Trajectory Sequences
- **Sequences**: 13 gestures × 36 instances
- **Data**: 3D finger joint positions at 20 fps
- **URL**: https://github.com/SFINGE3D/DatasetV1
- **License**: research (cite paper)

---

## Quick-start

```
python datasets/download_egohands.py      # smallest, fast start
python datasets/prepare_yolo_dataset.py   # arrange into YOLO layout
```

See `datasets/hand_detect.yaml` for the ready-made YOLO config.
