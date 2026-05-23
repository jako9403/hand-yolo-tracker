# Models

Put your hand-trained YOLO model here:

```text
models\hand-yolo.pt
```

The app will use that model by default.

If this file is missing, `src\main.py` falls back to `yolov8n.pt` so you can test the webcam loop, but that generic model usually does not detect hands specifically.

Model files are ignored by git by default because they can be large.
