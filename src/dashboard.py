"""hand-yolo-tracker Dashboard

A GUI for:
  - Picking a detection scenario (hand, finger, custom object)
  - Choosing a YOLO model size
  - Launching training
  - Running live webcam inference
  - Recording annotated video to MP4
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from pathlib import Path

import cv2

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS_DIR = PROJECT_ROOT / "datasets"
MODELS_DIR = PROJECT_ROOT / "models"
RUNS_DIR = PROJECT_ROOT / "runs" / "detect"
CAPTURES_DIR = PROJECT_ROOT / "captures"
VENV_PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"

# Use venv python if available, else system python
PYTHON = str(VENV_PYTHON) if VENV_PYTHON.exists() else sys.executable

# ---------------------------------------------------------------------------
# Scenario presets
# ---------------------------------------------------------------------------
SCENARIOS = {
    "Hand Detection": {
        "dataset_yaml": "datasets/hand_detect.yaml",
        "classes": "hand",
        "description": "Detect hands using bounding boxes (EgoHands dataset).",
    },
    "Finger Detection": {
        "dataset_yaml": "datasets/finger_detect.yaml",
        "classes": "thumb, index, middle, ring, pinky",
        "description": "Detect individual fingertips (5 classes).",
    },
    "Custom Object": {
        "dataset_yaml": "",
        "classes": "(set your own)",
        "description": "Use your own dataset YAML for any object.",
    },
}

MODEL_SIZES = {
    "YOLOv8 Nano  (fastest)":  "yolov8n.pt",
    "YOLOv8 Small":            "yolov8s.pt",
    "YOLOv8 Medium":           "yolov8m.pt",
    "YOLOv8 Large  (slowest)": "yolov8l.pt",
    "YOLO11 Nano  (latest)":   "yolo11n.pt",
    "YOLO11 Small":            "yolo11s.pt",
    "YOLO11 Medium":           "yolo11m.pt",
}

INFERENCE_MODELS = {
    "YOLO-World (hand prompt, no training needed)": "yolov8s-world.pt",
    "Custom trained model...": "browse",
}


# ===================================================================
#  Dashboard App
# ===================================================================
class DashboardApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("hand-yolo-tracker Dashboard")
        self.root.geometry("780x700")
        self.root.resizable(True, True)

        # State
        self.recording = False
        self.video_writer: cv2.VideoWriter | None = None
        self.live_running = False
        self.cap: cv2.VideoCapture | None = None

        self._build_ui()

    # ---------------------------------------------------------------
    #  UI Construction
    # ---------------------------------------------------------------
    def _build_ui(self):
        notebook = ttk.Notebook(self.root)
        notebook.pack(fill="both", expand=True, padx=8, pady=8)

        # Tab 1 – Training
        self.train_frame = ttk.Frame(notebook)
        notebook.add(self.train_frame, text="  Train  ")
        self._build_train_tab()

        # Tab 2 – Live Inference + Record
        self.live_frame = ttk.Frame(notebook)
        notebook.add(self.live_frame, text="  Live / Record  ")
        self._build_live_tab()

        # Tab 3 – Process Video File
        self.video_frame = ttk.Frame(notebook)
        notebook.add(self.video_frame, text="  Video File  ")
        self._build_video_tab()

        # Status bar
        self.status_var = tk.StringVar(value="Ready")
        status_bar = ttk.Label(self.root, textvariable=self.status_var, relief="sunken", anchor="w")
        status_bar.pack(fill="x", side="bottom", padx=4, pady=2)

    # ---- Training Tab ----
    def _build_train_tab(self):
        f = self.train_frame

        # Scenario
        ttk.Label(f, text="Scenario:", font=("Segoe UI", 10, "bold")).grid(row=0, column=0, sticky="w", padx=10, pady=(12, 2))
        self.scenario_var = tk.StringVar(value=list(SCENARIOS.keys())[0])
        scenario_combo = ttk.Combobox(f, textvariable=self.scenario_var, values=list(SCENARIOS.keys()), state="readonly", width=30)
        scenario_combo.grid(row=0, column=1, sticky="w", padx=4, pady=(12, 2))
        scenario_combo.bind("<<ComboboxSelected>>", self._on_scenario_change)

        self.scenario_desc = tk.StringVar(value=SCENARIOS["Hand Detection"]["description"])
        ttk.Label(f, textvariable=self.scenario_desc, foreground="gray").grid(row=1, column=0, columnspan=3, sticky="w", padx=10)

        # Dataset YAML
        ttk.Label(f, text="Dataset YAML:").grid(row=2, column=0, sticky="w", padx=10, pady=(8, 2))
        self.dataset_var = tk.StringVar(value=SCENARIOS["Hand Detection"]["dataset_yaml"])
        self.dataset_entry = ttk.Entry(f, textvariable=self.dataset_var, width=42)
        self.dataset_entry.grid(row=2, column=1, sticky="w", padx=4, pady=(8, 2))
        ttk.Button(f, text="Browse...", command=self._browse_dataset).grid(row=2, column=2, padx=4, pady=(8, 2))

        # Model
        ttk.Label(f, text="Base Model:", font=("Segoe UI", 10, "bold")).grid(row=3, column=0, sticky="w", padx=10, pady=(8, 2))
        self.model_var = tk.StringVar(value=list(MODEL_SIZES.keys())[0])
        ttk.Combobox(f, textvariable=self.model_var, values=list(MODEL_SIZES.keys()), state="readonly", width=30).grid(row=3, column=1, sticky="w", padx=4, pady=(8, 2))

        # Hyperparams
        param_frame = ttk.LabelFrame(f, text="Training Parameters")
        param_frame.grid(row=4, column=0, columnspan=3, sticky="we", padx=10, pady=10)

        ttk.Label(param_frame, text="Epochs:").grid(row=0, column=0, padx=6, pady=4)
        self.epochs_var = tk.IntVar(value=50)
        ttk.Spinbox(param_frame, from_=1, to=500, textvariable=self.epochs_var, width=8).grid(row=0, column=1, padx=4)

        ttk.Label(param_frame, text="Batch:").grid(row=0, column=2, padx=6, pady=4)
        self.batch_var = tk.IntVar(value=16)
        ttk.Spinbox(param_frame, from_=1, to=128, textvariable=self.batch_var, width=8).grid(row=0, column=3, padx=4)

        ttk.Label(param_frame, text="Image Size:").grid(row=0, column=4, padx=6, pady=4)
        self.imgsz_var = tk.IntVar(value=640)
        ttk.Combobox(param_frame, textvariable=self.imgsz_var, values=[320, 416, 640, 1280], width=8).grid(row=0, column=5, padx=4)

        ttk.Label(param_frame, text="Run Name:").grid(row=1, column=0, padx=6, pady=4)
        self.run_name_var = tk.StringVar(value="hand-train")
        ttk.Entry(param_frame, textvariable=self.run_name_var, width=20).grid(row=1, column=1, columnspan=2, sticky="w", padx=4)

        # Command preview
        ttk.Label(f, text="Command Preview:", font=("Segoe UI", 9, "bold")).grid(row=5, column=0, sticky="w", padx=10, pady=(6, 0))
        self.cmd_preview = tk.Text(f, height=3, wrap="word", bg="#1e1e1e", fg="#d4d4d4", font=("Consolas", 9))
        self.cmd_preview.grid(row=6, column=0, columnspan=3, sticky="we", padx=10)
        self._update_cmd_preview()

        for var in (self.scenario_var, self.model_var, self.dataset_var, self.run_name_var):
            var.trace_add("write", lambda *_: self._update_cmd_preview())
        for var in (self.epochs_var, self.batch_var, self.imgsz_var):
            var.trace_add("write", lambda *_: self._update_cmd_preview())

        # Buttons
        btn_frame = ttk.Frame(f)
        btn_frame.grid(row=7, column=0, columnspan=3, pady=12)
        ttk.Button(btn_frame, text="▶  Start Training", command=self._start_training).pack(side="left", padx=8)
        ttk.Button(btn_frame, text="📂  Open Runs Folder", command=self._open_runs).pack(side="left", padx=8)

    # ---- Live / Record Tab ----
    def _build_live_tab(self):
        f = self.live_frame

        ttk.Label(f, text="Inference Model:", font=("Segoe UI", 10, "bold")).grid(row=0, column=0, sticky="w", padx=10, pady=(12, 2))
        self.inf_model_var = tk.StringVar(value=list(INFERENCE_MODELS.keys())[0])
        inf_combo = ttk.Combobox(f, textvariable=self.inf_model_var, values=list(INFERENCE_MODELS.keys()), state="readonly", width=44)
        inf_combo.grid(row=0, column=1, sticky="w", padx=4, pady=(12, 2))

        self.custom_model_var = tk.StringVar()
        ttk.Label(f, text="Model Path:").grid(row=1, column=0, sticky="w", padx=10, pady=2)
        self.custom_model_entry = ttk.Entry(f, textvariable=self.custom_model_var, width=40)
        self.custom_model_entry.grid(row=1, column=1, sticky="w", padx=4, pady=2)
        ttk.Button(f, text="Browse...", command=self._browse_model).grid(row=1, column=2, padx=4, pady=2)

        ttk.Label(f, text="Camera Index:").grid(row=2, column=0, sticky="w", padx=10, pady=2)
        self.cam_var = tk.IntVar(value=0)
        ttk.Spinbox(f, from_=0, to=9, textvariable=self.cam_var, width=6).grid(row=2, column=1, sticky="w", padx=4, pady=2)

        ttk.Label(f, text="Confidence:").grid(row=3, column=0, sticky="w", padx=10, pady=2)
        self.conf_var = tk.DoubleVar(value=0.25)
        ttk.Scale(f, from_=0.05, to=0.95, variable=self.conf_var, orient="horizontal", length=200).grid(row=3, column=1, sticky="w", padx=4, pady=2)

        btn_frame = ttk.Frame(f)
        btn_frame.grid(row=4, column=0, columnspan=3, pady=14)

        self.live_btn = ttk.Button(btn_frame, text="▶  Start Live", command=self._toggle_live)
        self.live_btn.pack(side="left", padx=8)

        self.record_btn = ttk.Button(btn_frame, text="⏺  Record Video", command=self._toggle_record)
        self.record_btn.pack(side="left", padx=8)

        ttk.Button(btn_frame, text="📸  Screenshot", command=self._take_screenshot).pack(side="left", padx=8)

        # Info
        self.live_info = tk.StringVar(value="Press Start Live to begin webcam inference.\nPress Record Video to save annotated output as MP4.")
        ttk.Label(f, textvariable=self.live_info, foreground="gray", wraplength=600, justify="left").grid(
            row=5, column=0, columnspan=3, sticky="w", padx=10, pady=6
        )

    # ---- Video File Tab ----
    def _build_video_tab(self):
        f = self.video_frame

        ttk.Label(f, text="Process an existing video file with a YOLO model\nand save the annotated result as a new MP4.",
                  foreground="gray", wraplength=600, justify="left").grid(row=0, column=0, columnspan=3, sticky="w", padx=10, pady=(12, 6))

        ttk.Label(f, text="Input Video:").grid(row=1, column=0, sticky="w", padx=10, pady=4)
        self.input_video_var = tk.StringVar()
        ttk.Entry(f, textvariable=self.input_video_var, width=46).grid(row=1, column=1, sticky="w", padx=4)
        ttk.Button(f, text="Browse...", command=self._browse_input_video).grid(row=1, column=2, padx=4)

        ttk.Label(f, text="Model (.pt):").grid(row=2, column=0, sticky="w", padx=10, pady=4)
        self.vid_model_var = tk.StringVar()
        ttk.Entry(f, textvariable=self.vid_model_var, width=46).grid(row=2, column=1, sticky="w", padx=4)
        ttk.Button(f, text="Browse...", command=self._browse_vid_model).grid(row=2, column=2, padx=4)

        ttk.Label(f, text="Confidence:").grid(row=3, column=0, sticky="w", padx=10, pady=4)
        self.vid_conf_var = tk.DoubleVar(value=0.30)
        ttk.Scale(f, from_=0.05, to=0.95, variable=self.vid_conf_var, orient="horizontal", length=200).grid(row=3, column=1, sticky="w", padx=4)

        btn = ttk.Frame(f)
        btn.grid(row=4, column=0, columnspan=3, pady=14)
        ttk.Button(btn, text="▶  Process Video", command=self._process_video).pack(side="left", padx=8)
        ttk.Button(btn, text="📂  Open Captures", command=lambda: os.startfile(str(CAPTURES_DIR))).pack(side="left", padx=8)

        self.vid_progress = ttk.Progressbar(f, mode="indeterminate", length=400)
        self.vid_progress.grid(row=5, column=0, columnspan=3, padx=10, pady=6)

    # ---------------------------------------------------------------
    #  Helpers
    # ---------------------------------------------------------------
    def _on_scenario_change(self, _event=None):
        name = self.scenario_var.get()
        info = SCENARIOS[name]
        self.scenario_desc.set(info["description"])
        if info["dataset_yaml"]:
            self.dataset_var.set(info["dataset_yaml"])

    def _browse_dataset(self):
        path = filedialog.askopenfilename(initialdir=str(DATASETS_DIR), filetypes=[("YAML", "*.yaml *.yml")])
        if path:
            self.dataset_var.set(path)

    def _browse_model(self):
        path = filedialog.askopenfilename(initialdir=str(MODELS_DIR), filetypes=[("Model", "*.pt *.onnx")])
        if path:
            self.custom_model_var.set(path)

    def _browse_input_video(self):
        path = filedialog.askopenfilename(filetypes=[("Video", "*.mp4 *.avi *.mkv *.mov")])
        if path:
            self.input_video_var.set(path)

    def _browse_vid_model(self):
        path = filedialog.askopenfilename(initialdir=str(RUNS_DIR), filetypes=[("Model", "*.pt *.onnx")])
        if path:
            self.vid_model_var.set(path)

    def _open_runs(self):
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        os.startfile(str(RUNS_DIR))

    def _get_train_cmd(self) -> str:
        model_pt = MODEL_SIZES.get(self.model_var.get(), "yolov8n.pt")
        data = self.dataset_var.get()
        return (
            f"yolo detect train model={model_pt} data={data} "
            f"epochs={self.epochs_var.get()} imgsz={self.imgsz_var.get()} "
            f"batch={self.batch_var.get()} name={self.run_name_var.get()}"
        )

    def _update_cmd_preview(self, *_):
        self.cmd_preview.delete("1.0", "end")
        self.cmd_preview.insert("1.0", self._get_train_cmd())

    # ---------------------------------------------------------------
    #  Training
    # ---------------------------------------------------------------
    def _start_training(self):
        data = self.dataset_var.get()
        if not data:
            messagebox.showwarning("Missing dataset", "Select a dataset YAML first.")
            return

        cmd = self._get_train_cmd()
        self.status_var.set(f"Training: {cmd}")

        def _run():
            try:
                subprocess.run(cmd, shell=True, cwd=str(PROJECT_ROOT))
                self.status_var.set("Training complete – check runs/detect/ for results.")
                messagebox.showinfo("Done", "Training finished!\nResults in runs/detect/")
            except Exception as exc:
                self.status_var.set(f"Training error: {exc}")
                messagebox.showerror("Error", str(exc))

        threading.Thread(target=_run, daemon=True).start()

    # ---------------------------------------------------------------
    #  Live Inference + Record
    # ---------------------------------------------------------------
    def _resolve_live_model(self) -> str:
        choice = self.inf_model_var.get()
        val = INFERENCE_MODELS.get(choice, "")
        if val == "browse":
            return self.custom_model_var.get() or "yolov8s-world.pt"
        return val

    def _toggle_live(self):
        if self.live_running:
            self.live_running = False
            self.live_btn.config(text="▶  Start Live")
            self.status_var.set("Stopped.")
            return

        model_path = self._resolve_live_model()
        self.live_running = True
        self.live_btn.config(text="⏹  Stop")
        self.status_var.set(f"Live: {model_path}")
        threading.Thread(target=self._live_loop, args=(model_path,), daemon=True).start()

    def _live_loop(self, model_path: str):
        from ultralytics import YOLO

        model = YOLO(model_path)
        is_world = "world" in model_path.lower()
        if is_world:
            set_fn = getattr(model, "set_classes", None)
            if callable(set_fn):
                set_fn(["hand"])

        cam_idx = self.cam_var.get()
        cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap = cap

        if not cap.isOpened():
            self.status_var.set(f"Cannot open camera {cam_idx}")
            self.live_running = False
            self.root.after(0, lambda: self.live_btn.config(text="▶  Start Live"))
            return

        window = "hand-yolo-tracker Live"
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        last = time.perf_counter()
        fps_display = 0.0

        while self.live_running:
            ok, frame = cap.read()
            if not ok:
                break

            results = model.predict(frame, conf=self.conf_var.get(), imgsz=640, verbose=False)
            annotated = results[0].plot()

            now = time.perf_counter()
            dt = max(now - last, 1e-6)
            last = now
            fps_display = fps_display * 0.9 + (1.0 / dt) * 0.1

            cv2.putText(annotated, f"FPS: {fps_display:.1f}", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            if self.recording and self.video_writer is not None:
                self.video_writer.write(annotated)
                cv2.circle(annotated, (annotated.shape[1] - 24, 24), 10, (0, 0, 255), -1)

            cv2.imshow(window, annotated)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break

        cap.release()
        cv2.destroyAllWindows()
        self._stop_recording()
        self.live_running = False
        self.cap = None
        self.root.after(0, lambda: self.live_btn.config(text="▶  Start Live"))
        self.root.after(0, lambda: self.status_var.set("Live stopped."))

    def _toggle_record(self):
        if self.recording:
            self._stop_recording()
            return

        if not self.live_running:
            messagebox.showinfo("Start Live first", "Start Live inference before recording.")
            return

        CAPTURES_DIR.mkdir(exist_ok=True)
        out_path = str(CAPTURES_DIR / f"recording-{time.strftime('%Y%m%d-%H%M%S')}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.video_writer = cv2.VideoWriter(out_path, fourcc, 20.0, (640, 480))
        self.recording = True
        self.record_btn.config(text="⏹  Stop Recording")
        self.status_var.set(f"Recording to {out_path}")
        self.live_info.set(f"Recording: {out_path}")

    def _stop_recording(self):
        self.recording = False
        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None
        self.root.after(0, lambda: self.record_btn.config(text="⏺  Record Video"))
        self.root.after(0, lambda: self.live_info.set("Recording saved to captures/ folder."))

    def _take_screenshot(self):
        if not self.live_running or self.cap is None:
            messagebox.showinfo("Start Live first", "Start Live inference to take a screenshot.")
            return
        ok, frame = self.cap.read()
        if ok:
            CAPTURES_DIR.mkdir(exist_ok=True)
            path = CAPTURES_DIR / f"capture-{time.strftime('%Y%m%d-%H%M%S')}.jpg"
            cv2.imwrite(str(path), frame)
            self.status_var.set(f"Screenshot: {path}")

    # ---------------------------------------------------------------
    #  Process Video File
    # ---------------------------------------------------------------
    def _process_video(self):
        src = self.input_video_var.get()
        model_path = self.vid_model_var.get()
        if not src:
            messagebox.showwarning("Missing input", "Select an input video file.")
            return
        if not model_path:
            messagebox.showwarning("Missing model", "Select a .pt model file.")
            return

        self.vid_progress.start(10)
        self.status_var.set("Processing video...")

        def _run():
            try:
                from ultralytics import YOLO

                model = YOLO(model_path)
                cap = cv2.VideoCapture(src)
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

                CAPTURES_DIR.mkdir(exist_ok=True)
                stem = Path(src).stem
                out_path = str(CAPTURES_DIR / f"{stem}-detected.mp4")
                writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

                count = 0
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    results = model.predict(frame, conf=self.vid_conf_var.get(), imgsz=640, verbose=False)
                    annotated = results[0].plot()
                    writer.write(annotated)
                    count += 1
                    if count % 30 == 0:
                        self.root.after(0, lambda c=count: self.status_var.set(
                            f"Processed {c}/{total} frames..."
                        ))

                cap.release()
                writer.release()
                self.root.after(0, lambda: self.vid_progress.stop())
                self.root.after(0, lambda: self.status_var.set(f"Done! Saved: {out_path}"))
                self.root.after(0, lambda: messagebox.showinfo("Done", f"Video saved:\n{out_path}"))
            except Exception as exc:
                self.root.after(0, lambda: self.vid_progress.stop())
                self.root.after(0, lambda: self.status_var.set(f"Error: {exc}"))
                self.root.after(0, lambda: messagebox.showerror("Error", str(exc)))

        threading.Thread(target=_run, daemon=True).start()


# ===================================================================
#  Entry point
# ===================================================================
def main():
    root = tk.Tk()
    app = DashboardApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
