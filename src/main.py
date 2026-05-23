"""YOLO + OpenCV webcam hand detector.

For real hand detection, use a YOLO model trained on hands and place it at:

    models/hand-yolo.pt

If no custom hand model is found, auto mode uses YOLO-World with a "hand"
prompt. If that still does not work well enough, run with:

    .\run.bat --mode mediapipe
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HAND_MODEL = PROJECT_ROOT / "models" / "hand-yolo.pt"
YOLO_WORLD_MODEL = "yolov8s-world.pt"
CAPTURES_DIR = PROJECT_ROOT / "captures"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLO webcam hand tracker")
    parser.add_argument(
        "--mode",
        choices=("auto", "yolo", "world", "mediapipe"),
        default="auto",
        help="auto/custom YOLO, YOLO-World, or MediaPipe hands",
    )
    parser.add_argument("--model", default=str(DEFAULT_HAND_MODEL), help="Path/name of YOLO model")
    parser.add_argument(
        "--world-classes",
        default="hand",
        help="Comma-separated YOLO-World prompts, e.g. hand,human hand",
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index")
    parser.add_argument("--width", type=int, default=640, help="Camera width")
    parser.add_argument("--height", type=int, default=480, help="Camera height")
    parser.add_argument("--fps", type=int, default=30, help="Requested camera FPS")
    parser.add_argument("--conf", type=float, default=0.20, help="YOLO confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO inference image size")
    parser.add_argument("--max-hands", type=int, default=2, help="MediaPipe max hands")
    parser.add_argument("--mp-detection-conf", type=float, default=0.55, help="MediaPipe detection confidence")
    parser.add_argument("--mp-tracking-conf", type=float, default=0.55, help="MediaPipe tracking confidence")
    parser.add_argument(
        "--show-all",
        action="store_true",
        help="Show every detected class, not just hand-like classes",
    )
    parser.add_argument(
        "--record",
        default="",
        help="Record annotated output to this MP4 path (e.g. captures/output.mp4)",
    )
    parser.add_argument(
        "--source",
        default="",
        help="Video file to process instead of webcam (saves to captures/<name>-detected.mp4)",
    )
    return parser.parse_args()


def resolve_model(args: argparse.Namespace) -> tuple[str, bool]:
    """Return (model_name, is_world_model)."""
    if args.mode == "world":
        return YOLO_WORLD_MODEL, True

    model_path = Path(args.model)
    if model_path.exists():
        return str(model_path), False

    if args.mode == "yolo":
        return args.model, False

    if str(model_path) == str(DEFAULT_HAND_MODEL):
        print(f"Hand model not found: {DEFAULT_HAND_MODEL}")
        print(f"Using YOLO-World fallback: {YOLO_WORLD_MODEL}")
        print("For best results, later put a hand-trained model at models\\hand-yolo.pt.")
        return YOLO_WORLD_MODEL, True

    return args.model, False


def open_camera(index: int, width: int, height: int, fps: int) -> cv2.VideoCapture:
    """Open a camera with Windows-friendly settings."""
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    time.sleep(0.15)
    return cap


def get_class_name(model: YOLO, class_id: int) -> str:
    names = getattr(model, "names", {})
    if isinstance(names, dict):
        return str(names.get(class_id, class_id))
    if isinstance(names, list) and 0 <= class_id < len(names):
        return str(names[class_id])
    return str(class_id)


def model_has_hand_class(model: YOLO) -> bool:
    names = getattr(model, "names", {})
    values = names.values() if isinstance(names, dict) else names
    return any("hand" in str(name).lower() for name in values)


def should_draw_detection(model: YOLO, class_id: int, show_all: bool, hand_model: bool) -> bool:
    if show_all:
        return True

    class_name = get_class_name(model, class_id).lower()
    if "hand" in class_name:
        return True

    names = getattr(model, "names", {})
    class_count = len(names) if names is not None else 0
    return hand_model and class_count == 1


def draw_header(frame, camera_index: int, mode: str, model_name: str, fps: float) -> None:
    text = f"Cam {camera_index} | {mode} | {model_name} | FPS {fps:.1f}"
    cv2.putText(frame, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.putText(
        frame,
        "q/Esc quit | 1-4 switch cam | s screenshot",
        (10, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        2,
    )


def draw_detections(frame, model: YOLO, result, show_all: bool, hand_model: bool) -> int:
    drawn = 0
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return drawn

    for box in boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        if not should_draw_detection(model, class_id, show_all, hand_model):
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        class_name = get_class_name(model, class_id)
        label = f"{class_name} {confidence:.2f}"

        color = (0, 255, 0) if "hand" in class_name.lower() or hand_model else (0, 200, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, max(y1 - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
        drawn += 1

    return drawn


def save_screenshot(frame) -> Path:
    CAPTURES_DIR.mkdir(exist_ok=True)
    path = CAPTURES_DIR / f"capture-{time.strftime('%Y%m%d-%H%M%S')}.jpg"
    cv2.imwrite(str(path), frame)
    return path


def configure_yolo_world(model: YOLO, world_classes: str) -> list[str]:
    classes = [item.strip() for item in world_classes.split(",") if item.strip()]
    if not classes:
        classes = ["hand"]

    set_classes = getattr(model, "set_classes", None)
    if callable(set_classes):
        set_classes(classes)
        print(f"YOLO-World classes: {', '.join(classes)}")
    else:
        print("This Ultralytics version does not expose set_classes(); try updating ultralytics.")

    return classes


def handle_common_keys(key: int, frame, cap, camera_index: int, args: argparse.Namespace):
    if key in (27, ord("q"), ord("Q")):
        return "quit", cap, camera_index

    if key in (ord("s"), ord("S")):
        path = save_screenshot(frame)
        print(f"Saved screenshot: {path}")
        return "continue", cap, camera_index

    if key in (ord("1"), ord("2"), ord("3"), ord("4")):
        new_index = int(chr(key)) - 1
        if new_index != camera_index:
            new_cap = open_camera(new_index, args.width, args.height, args.fps)
            if new_cap.isOpened():
                cap.release()
                cap = new_cap
                camera_index = new_index
                print(f"Switched to camera {camera_index}")
            else:
                new_cap.release()
                print(f"Could not open camera {new_index}")

    return "continue", cap, camera_index


def run_yolo_webcam(args: argparse.Namespace) -> None:
    model_name, is_world_model = resolve_model(args)
    model = YOLO(model_name)
    if is_world_model:
        configure_yolo_world(model, args.world_classes)
    hand_model = model_has_hand_class(model) or len(getattr(model, "names", {})) == 1

    camera_index = args.camera
    cap = open_camera(camera_index, args.width, args.height, args.fps)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {camera_index}")

    # Optional video recording
    video_writer = None
    if args.record:
        rec_path = Path(args.record)
        rec_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(str(rec_path), fourcc, 20.0, (args.width, args.height))
        print(f"Recording to: {rec_path}")

    window_name = "hand-yolo-tracker"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    last_time = time.perf_counter()
    fps_display = 0.0

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            print(f"No frame from camera {camera_index}")
            break

        result = model.predict(frame, conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
        detections = draw_detections(frame, model, result, args.show_all, hand_model)

        now = time.perf_counter()
        dt = max(now - last_time, 1e-6)
        last_time = now
        fps_display = (fps_display * 0.9) + ((1.0 / dt) * 0.1)

        mode_label = "YOLO-World" if is_world_model else ("YOLO hand model" if hand_model else "YOLO")
        draw_header(frame, camera_index, mode_label, str(model_name), fps_display)
        cv2.putText(
            frame,
            f"shown detections: {detections}",
            (10, 82),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            2,
        )

        if video_writer is not None:
            video_writer.write(frame)
            cv2.circle(frame, (frame.shape[1] - 24, 24), 10, (0, 0, 255), -1)

        cv2.imshow(window_name, frame)
        key = cv2.waitKey(1) & 0xFF
        action, cap, camera_index = handle_common_keys(key, frame, cap, camera_index, args)
        if action == "quit":
            break

    if video_writer is not None:
        video_writer.release()
        print(f"Video saved: {args.record}")
    cap.release()
    cv2.destroyAllWindows()


def run_mediapipe_webcam(args: argparse.Namespace) -> None:
    import mediapipe as mp

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles

    camera_index = args.camera
    cap = open_camera(camera_index, args.width, args.height, args.fps)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {camera_index}")

    window_name = "hand-yolo-tracker - MediaPipe hands"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    last_time = time.perf_counter()
    fps_display = 0.0

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=args.max_hands,
        min_detection_confidence=args.mp_detection_conf,
        min_tracking_confidence=args.mp_tracking_conf,
    ) as hands:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print(f"No frame from camera {camera_index}")
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            result = hands.process(rgb)
            rgb.flags.writeable = True

            count = 0
            if result.multi_hand_landmarks:
                count = len(result.multi_hand_landmarks)
                for hand_landmarks in result.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        mp_styles.get_default_hand_landmarks_style(),
                        mp_styles.get_default_hand_connections_style(),
                    )

            now = time.perf_counter()
            dt = max(now - last_time, 1e-6)
            last_time = now
            fps_display = (fps_display * 0.9) + ((1.0 / dt) * 0.1)

            draw_header(frame, camera_index, "MediaPipe hands", "landmarks", fps_display)
            cv2.putText(
                frame,
                f"hands detected: {count}",
                (10, 82),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (0, 255, 0) if count else (0, 200, 255),
                2,
            )

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            action, cap, camera_index = handle_common_keys(key, frame, cap, camera_index, args)
            if action == "quit":
                break

    cap.release()
    cv2.destroyAllWindows()


def run_video_file(args: argparse.Namespace) -> None:
    """Process a video file and save annotated output."""
    model_name, is_world_model = resolve_model(args)
    model = YOLO(model_name)
    if is_world_model:
        configure_yolo_world(model, args.world_classes)

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {args.source}")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    CAPTURES_DIR.mkdir(exist_ok=True)
    stem = Path(args.source).stem
    out_path = CAPTURES_DIR / f"{stem}-detected.mp4"
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    print(f"Processing {args.source} → {out_path}  ({total} frames)")

    count = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        result = model.predict(frame, conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
        annotated = result.plot()
        writer.write(annotated)
        count += 1
        if count % 100 == 0:
            print(f"  {count}/{total} frames...")

    cap.release()
    writer.release()
    print(f"Done! Saved {count} frames to {out_path}")


def main() -> None:
    args = parse_args()
    if args.source:
        run_video_file(args)
    elif args.mode == "mediapipe":
        run_mediapipe_webcam(args)
    else:
        run_yolo_webcam(args)


if __name__ == "__main__":
    main()
