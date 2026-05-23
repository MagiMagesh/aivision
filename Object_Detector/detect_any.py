"""
Universal object detector — YOLOv8 pretrained (COCO) or YOLO-World (custom classes).

Detects everyday objects from a webcam, IP camera URL, or video file.
Press 'q' or ESC to quit.

Examples:
  python detect_any.py                          # webcam, COCO 80 classes
  python detect_any.py --source 0
  python detect_any.py --source http://192.168.1.7:8080/video
  python detect_any.py --source clip.mp4
  python detect_any.py --classes person,car,dog
  python detect_any.py --world --classes "red cup, laptop, scissors"
  python detect_any.py --track --model s
"""
from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent

# ── display ──────────────────────────────────────────────────────────────────
WINDOW_NAME = "Object Detector (YOLO)"
DISPLAY_W = 1280
DISPLAY_H = 720
FEED_W = int(DISPLAY_W * 0.72)
PANEL_W = DISPLAY_W - FEED_W
PADDING = 12

# ── pipeline ─────────────────────────────────────────────────────────────────
FRAME_QUEUE_MAX = 16
BATCH_SIZE = 2
INFERENCE_TIMEOUT_S = 0.05

# COCO class names (YOLOv8 default weights)
COCO_NAMES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
)


@dataclass
class Detection:
    class_name: str
    confidence: float
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2
    track_id: int | None = None


@dataclass
class FrameResult:
    frame: np.ndarray
    detections: list[Detection]
    fps_capture: float
    fps_infer: float


def _color_for_class(name: str) -> tuple[int, int, int]:
    rng = np.random.default_rng(hash(name) % (2**32))
    return tuple(int(c) for c in rng.integers(60, 255, size=3))


def parse_source(raw: str) -> str | int:
    try:
        return int(raw)
    except ValueError:
        return raw


def load_model(model_size: str, use_world: bool, class_filter: list[str] | None):
    from ultralytics import YOLO

    if use_world:
        size = model_size if model_size in "smlx" else "s"
        weights_name = f"yolov8{size}-worldv2.pt"
    else:
        weights_name = f"yolov8{model_size}.pt"

    # Prefer local weights (avoids SSL download issues on macOS Python)
    local = SCRIPT_DIR / weights_name
    if not local.exists():
        sibling = SCRIPT_DIR.parent / "Shapes_Identifier" / weights_name
        if sibling.exists():
            local = sibling
    weights = str(local) if local.exists() else weights_name

    model = YOLO(weights)
    if use_world and class_filter:
        model.set_classes(class_filter)

    tag = "YOLO-World" if use_world else "YOLO COCO"
    print(f"[{tag}] {weights} — {len(model.names)} classes")
    return model


def _camera_candidates(source: str | int) -> list[str | int]:
    if isinstance(source, int):
        if source == 0:
            return [0, 1, 2]
        return [source]
    return [source]


def open_video_capture(source: str | int) -> tuple[cv2.VideoCapture | None, str | int | None]:
    """
    Open webcam or stream. On macOS tries AVFoundation and alternate indices.
    Returns (capture, resolved_source).
    """
    backends: list[int | None] = [cv2.CAP_AVFOUNDATION, None] if sys.platform == "darwin" else [None]

    for src in _camera_candidates(source):
        for backend in backends:
            cap = cv2.VideoCapture(src, backend) if backend is not None else cv2.VideoCapture(src)
            if not cap.isOpened():
                cap.release()
                continue

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

            for _ in range(15):
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    if src != source:
                        print(f"[camera] Opened index {src} (requested {source})")
                    return cap, src
                time.sleep(0.05)
            cap.release()

    return None, None


def camera_help_message(source: str | int) -> str:
    lines = [
        f"Cannot open source: {source!r}",
        "",
        "macOS checklist:",
        "  1. System Settings → Privacy & Security → Camera",
        "  2. Enable camera for Terminal (or iTerm / Cursor)",
        "  3. Quit other apps using the camera (Zoom, FaceTime)",
        "  4. Try: python detect_any.py --source 1",
        "  5. Or: python detect_any.py --no-threads --source 0",
    ]
    if sys.platform == "darwin":
        lines.append(
            "  6. If model download fails (SSL): run "
            "'/Applications/Python 3.11/Install Certificates.command'"
        )
    return "\n".join(lines)


def run_inference(
    model,
    frame: np.ndarray,
    conf: float,
    iou: float,
    class_filter: set[str] | None,
    track: bool,
) -> list[Detection]:
    if track:
        results = model.track(
            frame, persist=True, verbose=False, conf=conf, iou=iou
        )
    else:
        results = model(frame, verbose=False, conf=conf, iou=iou)

    r = results[0]
    dets: list[Detection] = []
    if r.boxes is None:
        return dets

    names = model.names
    for box in r.boxes:
        cls_id = int(box.cls[0])
        name = names[cls_id] if isinstance(names, dict) else names[cls_id]
        if class_filter and name.lower() not in class_filter:
            continue
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        tid = int(box.id[0]) if box.id is not None else None
        dets.append(Detection(
            class_name=name,
            confidence=float(box.conf[0]),
            bbox=(x1, y1, x2, y2),
            track_id=tid,
        ))
    return dets


class FrameGrabber(threading.Thread):
    def __init__(self, source: str | int, frame_queue: queue.Queue) -> None:
        super().__init__(daemon=True, name="FrameGrabber")
        self._source = source
        self._queue = frame_queue
        self._stop_event = threading.Event()
        self.open_ok = False
        self.fps_capture = 0.0
        self._cap: cv2.VideoCapture | None = None

    def request_stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        cap, _resolved = open_video_capture(self._source)
        if cap is None:
            return
        self._cap = cap
        self.open_ok = True

        n, t0 = 0, time.perf_counter()
        while not self._stop_event.is_set():
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.02)
                continue
            n += 1
            if time.perf_counter() - t0 >= 1.0:
                self.fps_capture = n / (time.perf_counter() - t0)
                n, t0 = 0, time.perf_counter()
            try:
                self._queue.put_nowait(frame)
            except queue.Full:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self._queue.put_nowait(frame)
                except queue.Full:
                    pass
        if self._cap is not None:
            self._cap.release()


class InferenceWorker(threading.Thread):
    def __init__(
        self,
        model,
        frame_queue: queue.Queue,
        out_lock: threading.Lock,
        out_holder: list[FrameResult | None],
        grabber: FrameGrabber,
        stop_event: threading.Event,
        conf: float,
        iou: float,
        class_filter: set[str] | None,
        track: bool,
    ) -> None:
        super().__init__(daemon=True, name="InferenceWorker")
        self._model = model
        self._queue = frame_queue
        self._lock = out_lock
        self._out = out_holder
        self._grabber = grabber
        self._stop_event = stop_event
        self._conf = conf
        self._iou = iou
        self._class_filter = class_filter
        self._track = track
        self.fps_infer = 0.0

    def _collect_batch(self) -> list[np.ndarray]:
        batch: list[np.ndarray] = []
        deadline = time.perf_counter() + INFERENCE_TIMEOUT_S
        while len(batch) < BATCH_SIZE:
            timeout = max(0.0, deadline - time.perf_counter())
            if batch and timeout <= 0:
                break
            try:
                wait = timeout if not batch else min(timeout, 0.005)
                batch.append(self._queue.get(timeout=wait))
            except queue.Empty:
                if batch:
                    break
                try:
                    batch.append(self._queue.get(timeout=0.05))
                except queue.Empty:
                    continue
        return batch

    def run(self) -> None:
        n, t0 = 0, time.perf_counter()
        while not self._stop_event.is_set():
            frames = self._collect_batch()
            if not frames:
                continue

            latest = frames[-1]
            dets = run_inference(
                self._model, latest,
                self._conf, self._iou, self._class_filter, self._track,
            )

            n += 1
            if time.perf_counter() - t0 >= 1.0:
                self.fps_infer = n / (time.perf_counter() - t0)
                n, t0 = 0, time.perf_counter()

            with self._lock:
                self._out[0] = FrameResult(
                    frame=latest,
                    detections=dets,
                    fps_capture=self._grabber.fps_capture,
                    fps_infer=self.fps_infer,
                )


def draw_feed(result: FrameResult, mode_label: str) -> np.ndarray:
    panel = cv2.resize(result.frame, (FEED_W, DISPLAY_H))
    sx = FEED_W / result.frame.shape[1]
    sy = DISPLAY_H / result.frame.shape[0]

    for d in result.detections:
        x1, y1, x2, y2 = d.bbox
        x1, y1, x2, y2 = int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy)
        color = _color_for_class(d.class_name)
        cv2.rectangle(panel, (x1, y1), (x2, y2), color, 2)
        label = d.class_name
        if d.track_id is not None:
            label = f"#{d.track_id} {label}"
        label = f"{label} {d.confidence:.0%}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(panel, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(panel, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.putText(panel, mode_label, (PADDING, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(
        panel,
        f"Objects: {len(result.detections)} | Cap {result.fps_capture:.1f} fps | Infer {result.fps_infer:.1f} fps",
        (PADDING, DISPLAY_H - PADDING),
        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 220, 255), 1, cv2.LINE_AA,
    )
    return panel


def draw_sidebar(detections: list[Detection]) -> np.ndarray:
    panel = np.full((DISPLAY_H, PANEL_W, 3), 28, dtype=np.uint8)
    cv2.putText(panel, "Detected", (PADDING, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (240, 240, 240), 2, cv2.LINE_AA)
    cv2.line(panel, (PADDING, 48), (PANEL_W - PADDING, 48), (80, 80, 80), 1)

    counts = Counter(d.class_name for d in detections)
    y = 72
    for name, count in counts.most_common(20):
        if y > DISPLAY_H - PADDING:
            break
        color = _color_for_class(name)
        cv2.circle(panel, (PADDING + 8, y - 6), 6, color, -1)
        cv2.putText(panel, f"{name}: {count}", (PADDING + 24, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)
        y += 28

    if not counts:
        cv2.putText(panel, "Point camera at objects…", (PADDING, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (140, 140, 140), 1, cv2.LINE_AA)

    cv2.putText(panel, "COCO = 80 common classes", (PADDING, DISPLAY_H - 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1, cv2.LINE_AA)
    cv2.putText(panel, "Use --world for custom names", (PADDING, DISPLAY_H - 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1, cv2.LINE_AA)
    return panel


def run_loop(
    source: str | int,
    model,
    conf: float,
    iou: float,
    class_filter: set[str] | None,
    track: bool,
    mode_label: str,
    threaded: bool,
) -> None:
    if not threaded:
        cap, _ = open_video_capture(source)
        if cap is None:
            raise SystemExit(camera_help_message(source))
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            dets = run_inference(model, frame, conf, iou, class_filter, track)
            res = FrameResult(frame=frame, detections=dets, fps_capture=0, fps_infer=0)
            cv2.imshow(WINDOW_NAME, np.hstack([draw_feed(res, mode_label), draw_sidebar(dets)]))
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
        cap.release()
        cv2.destroyAllWindows()
        return

    frame_queue: queue.Queue = queue.Queue(maxsize=FRAME_QUEUE_MAX)
    out_lock = threading.Lock()
    out_holder: list[FrameResult | None] = [None]
    stop_event = threading.Event()

    grabber = FrameGrabber(source, frame_queue)
    grabber.start()
    for _ in range(50):
        if grabber.open_ok:
            break
        time.sleep(0.1)
    if not grabber.open_ok:
        stop_event.set()
        grabber.request_stop()
        grabber.join(timeout=1.0)
        raise SystemExit(camera_help_message(source))

    worker = InferenceWorker(
        model, frame_queue, out_lock, out_holder, grabber,
        stop_event, conf, iou, class_filter, track,
    )
    worker.start()

    try:
        while True:
            with out_lock:
                res = out_holder[0]
            if res is None:
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
                continue
            cv2.imshow(
                WINDOW_NAME,
                np.hstack([draw_feed(res, mode_label), draw_sidebar(res.detections)]),
            )
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        stop_event.set()
        grabber.request_stop()
        grabber.join(timeout=1.0)
        worker.join(timeout=1.0)
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect any object with YOLOv8")
    parser.add_argument("--source", default="0", help="Webcam index, video path, or URL")
    parser.add_argument("--model", default="n", choices=["n", "s", "m", "l"],
                        help="Model size: n=nano (fast), s/m/l=more accurate")
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--classes", default="",
                        help="Comma-separated class filter (COCO names or World prompts)")
    parser.add_argument("--world", action="store_true",
                        help="Use YOLO-World for custom object names via --classes")
    parser.add_argument("--track", action="store_true", help="Persist object IDs across frames")
    parser.add_argument("--no-threads", action="store_true", help="Single-threaded loop")
    args = parser.parse_args()

    source = parse_source(args.source)
    class_list = [c.strip() for c in args.classes.split(",") if c.strip()] or None
    class_filter = {c.lower() for c in class_list} if class_list and not args.world else None

    model = load_model(args.model, args.world, class_list if args.world else None)
    mode = "YOLO-World (custom)" if args.world else "YOLOv8 COCO (80 classes)"
    if class_list and not args.world:
        mode += f" — filter: {', '.join(class_list)}"

    print(f"Source: {source!r} | {mode}")
    print("Press 'q' or ESC to quit.")

    run_loop(
        source, model, args.conf, args.iou, class_filter, args.track,
        mode, threaded=not args.no_threads,
    )


if __name__ == "__main__":
    main()
