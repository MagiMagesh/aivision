"""
Visual inventory ledger — shape-based, stabilized, deduplicated.
Press 'q' or ESC to quit.
"""
from __future__ import annotations

import math
import queue
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field

import cv2
import numpy as np

# ── display ──────────────────────────────────────────────────────────────────
WINDOW_NAME   = "Visual Inventory Ledger"
DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT = 720
LEFT_WIDTH    = int(DISPLAY_WIDTH * 0.60)
RIGHT_WIDTH   = DISPLAY_WIDTH - LEFT_WIDTH

# ── detection ────────────────────────────────────────────────────────────────
MIN_AREA        = 800        # raise to ignore small chips / reflections
MAX_AREA        = 60_000     # ignore huge blobs (merged objects / background)
MIN_SATURATION  = 120        # keeps vibrant plastics; drops phone, cardboard
MIN_VALUE       = 90         # drops dark shadows and the black phone
MORPH_KERNEL    = (7, 7)
NMS_IOU_THRESH  = 0.25       # boxes more overlapping than this → keep larger

# ── threading / throughput ───────────────────────────────────────────────────
BATCH_SIZE           = 4    # YOLO batch; raise if GPU keeps up, lower if lag grows
FRAME_QUEUE_MAX      = 16   # cap buffered frames (oldest dropped when full)
INFERENCE_TIMEOUT_S  = 0.04  # max wait to fill a batch before running partial
USE_THREADING        = True  # set False to restore single-threaded loop

# ── tracking / stability ─────────────────────────────────────────────────────
MATCH_DIST       = 65   # px centroid match radius between frames
MAX_MISSED       = 12   # frames before a track is dropped
VOTE_WINDOW      = 20   # rolling shape votes per track
MIN_VOTES        = 8    # votes needed before shape label is shown
COUNT_SMOOTH     = 12   # median window for displayed count

# ── ledger ────────────────────────────────────────────────────────────────────
SHAPE_ORDER = ("Circle", "Square", "Triangle", "Hexagon")
LEDGER_BGR  = {
    "Circle":   (180, 90,  40),
    "Square":   (40,  140, 200),
    "Triangle": (50,  160, 80),
    "Hexagon":  (200, 60,  180),
}
THUMB_SIZE  = 96
ROW_HEIGHT  = 120
PADDING     = 12


# ─────────────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RawDet:
    shape: str
    bbox:     tuple[int, int, int, int]   # x y w h
    centroid: tuple[int, int]
    crop:     np.ndarray
    area:     float


@dataclass
class StablePart:
    track_id: int
    shape:    str
    bbox:     tuple[int, int, int, int]
    centroid: tuple[int, int]
    crop:     np.ndarray


@dataclass
class ShapeRow:
    count:     int = 0
    thumbnail: np.ndarray | None = None


@dataclass
class _Track:
    tid:     int
    centroid: tuple[int, int]
    bbox:    tuple[int, int, int, int]
    crop:    np.ndarray
    area:    float
    votes:   deque[str] = field(default_factory=lambda: deque(maxlen=VOTE_WINDOW))
    missed:  int = 0

    @property
    def stable_shape(self) -> str | None:
        if len(self.votes) < MIN_VOTES:
            return None
        return Counter(self.votes).most_common(1)[0][0]


# ─────────────────────────────────────────────────────────────────────────────
# Mask
# ─────────────────────────────────────────────────────────────────────────────

def build_mask(frame: np.ndarray) -> np.ndarray:
    """Keep only vivid-coloured plastic; discard cardboard, shadows, phone."""
    blur = cv2.GaussianBlur(frame, (7, 7), 0)
    hsv  = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

    plastic   = cv2.inRange(hsv,
                    np.array([0,  MIN_SATURATION, MIN_VALUE]),
                    np.array([180, 255, 255]))
    cardboard = cv2.inRange(hsv, np.array([5,  20, 60]), np.array([30, 140, 220]))
    dark      = cv2.inRange(hsv, np.array([0,   0,  0]), np.array([180, 255, 75]))

    mask = plastic & ~cardboard & ~dark
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, MORPH_KERNEL)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=3)
    return mask


# ─────────────────────────────────────────────────────────────────────────────
# Watershed: split touching blobs into individual objects
# ─────────────────────────────────────────────────────────────────────────────

def watershed_labels(mask: np.ndarray, frame: np.ndarray) -> np.ndarray:
    """
    Apply distance-transform watershed so touching objects get separate labels.
    Returns an int32 label map; label 1 = background, 2..N = individual objects,
    -1 = watershed boundary line.
    """
    # Distance transform: each foreground pixel = distance to nearest background
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)

    if dist.max() == 0:
        return np.ones(mask.shape, dtype=np.int32)

    # Sure foreground: peaks of distance map (centres of objects)
    dist_norm = (dist / dist.max() * 255).astype(np.uint8)
    _, sure_fg = cv2.threshold(dist_norm, int(0.38 * 255), 255, cv2.THRESH_BINARY)
    sure_fg = sure_fg.astype(np.uint8)

    # Sure background: slightly dilated mask
    k = np.ones((3, 3), np.uint8)
    sure_bg = cv2.dilate(mask, k, iterations=3)

    # Unknown zone between sure-fg and sure-bg
    unknown = cv2.subtract(sure_bg, sure_fg)

    # Label sure-fg connected components as starting markers
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1          # background → 1, objects → 2..N
    markers[unknown == 255] = 0    # unknown → 0 (watershed will fill these)

    markers = cv2.watershed(frame.copy(), markers)
    return markers


# ─────────────────────────────────────────────────────────────────────────────
# Shape classification  (RETR_EXTERNAL — outer silhouette only, ignores holes)
# ─────────────────────────────────────────────────────────────────────────────

def _approx_vertices(contour: np.ndarray, peri: float) -> int:
    """Median corner count across three epsilon values — reduces per-frame jitter."""
    counts = [len(cv2.approxPolyDP(contour, f * peri, True)) for f in (0.03, 0.04, 0.05)]
    return int(np.median(counts))


def classify(contour: np.ndarray) -> str:
    """
    Classify the OUTER silhouette only.
    Inner holes are completely ignored — a square block with a round hole
    will show 4 outer corners and be correctly labelled Square.
    """
    area = cv2.contourArea(contour)
    peri = cv2.arcLength(contour, True)
    if peri == 0:
        return "Unknown"

    vertices = _approx_vertices(contour, peri)

    circularity = 4 * np.pi * area / (peri * peri)

    hull      = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    solidity  = area / hull_area if hull_area > 0 else 0

    _, _, w, h = cv2.boundingRect(contour)
    aspect = max(w, h) / max(1, min(w, h))

    # ── Hard vertex rules (most reliable) ────────────────────────────────────
    if vertices == 3:
        return "Triangle"

    if vertices == 4:
        # very elongated 4-corner → still square/rectangle
        return "Square"

    if vertices == 5:
        # pentagon: low solidity = pointy/star-like → Triangle
        return "Triangle" if solidity < 0.88 else "Square"

    if vertices == 6:
        return "Hexagon"

    # 7+ vertices: check circularity to distinguish round ring vs irregular blob
    if vertices >= 7:
        return "Circle" if circularity >= 0.60 else "Hexagon"

    return "Unknown"


# ─────────────────────────────────────────────────────────────────────────────
# NMS (IoU-based, keeps larger box when two boxes overlap too much)
# ─────────────────────────────────────────────────────────────────────────────

def _iou(a: tuple[int,int,int,int], b: tuple[int,int,int,int]) -> float:
    ax2, ay2 = a[0]+a[2], a[1]+a[3]
    bx2, by2 = b[0]+b[2], b[1]+b[3]
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(ax2, bx2),   min(ay2, by2)
    inter = max(0, ix2-ix1) * max(0, iy2-iy1)
    union = a[2]*a[3] + b[2]*b[3] - inter
    return inter / union if union > 0 else 0.0


def nms(dets: list[RawDet]) -> list[RawDet]:
    dets = sorted(dets, key=lambda d: d.area, reverse=True)
    keep: list[RawDet] = []
    for d in dets:
        if all(_iou(d.bbox, k.bbox) < NMS_IOU_THRESH for k in keep):
            keep.append(d)
    return keep


# ─────────────────────────────────────────────────────────────────────────────
# Raw detection  (YOLOv8 if best.pt exists, classical CV otherwise)
# ─────────────────────────────────────────────────────────────────────────────

def crop_part(frame: np.ndarray, obj_mask: np.ndarray,
              x: int, y: int, w: int, h: int) -> np.ndarray:
    pad = 4
    H, W = frame.shape[:2]
    x0, y0 = max(0, x-pad), max(0, y-pad)
    x1, y1 = min(W, x+w+pad), min(H, y+h+pad)
    roi = frame[y0:y1, x0:x1].copy()
    roi[obj_mask[y0:y1, x0:x1] == 0] = (240, 240, 240)
    return roi


def crop_from_bbox(frame: np.ndarray, x: int, y: int, w: int, h: int) -> np.ndarray:
    pad = 4
    H, W = frame.shape[:2]
    x0, y0 = max(0, x-pad), max(0, y-pad)
    x1, y1 = min(W, x+w+pad), min(H, y+h+pad)
    return frame[y0:y1, x0:x1].copy()


# ── Try to load trained YOLOv8 model ─────────────────────────────────────────
_yolo_model = None
_YOLO_WEIGHTS = "best.pt"

def _load_yolo() -> bool:
    global _yolo_model
    from pathlib import Path
    if not Path(_YOLO_WEIGHTS).exists():
        return False
    try:
        from ultralytics import YOLO
        _yolo_model = YOLO(_YOLO_WEIGHTS)
        print(f"[YOLOv8] Loaded trained model: {_YOLO_WEIGHTS}")
        return True
    except Exception as e:
        print(f"[YOLOv8] Could not load model ({e}), using classical CV.")
        return False


def _parse_yolo_result(frame: np.ndarray, result) -> list[RawDet]:
    """Convert one Ultralytics result into RawDet list."""
    dets: list[RawDet] = []
    H, W = frame.shape[:2]
    if result.boxes is None:
        return dets

    for box in result.boxes:
        conf = float(box.conf[0])
        if conf < 0.30:
            continue
        shape = _yolo_model.names[int(box.cls[0])]
        if shape not in SHAPE_ORDER:
            continue
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W, x2), min(H, y2)
        bw, bh = x2 - x1, y2 - y1
        if bw < 5 or bh < 5:
            continue
        cx, cy = x1 + bw // 2, y1 + bh // 2
        dets.append(RawDet(
            shape=shape,
            bbox=(x1, y1, bw, bh),
            centroid=(cx, cy),
            crop=crop_from_bbox(frame, x1, y1, bw, bh),
            area=float(bw * bh),
        ))
    return dets


def _detect_yolo(frame: np.ndarray) -> list[RawDet]:
    """Detection using the trained YOLOv8 model (single frame)."""
    results = _yolo_model(
        frame, verbose=False,
        conf=0.30,
        iou=0.4,
    )
    return _parse_yolo_result(frame, results[0])


def _detect_yolo_batch(frames: list[np.ndarray]) -> list[list[RawDet]]:
    """Batched YOLO inference — one forward pass for multiple frames."""
    if not frames:
        return []
    if len(frames) == 1:
        return [_detect_yolo(frames[0])]

    results = _yolo_model(
        frames, verbose=False,
        conf=0.30,
        iou=0.4,
    )
    return [_parse_yolo_result(frame, res) for frame, res in zip(frames, results)]


def _detect_classical(frame: np.ndarray) -> list[RawDet]:
    """Fallback: watershed + contour classification."""
    mask    = build_mask(frame)
    labels  = watershed_labels(mask, frame)
    dets: list[RawDet] = []

    for label in range(2, int(labels.max()) + 1):
        obj_mask = np.uint8(labels == label) * 255
        contours, _ = cv2.findContours(obj_mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        cnt  = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        if not (MIN_AREA <= area <= MAX_AREA):
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        if max(w, h) / max(1, min(w, h)) > 3.5:
            continue
        shape = classify(cnt)
        if shape == "Unknown":
            continue
        m  = cv2.moments(cnt)
        cx = int(m["m10"]/m["m00"]) if m["m00"] > 0 else x + w//2
        cy = int(m["m01"]/m["m00"]) if m["m00"] > 0 else y + h//2
        dets.append(RawDet(shape=shape, bbox=(x, y, w, h),
                           centroid=(cx, cy),
                           crop=crop_part(frame, obj_mask, x, y, w, h),
                           area=area))
    return nms(dets)


def detect_raw(frame: np.ndarray) -> list[RawDet]:
    if _yolo_model is not None:
        return _detect_yolo(frame)
    return _detect_classical(frame)


def detect_raw_batch(frames: list[np.ndarray]) -> list[list[RawDet]]:
    if _yolo_model is not None:
        return _detect_yolo_batch(frames)
    return [detect_raw(f) for f in frames]


# ─────────────────────────────────────────────────────────────────────────────
# Threaded capture + inference pipeline
# ─────────────────────────────────────────────────────────────────────────────

class FrameGrabber(threading.Thread):
    """Continuously read camera frames into a bounded queue (drops oldest when full)."""

    def __init__(self, source: str | int, frame_queue: queue.Queue) -> None:
        super().__init__(daemon=True, name="FrameGrabber")
        self._source = source
        self._queue = frame_queue
        self._stop_event = threading.Event()
        self._cap: cv2.VideoCapture | None = None
        self.open_ok = False
        self.fps_capture = 0.0

    def request_stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        self._cap = cv2.VideoCapture(self._source)
        if not self._cap.isOpened():
            self.open_ok = False
            return
        self.open_ok = True
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        frames = 0
        t0 = time.perf_counter()
        while not self._stop_event.is_set():
            ok, frame = self._cap.read()
            if not ok:
                time.sleep(0.01)
                continue

            frames += 1
            elapsed = time.perf_counter() - t0
            if elapsed >= 1.0:
                self.fps_capture = frames / elapsed
                frames, t0 = 0, time.perf_counter()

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


@dataclass
class PipelineOutput:
    frames: list[np.ndarray]
    all_dets: list[list[RawDet]]
    fps_capture: float
    fps_infer: float
    batch_used: int


class InferenceWorker(threading.Thread):
    """Drain frame queue, run batched detection, publish results for the main thread."""

    def __init__(
        self,
        frame_queue: queue.Queue,
        out_lock: threading.Lock,
        out_holder: list[PipelineOutput | None],
        grabber: FrameGrabber,
        use_yolo: bool,
        stop_event: threading.Event,
    ) -> None:
        super().__init__(daemon=True, name="InferenceWorker")
        self._queue = frame_queue
        self._lock = out_lock
        self._out = out_holder
        self._grabber = grabber
        self._use_yolo = use_yolo
        self._stop_event = stop_event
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
        batches = 0
        t0 = time.perf_counter()

        while not self._stop_event.is_set():
            frames = self._collect_batch()
            if not frames:
                continue

            if self._use_yolo and _yolo_model is not None:
                all_dets = detect_raw_batch(frames)
            else:
                all_dets = [detect_raw(f) for f in frames]

            batches += 1
            elapsed = time.perf_counter() - t0
            if elapsed >= 1.0:
                self.fps_infer = batches / elapsed
                batches, t0 = 0, time.perf_counter()

            payload = PipelineOutput(
                frames=frames,
                all_dets=all_dets,
                fps_capture=self._grabber.fps_capture,
                fps_infer=self.fps_infer,
                batch_used=len(frames),
            )
            with self._lock:
                self._out[0] = payload


# ─────────────────────────────────────────────────────────────────────────────
# Tracker
# ─────────────────────────────────────────────────────────────────────────────

class ShapeTracker:
    def __init__(self) -> None:
        self._tracks: dict[int, _Track] = {}
        self._nid = 0
        self._hist: dict[str, deque[int]] = {s: deque(maxlen=COUNT_SMOOTH) for s in SHAPE_ORDER}

    def update(self, dets: list[RawDet]) -> list[StablePart]:
        matched: set[int] = set()

        for det in dets:
            best_id, best_d = None, MATCH_DIST
            for tid, tr in self._tracks.items():
                if tid in matched:
                    continue
                d = math.hypot(det.centroid[0]-tr.centroid[0],
                               det.centroid[1]-tr.centroid[1])
                if d < best_d:
                    best_d, best_id = d, tid

            if best_id is not None:
                tr = self._tracks[best_id]
                tr.centroid = det.centroid
                tr.bbox     = det.bbox
                tr.crop     = det.crop
                tr.area     = det.area
                tr.votes.append(det.shape)
                tr.missed   = 0
                matched.add(best_id)
            else:
                tid = self._nid; self._nid += 1
                self._tracks[tid] = _Track(
                    tid=tid, centroid=det.centroid, bbox=det.bbox,
                    crop=det.crop, area=det.area,
                    votes=deque([det.shape], maxlen=VOTE_WINDOW))
                matched.add(tid)

        for tid in list(self._tracks):
            if tid not in matched:
                self._tracks[tid].missed += 1
                if self._tracks[tid].missed > MAX_MISSED:
                    del self._tracks[tid]

        return [
            StablePart(track_id=tr.tid, shape=tr.stable_shape,
                       bbox=tr.bbox, centroid=tr.centroid, crop=tr.crop)
            for tr in self._tracks.values()
            if tr.stable_shape is not None
        ]

    def inventory(self, parts: list[StablePart]) -> dict[str, ShapeRow]:
        raw   = {s: 0   for s in SHAPE_ORDER}
        best  = {}                                   # shape → (area, crop)

        for p in parts:
            raw[p.shape] += 1
            a = p.bbox[2] * p.bbox[3]
            if p.shape not in best or a > best[p.shape][0]:
                best[p.shape] = (a, p.crop)

        result = {s: ShapeRow() for s in SHAPE_ORDER}
        for s in SHAPE_ORDER:
            self._hist[s].append(raw[s])
            result[s].count = int(np.median(self._hist[s]))
            if s in best and result[s].count > 0:
                result[s].thumbnail = best[s][1]
        return result


# ─────────────────────────────────────────────────────────────────────────────
# Drawing
# ─────────────────────────────────────────────────────────────────────────────

def _thumb(crop: np.ndarray, size: int = THUMB_SIZE) -> np.ndarray:
    h, w = crop.shape[:2]
    scale = size / max(h, w)
    nw, nh = max(1, int(w*scale)), max(1, int(h*scale))
    t = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((size, size, 3), 255, dtype=np.uint8)
    ox, oy = (size-nw)//2, (size-nh)//2
    canvas[oy:oy+nh, ox:ox+nw] = t
    cv2.rectangle(canvas, (0,0), (size-1,size-1), (200,200,200), 1)
    return canvas


def draw_feed(
    frame: np.ndarray,
    parts: list[StablePart],
    *,
    fps_capture: float = 0.0,
    fps_infer: float = 0.0,
    batch_used: int = 1,
    threaded: bool = False,
) -> np.ndarray:
    panel = cv2.resize(frame, (LEFT_WIDTH, DISPLAY_HEIGHT))
    sx = LEFT_WIDTH  / frame.shape[1]
    sy = DISPLAY_HEIGHT / frame.shape[0]

    for p in parts:
        x, y, w, h = (int(v*s) for v, s in zip(p.bbox, (sx, sy, sx, sy)))
        cv2.rectangle(panel, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cx = int(p.centroid[0]*sx); cy = int(p.centroid[1]*sy)
        cv2.circle(panel, (cx, cy), 4, (0, 255, 0), -1)
        cv2.putText(panel, f"{p.shape} ({p.centroid[0]},{p.centroid[1]})",
                    (x, max(18, y-5)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.44, (0, 255, 0), 1, cv2.LINE_AA)

    cv2.putText(panel, "Live Feed", (PADDING, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2, cv2.LINE_AA)
    if threaded:
        cv2.putText(
            panel,
            f"Cap {fps_capture:.1f} fps | Infer {fps_infer:.1f} batch/s | batch={batch_used}",
            (PADDING, DISPLAY_HEIGHT - PADDING),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 220, 255), 1, cv2.LINE_AA,
        )
    return panel


def draw_ledger(inv: dict[str, ShapeRow]) -> np.ndarray:
    panel = np.full((DISPLAY_HEIGHT, RIGHT_WIDTH, 3), 255, dtype=np.uint8)
    cv2.putText(panel, "Visual Ledger", (PADDING, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.95, (40,40,40), 2, cv2.LINE_AA)
    cv2.line(panel, (PADDING, 52), (RIGHT_WIDTH-PADDING, 52), (210,210,210), 1)

    y = 72
    for shape in SHAPE_ORDER:
        row = inv[shape]
        if row.count == 0 or row.thumbnail is None:
            continue
        if y + ROW_HEIGHT > DISPLAY_HEIGHT - PADDING:
            break

        t = _thumb(row.thumbnail)
        panel[y:y+THUMB_SIZE, PADDING:PADDING+THUMB_SIZE] = t

        tx = PADDING + THUMB_SIZE + 16
        cv2.putText(panel, shape, (tx, y+28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, LEDGER_BGR[shape], 2, cv2.LINE_AA)
        cv2.putText(panel, f"Count: {row.count}", (tx, y+62),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (30,30,30), 2, cv2.LINE_AA)
        cv2.line(panel, (PADDING, y+ROW_HEIGHT-8),
                 (RIGHT_WIDTH-PADDING, y+ROW_HEIGHT-8), (230,230,230), 1)
        y += ROW_HEIGHT

    if all(inv[s].count == 0 for s in SHAPE_ORDER):
        cv2.putText(panel, "Stabilizing…", (PADDING, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (160,160,160), 1, cv2.LINE_AA)
        cv2.putText(panel, "Hold camera steady", (PADDING, 155),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160,160,160), 1, cv2.LINE_AA)

    return panel


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def _run_threaded(source: str | int, using_yolo: bool) -> None:
    frame_queue: queue.Queue = queue.Queue(maxsize=FRAME_QUEUE_MAX)
    out_lock = threading.Lock()
    out_holder: list[PipelineOutput | None] = [None]
    stop_event = threading.Event()

    grabber = FrameGrabber(source, frame_queue)
    grabber.start()
    time.sleep(0.3)
    if not grabber.open_ok:
        stop_event.set()
        grabber.request_stop()
        grabber.join(timeout=1.0)
        raise SystemExit(
            f"Cannot open camera source: {source!r}\n"
            "• IP Webcam: start the app on your phone and confirm the URL in a browser.\n"
            "• Same Wi‑Fi as this machine; update SOURCE if the phone IP changed.\n"
            "• Or set SOURCE = 0 to use the built-in webcam."
        )

    worker = InferenceWorker(
        frame_queue, out_lock, out_holder, grabber, using_yolo, stop_event
    )
    worker.start()

    tracker = ShapeTracker()
    try:
        while True:
            with out_lock:
                payload = out_holder[0]

            if payload is None:
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
                continue

            parts: list[StablePart] = []
            for dets in payload.all_dets:
                parts = tracker.update(dets)
            inv = tracker.inventory(parts)
            display_frame = payload.frames[-1]

            cv2.imshow(
                WINDOW_NAME,
                np.hstack([
                    draw_feed(
                        display_frame, parts,
                        fps_capture=payload.fps_capture,
                        fps_infer=payload.fps_infer,
                        batch_used=payload.batch_used,
                        threaded=True,
                    ),
                    draw_ledger(inv),
                ]),
            )

            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        stop_event.set()
        grabber.request_stop()
        grabber.join(timeout=1.0)
        worker.join(timeout=1.0)
        cv2.destroyAllWindows()


def _run_single_threaded(source: str | int, using_yolo: bool) -> None:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(
            f"Cannot open camera source: {source!r}\n"
            "Check the IP address, port, and that phone & laptop share the same WiFi."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    tracker = ShapeTracker()
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        raw = detect_raw(frame)
        parts = tracker.update(raw)
        inv = tracker.inventory(parts)

        cv2.imshow(
            WINDOW_NAME,
            np.hstack([draw_feed(frame, parts), draw_ledger(inv)]),
        )

        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()


def main() -> None:
    # ── Camera source ──────────────────────────────────────────────────────
    # Laptop webcam (default):
    #   SOURCE = 0
    #
    # Android phone via "IP Webcam" app:
    #   SOURCE = "http://192.168.X.X:8080/video"
    #
    # iPhone via "EpocCam" or "Camo" (use virtual camera index after install):
    #   SOURCE = 1   (or whichever index the virtual camera occupies)
    # ──────────────────────────────────────────────────────────────────────
    SOURCE = "http://192.168.1.7:8080/video"
    # SOURCE = 0

    using_yolo = _load_yolo()
    mode = "YOLOv8 (trained model)" if using_yolo else "Classical CV (run train_yolo.py to upgrade)"
    pipeline = "threaded + batched" if USE_THREADING else "single-threaded"

    print(f"Visual ledger running — source: {SOURCE!r}. Press 'q' or ESC to quit.")
    print(f"Detection mode: {mode}")
    print(f"Pipeline: {pipeline} | BATCH_SIZE={BATCH_SIZE} | queue={FRAME_QUEUE_MAX}")

    if USE_THREADING:
        _run_threaded(SOURCE, using_yolo)
    else:
        _run_single_threaded(SOURCE, using_yolo)


if __name__ == "__main__":
    main()
