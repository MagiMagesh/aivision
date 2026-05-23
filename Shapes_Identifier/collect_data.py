"""
Local data collection for YOLOv8 training — no Roboflow, no internet.

HOW TO USE
──────────
1. Place ONLY ONE shape in front of the camera (one piece per capture is best).
2. Wait for a tight GREEN box around that piece only.
3. Press C / S / T / H — saves full frame + tight label box (YOLO standard).
4. Press Q to quit.

The saved .jpg is always the full camera frame — that is correct for YOLO.
What matters is the green box: that becomes the label in the .txt file.

Keys:  C=Circle  S=Square  T=Triangle  H=Hexagon  Q=quit
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

SOURCE = "http://192.168.1.6:8080/video"
# SOURCE = 0

FRAMES_PER_PRESS   = 15
CAPTURE_INTERVAL_S = 0.08
MIN_AREA           = 400
MAX_AREA           = 200_000
MIN_SATURATION     = 60
MIN_VALUE          = 55
MAX_BOX_FRAC       = 0.45   # reject box if wider/taller than 45% of image

CLASSES = {
    ord("c"): ("Circle",   0),
    ord("s"): ("Square",   1),
    ord("t"): ("Triangle", 2),
    ord("h"): ("Hexagon",  3),
}

IMG_DIR = Path("dataset/images")
LBL_DIR = Path("dataset/labels")
IMG_DIR.mkdir(parents=True, exist_ok=True)
LBL_DIR.mkdir(parents=True, exist_ok=True)


def build_mask(frame: np.ndarray) -> np.ndarray:
    blur = cv2.GaussianBlur(frame, (5, 5), 0)
    hsv  = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    plastic   = cv2.inRange(hsv, np.array([0, MIN_SATURATION, MIN_VALUE]),
                                 np.array([180, 255, 255]))
    cardboard = cv2.inRange(hsv, np.array([5, 10, 90]), np.array([30, 70, 230]))
    mask = plastic & ~cardboard
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    return mask


def get_boxes(frame: np.ndarray) -> tuple[list[tuple[int, int, int, int]], np.ndarray]:
    """All detected boxes + mask. Use pick_best_box() for saving."""
    H, W = frame.shape[:2]
    mask = build_mask(frame)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[tuple[int, int, int, int]] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if not (MIN_AREA <= area <= MAX_AREA):
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        if max(w, h) / max(1, min(w, h)) > 5.0:
            continue
        boxes.append((x, y, w, h))
    return boxes, mask


def pick_best_box(boxes: list[tuple[int, int, int, int]],
                  frame_w: int, frame_h: int) -> tuple[tuple[int, int, int, int] | None, str]:
    """
  For single-shape collection: keep only the largest valid box.
  Reject boxes that cover too much of the frame (merged blob / background).
    """
    if not boxes:
        return None, "No object detected — move piece into view"

    x, y, w, h = max(boxes, key=lambda b: b[2] * b[3])
    if w / frame_w > MAX_BOX_FRAC or h / frame_h > MAX_BOX_FRAC:
        return None, (
            f"Box too large ({w}x{h}) — mask merged objects or background. "
            "Use ONE piece on plain background"
        )
    pct = int(100 * w * h / (frame_w * frame_h))
    return (x, y, w, h), f"OK — object covers ~{pct}% of frame (good)"


def yolo_line(box: tuple[int, int, int, int], class_id: int,
              img_w: int, img_h: int) -> str:
    x, y, w, h = box
    cx = (x + w / 2) / img_w
    cy = (y + h / 2) / img_h
    return f"{class_id} {cx:.6f} {cy:.6f} {w/img_w:.6f} {h/img_h:.6f}"


def save_sample(frame: np.ndarray, box: tuple[int, int, int, int],
                class_id: int, sample_id: str) -> None:
    """Save full frame + ONE tight label box (YOLO training format)."""
    H, W = frame.shape[:2]
    cv2.imwrite(str(IMG_DIR / f"{sample_id}.jpg"), frame)
    (LBL_DIR / f"{sample_id}.txt").write_text(yolo_line(box, class_id, W, H))


def draw_overlay(frame: np.ndarray,
                 all_boxes: list[tuple[int, int, int, int]],
                 save_box: tuple[int, int, int, int] | None,
                 mask: np.ndarray,
                 status: str,
                 counts: dict[str, int]) -> np.ndarray:
    vis = frame.copy()
    H, W = frame.shape[:2]

    # faint boxes for other blobs (not saved)
    for (x, y, w, h) in all_boxes:
        if save_box and (x, y, w, h) == save_box:
            continue
        cv2.rectangle(vis, (x, y), (x + w, y + h), (80, 80, 80), 1)

    if save_box:
        x, y, w, h = save_box
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 3)
        cv2.putText(vis, "SAVED LABEL", (x, max(20, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2, cv2.LINE_AA)

    cv2.rectangle(vis, (0, 0), (W, 70), (20, 20, 20), -1)
    cv2.putText(vis, status, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 230, 255), 1, cv2.LINE_AA)
    cv2.putText(vis, "Full frame saved; green box = YOLO label", (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)

    mh, mw = H // 4, W // 4
    vis[0:mh, W - mw:W] = cv2.resize(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), (mw, mh))

    y_off = H - 16
    summary = "  |  ".join(f"{n}: {c}" for n, c in counts.items())
    cv2.putText(vis, summary, (10, y_off),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    return vis


def main() -> None:
    cap = cv2.VideoCapture(SOURCE)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera: {SOURCE!r}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    counts: dict[str, int] = {name: 0 for name, _ in CLASSES.values()}
    sample_index = int(time.time())

    print("\n── Data Collector ──────────────────────────────────────────────")
    print(" Put ONE piece in view. Green thick box = what gets labelled.")
    print(" Full camera image is saved on purpose (YOLO needs that).")
    print(" C=Circle  S=Square  T=Triangle  H=Hexagon  Q=quit\n")

    status = "Ready — one piece in view, then press C / S / T / H"

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        H, W = frame.shape[:2]
        all_boxes, mask = get_boxes(frame)
        save_box, hint = pick_best_box(all_boxes, W, H)
        status_line = hint if save_box else hint
        vis = draw_overlay(frame, all_boxes, save_box, mask, status_line, counts)
        cv2.imshow("Data Collector", vis)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break

        if key in CLASSES:
            class_name, class_id = CLASSES[key]
            if save_box is None:
                status = f"Cannot capture {class_name}: {hint}"
                continue

            print(f"Capturing {FRAMES_PER_PRESS} x {class_name} (tight box only)...")
            captured = 0
            while captured < FRAMES_PER_PRESS:
                ok, frame = cap.read()
                if not ok:
                    break
                H, W = frame.shape[:2]
                all_boxes, mask = get_boxes(frame)
                box, _ = pick_best_box(all_boxes, W, H)
                if box is None:
                    vis = draw_overlay(frame, all_boxes, None, mask,
                                       f"Lost object — {captured}/{FRAMES_PER_PRESS}", counts)
                    cv2.imshow("Data Collector", vis)
                    cv2.waitKey(1)
                    time.sleep(CAPTURE_INTERVAL_S)
                    continue

                sid = f"{class_name}_{sample_index:06d}"
                save_sample(frame, box, class_id, sid)
                counts[class_name] += 1
                sample_index += 1
                captured += 1

                vis = draw_overlay(frame, all_boxes, box, mask,
                                   f"Capturing {class_name} {captured}/{FRAMES_PER_PRESS}", counts)
                cv2.imshow("Data Collector", vis)
                cv2.waitKey(1)
                time.sleep(CAPTURE_INTERVAL_S)

            status = f"Done {class_name}: {counts[class_name]} total. Next key or Q"
            print(f"  ✓ {class_name}: {counts[class_name]} frames")

    cap.release()
    cv2.destroyAllWindows()

    print("\n── Summary ─────────────────────────────────────────────────────")
    for name, c in counts.items():
        print(f"  {name:<10} {c:>4} frames")
    print(f"\n  Images → {IMG_DIR.resolve()}")
    print(f"  Labels → {LBL_DIR.resolve()}")
    print("\nRun:  python3 train_yolo.py\n")


if __name__ == "__main__":
    main()
