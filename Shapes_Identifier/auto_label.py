"""
Auto-labeller: reads images from shapes_image/, detects objects with the
HSV mask, and writes YOLO-format .txt label files into dataset/images/ and
dataset/labels/ — ready for train_yolo.py.

Filename → class mapping:
  circle* → 0  (Circle)
  sqr*    → 1  (Square)
  tri*    → 2  (Triangle)
  hex*    → 3  (Hexagon)

Usage:
    python3 auto_label.py
Then:
    python3 train_yolo.py
"""
from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np

SOURCE_DIR = Path("shapes_image")
IMG_OUT    = Path("dataset/images")
LBL_OUT    = Path("dataset/labels")

IMG_OUT.mkdir(parents=True, exist_ok=True)
LBL_OUT.mkdir(parents=True, exist_ok=True)

# Map filename prefix → (display name, class id)
PREFIX_MAP = {
    "circle": ("Circle",   0),
    "sqr":    ("Square",   1),
    "tri":    ("Triangle", 2),
    "hex":    ("Hexagon",  3),
}

MIN_AREA       = 500
MAX_AREA       = 200_000   # generous for still photos (larger than webcam crops)
MIN_SATURATION = 100
MIN_VALUE      = 80


def detect_class(stem: str) -> tuple[str, int] | None:
    """Return (class_name, class_id) from the filename stem, or None."""
    stem_lower = stem.lower()
    for prefix, info in PREFIX_MAP.items():
        if stem_lower.startswith(prefix):
            return info
    return None


def build_mask(img: np.ndarray) -> np.ndarray:
    blur = cv2.GaussianBlur(img, (7, 7), 0)
    hsv  = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

    plastic   = cv2.inRange(hsv, np.array([0, MIN_SATURATION, MIN_VALUE]),
                                 np.array([180, 255, 255]))
    cardboard = cv2.inRange(hsv, np.array([5, 20, 60]),  np.array([30, 140, 220]))
    dark      = cv2.inRange(hsv, np.array([0,  0,  0]),  np.array([180, 255, 75]))

    mask = plastic & ~cardboard & ~dark
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=3)
    return mask


def get_boxes(img: np.ndarray) -> list[tuple[int, int, int, int]]:
    mask = build_mask(img)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in cnts:
        area = cv2.contourArea(cnt)
        if not (MIN_AREA <= area <= MAX_AREA):
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        if max(w, h) / max(1, min(w, h)) > 4.0:
            continue
        boxes.append((x, y, w, h))
    return boxes


def to_yolo(box: tuple[int,int,int,int], W: int, H: int, cls: int) -> str:
    x, y, w, h = box
    cx = (x + w / 2) / W
    cy = (y + h / 2) / H
    return f"{cls} {cx:.6f} {cy:.6f} {w/W:.6f} {h/H:.6f}"


def preview_and_confirm(img: np.ndarray, boxes: list, name: str,
                        class_name: str) -> list[tuple[int,int,int,int]]:
    """
    Show the image with detected boxes. The user can:
      SPACE / ENTER — accept all boxes
      A             — accept all (same as space)
      S             — skip this image (no label saved)
      Q             — quit the labeller
    Returns the accepted boxes, or [] to skip, or None to quit.
    """
    vis = img.copy()
    H, W = img.shape[:2]
    for (x, y, w, h) in boxes:
        cv2.rectangle(vis, (x, y), (x+w, y+h), (0, 255, 0), 2)

    # Status bar
    cv2.rectangle(vis, (0, 0), (W, 56), (20, 20, 20), -1)
    cv2.putText(vis, f"{name}  [{class_name}]  {len(boxes)} box(es) detected",
                (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 1, cv2.LINE_AA)
    cv2.putText(vis, "SPACE=accept   S=skip   Q=quit",
                (8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1, cv2.LINE_AA)

    # Fit large images to screen
    max_dim = 900
    scale = min(max_dim / W, max_dim / H, 1.0)
    disp = cv2.resize(vis, (int(W*scale), int(H*scale)))
    cv2.imshow("Auto Labeller — preview", disp)

    while True:
        key = cv2.waitKey(0) & 0xFF
        if key in (ord(" "), 13, ord("a")):   # accept
            return boxes
        if key == ord("s"):                    # skip
            return []
        if key in (ord("q"), 27):             # quit
            return None                        # sentinel
    return boxes


def main() -> None:
    images = sorted(SOURCE_DIR.glob("*.jpeg")) + sorted(SOURCE_DIR.glob("*.jpg")) \
           + sorted(SOURCE_DIR.glob("*.png"))

    if not images:
        raise SystemExit(f"No images found in {SOURCE_DIR}/")

    stats: dict[str, int] = {n: 0 for n, _ in PREFIX_MAP.values()}
    skipped = no_det = 0

    print(f"\nFound {len(images)} images in {SOURCE_DIR}/")
    print("Preview each image — SPACE=accept  S=skip  Q=quit\n")

    for img_path in images:
        info = detect_class(img_path.stem)
        if info is None:
            print(f"  [SKIP] {img_path.name} — unknown prefix, rename to circle/sqr/tri/hex*")
            skipped += 1
            continue

        class_name, class_id = info
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"  [ERROR] Could not read {img_path.name}")
            continue

        H, W = img.shape[:2]
        boxes = get_boxes(img)

        if not boxes:
            # Fallback: use the whole image as one bounding box
            print(f"  [WARN]  {img_path.name} — no objects detected by mask, "
                  "using full-image box. Press SPACE to accept or S to skip.")
            boxes = [(10, 10, W - 20, H - 20)]

        result = preview_and_confirm(img, boxes, img_path.name, class_name)

        if result is None:          # user pressed Q
            print("\nQuit — labelling stopped early.")
            break

        if not result:              # user pressed S
            print(f"  [SKIP] {img_path.name}")
            skipped += 1
            continue

        # ── Save image + label ──────────────────────────────────────────────
        out_stem = img_path.stem.replace(" ", "_")
        out_img  = IMG_OUT / (out_stem + ".jpg")
        out_lbl  = LBL_OUT / (out_stem + ".txt")

        cv2.imwrite(str(out_img), img)
        lines = [to_yolo(b, W, H, class_id) for b in result]
        out_lbl.write_text("\n".join(lines))

        stats[class_name] += 1
        print(f"  [OK]   {img_path.name} → {class_name}  ({len(result)} box(es))")

    cv2.destroyAllWindows()

    total = sum(stats.values())
    print("\n── Labelling Summary ───────────────────────────────────────────")
    for cname, cnt in stats.items():
        bar = "█" * cnt
        print(f"  {cname:<10} {cnt:>3} images  {bar}")
    print(f"  Skipped    {skipped}")
    print(f"  Total      {total} labelled\n")

    if total == 0:
        print("Nothing labelled — check your images and try again.")
        return

    low = [n for n, c in stats.items() if 0 < c < 20]
    if low:
        print(f"WARNING: {', '.join(low)} have fewer than 20 images.")
        print("Consider adding more photos for better accuracy.\n")

    print(f"  Images saved → {IMG_OUT.resolve()}")
    print(f"  Labels saved → {LBL_OUT.resolve()}")
    print("\nRun next:  python3 train_yolo.py\n")


if __name__ == "__main__":
    main()
