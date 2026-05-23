"""
Local YOLOv8 training — no cloud, no Roboflow.

Run AFTER collect_data.py has saved enough frames.
Recommended minimum: 40 frames per shape class.

Usage:
    python3 train_yolo.py
"""
from __future__ import annotations

import random
import shutil
from pathlib import Path

import yaml

# ── settings ─────────────────────────────────────────────────────────────────
DATASET_DIR = Path("dataset")
OUTPUT_DIR  = Path("yolo_dataset")
MODEL       = "yolov8s.pt"      # small = better accuracy than nano, still fast on CPU
EPOCHS      = 80
IMG_SIZE    = 640
BATCH       = 8                  # lower to 4 if you see memory errors
VAL_SPLIT   = 0.2               # 20 % for validation

CLASSES = ["Circle", "Square", "Triangle", "Hexagon"]


# ─────────────────────────────────────────────────────────────────────────────

def split_dataset() -> tuple[int, int]:
    """Shuffle & copy images+labels into train/ and val/ folders."""
    # Always start clean — old data from previous runs causes inflated val counts
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
        print(f"   Cleared old {OUTPUT_DIR}/ for a fresh split.")

    for split in ("train", "val"):
        (OUTPUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    images = sorted((DATASET_DIR / "images").glob("*.jpg"))
    if not images:
        raise SystemExit(
            "No images found in dataset/images/\n"
            "Run  python3 collect_data.py  first."
        )

    random.shuffle(images)
    n_val   = max(1, int(len(images) * VAL_SPLIT))
    val_set = set(img.stem for img in images[:n_val])

    n_train = n_val_copied = 0
    for img_path in images:
        lbl_path = DATASET_DIR / "labels" / (img_path.stem + ".txt")
        if not lbl_path.exists():
            continue   # skip images without labels

        split = "val" if img_path.stem in val_set else "train"
        shutil.copy(img_path,  OUTPUT_DIR / "images" / split / img_path.name)
        shutil.copy(lbl_path,  OUTPUT_DIR / "labels" / split / lbl_path.name)
        if split == "train":
            n_train += 1
        else:
            n_val_copied += 1

    return n_train, n_val_copied


def write_yaml() -> Path:
    yaml_path = OUTPUT_DIR / "data.yaml"
    config = {
        "path":  str(OUTPUT_DIR.resolve()),
        "train": "images/train",
        "val":   "images/val",
        "nc":    len(CLASSES),
        "names": CLASSES,
    }
    yaml_path.write_text(yaml.dump(config, default_flow_style=False))
    return yaml_path


def train(yaml_path: Path) -> None:
    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit(
            "ultralytics not installed.\n"
            "Run:  pip install ultralytics"
        )

    print(f"\n── Training YOLOv8 ({MODEL}) ────────────────────────────────────")
    print(f"   Epochs   : {EPOCHS}")
    print(f"   Img size : {IMG_SIZE}")
    print(f"   Batch    : {BATCH}")
    print(f"   Classes  : {CLASSES}\n")

    model = YOLO(MODEL)
    results = model.train(
        data    = str(yaml_path),
        epochs  = EPOCHS,
        imgsz   = IMG_SIZE,
        batch   = BATCH,
        name    = "shape_detector",
        exist_ok= True,
        verbose = True,
    )

    # Find the best weights file
    best = Path("runs/detect/shape_detector/weights/best.pt")
    if best.exists():
        dest = Path("best.pt")
        shutil.copy(best, dest)
        print(f"\n── Training complete ─────────────────────────────────────────")
        print(f"   Best weights → {dest.resolve()}")
        print(f"\nRun next:  python3 visual_ledger.py")
        print(f"(The ledger will auto-load best.pt if it exists)\n")
    else:
        print("\nTraining finished. Check runs/detect/shape_detector/weights/")


def main() -> None:
    print("── Preparing dataset ─────────────────────────────────────────────")
    n_train, n_val = split_dataset()
    print(f"   Train : {n_train} images")
    print(f"   Val   : {n_val}   images")

    if n_train < 10:
        print("\nWARNING: Very few training images. Collect more with collect_data.py")
        print("Recommended: at least 40 frames per class.\n")

    yaml_path = write_yaml()
    print(f"   data.yaml → {yaml_path.resolve()}\n")

    train(yaml_path)


if __name__ == "__main__":
    main()
