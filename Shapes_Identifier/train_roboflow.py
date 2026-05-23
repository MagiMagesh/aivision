"""
Train YOLOv8 using the Roboflow export in roboflow_yolo/
(already split into train / valid / test — no yolo_dataset copy needed)

Usage:
    python3 train_roboflow.py
"""
from __future__ import annotations

import shutil
from pathlib import Path

import yaml

ROBOFLOW_DIR = Path("roboflow_yolo")
DATA_YAML    = ROBOFLOW_DIR / "data.yaml"
MODEL        = "yolov8s.pt"
EPOCHS       = 80
IMG_SIZE     = 640
BATCH        = 8


def fix_data_yaml() -> Path:
    """Ensure data.yaml has correct paths and class names."""
    root = ROBOFLOW_DIR.resolve()
    config = {
        "path":  str(root),
        "train": "train/images",
        "val":   "valid/images",
        "test":  "test/images",
        "nc":    4,
        "names": ["Circle", "Square", "Triangle", "Hexagon"],
    }
    DATA_YAML.write_text(yaml.dump(config, default_flow_style=False))
    return DATA_YAML


def main() -> None:
    if not (ROBOFLOW_DIR / "train" / "images").exists():
        raise SystemExit(f"Missing {ROBOFLOW_DIR}/train/images — check Roboflow export.")

    n_train = len(list((ROBOFLOW_DIR / "train" / "images").glob("*")))
    n_val   = len(list((ROBOFLOW_DIR / "valid" / "images").glob("*")))
    n_test  = len(list((ROBOFLOW_DIR / "test" / "images").glob("*")))

    print("── Roboflow dataset ────────────────────────────────────────────")
    print(f"   Train : {n_train} images")
    print(f"   Valid : {n_val}   images")
    print(f"   Test  : {n_test}  images")
    print("   (Roboflow already split these — better hexagon balance in valid)\n")

    yaml_path = fix_data_yaml()
    print(f"   data.yaml → {yaml_path.resolve()}\n")

    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit("Run: pip install ultralytics")

    print(f"── Training YOLOv8 ({MODEL}) ────────────────────────────────────")
    model = YOLO(MODEL)
    model.train(
        data=str(yaml_path),
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH,
        name="shape_detector_roboflow",
        exist_ok=True,
        verbose=True,
    )

    best = Path("runs/detect/shape_detector_roboflow/weights/best.pt")
    if best.exists():
        shutil.copy(best, Path("best.pt"))
        print(f"\n── Done ──────────────────────────────────────────────────────")
        print(f"   best.pt → {Path('best.pt').resolve()}")
        print(f"\nRun:  python3 visual_ledger.py\n")
    else:
        print("\nCheck runs/detect/shape_detector_roboflow/weights/")


if __name__ == "__main__":
    main()
