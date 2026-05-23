"""
Real-time object counter using webcam, OpenCV contour detection.
Press 'q' or ESC to quit.
"""

import cv2
import numpy as np

# Tune these for your objects and lighting
MIN_AREA = 500          # ignore small noise blobs (pixels²)
BLUR_KERNEL = (9, 9)    # Gaussian blur kernel size (odd numbers)
THRESH_VALUE = 120      # binary threshold (0–255); adjust if needed
MORPH_KERNEL = (5, 5)   # optional cleanup after threshold


def preprocess(frame: np.ndarray) -> np.ndarray:
    """Grayscale → blur → threshold → morphology for cleaner contours."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, BLUR_KERNEL, 0)
    _, thresh = cv2.threshold(
        blurred, THRESH_VALUE, 255, cv2.THRESH_BINARY_INV
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, MORPH_KERNEL)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    return thresh


def count_objects(thresh: np.ndarray) -> tuple[int, list]:
    """Return count and list of valid contours."""
    contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    valid = [c for c in contours if cv2.contourArea(c) >= MIN_AREA]
    return len(valid), valid


def main() -> None:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit(
            "Could not open webcam. Check permissions and that no other app is using it."
        )

    print("Object counter running. Press 'q' or ESC to quit.")
    print(f"Adjust MIN_AREA ({MIN_AREA}) and THRESH_VALUE ({THRESH_VALUE}) in counter.py if needed.")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Failed to read frame from webcam.")
            break

        thresh = preprocess(frame)
        count, contours = count_objects(thresh)

        for contour in contours:
            cv2.drawContours(frame, [contour], -1, (0, 255, 0), 2)
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 1)

        label = f"Count: {count}"
        cv2.putText(
            frame,
            label,
            (10, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow("Object Counter", frame)
        cv2.imshow("Threshold (debug)", thresh)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
