import cv2
import numpy as np
from pathlib import Path

for path in sorted(Path("data").glob("*.mp4")):
    cap = cv2.VideoCapture(str(path))
    results = []
    i = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if i % 30 == 0:
            frame = cv2.resize(frame, (640, 360))

            # Distant road region
            roi = frame[108:216, 96:544]

            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            edges = cv2.Canny(gray, 50, 150)

            results.append([
                np.std(gray),
                np.mean(edges > 0) * 100,
                np.mean(hsv[:, :, 1])
            ])

        i += 1

    cap.release()

    if results:
        contrast, edges, saturation = np.median(
            results, axis=0
        )

        print(f"\n{path.name}")
        print(f"Contrast: {contrast:.2f}")
        print(f"Edge density: {edges:.2f}%")
        print(f"Saturation: {saturation:.2f}")