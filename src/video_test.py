import cv2
import numpy as np
from pathlib import Path
from src.fog import estimate_fog, classify_edge_density

for path in sorted(Path("data").glob("*.mp4")):

    cap = cv2.VideoCapture(str(path))
    densities = []
    count = 0

    while True:
        success, frame = cap.read()

        if not success:
            break

        if count % 30 == 0:
            result = estimate_fog(frame)
            densities.append(result["edge_density"])

        count += 1

    cap.release()

    if densities:
        median_density = float(np.median(densities))
        result = classify_edge_density(median_density)

        print(f"\nVideo: {path.name}")
        print(f"Fog score: {result['fog_score']}")
        print(f"Level: {result['fog_level']}")