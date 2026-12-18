import cv2
import numpy as np
import json
import sys

from pathlib import Path
from collections import deque
from src.fog import estimate_fog, classify_edge_density


def process_video(input_path, output_path):
    cap = cv2.VideoCapture(str(input_path))

    if not cap.isOpened():
        raise ValueError("Unable to open video")

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not np.isfinite(fps) or fps <= 0:
        cap.release()
        raise ValueError("Invalid video FPS")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    Path(output_path).parent.mkdir(
        parents=True, exist_ok=True
    )

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        writer.release()
        raise ValueError("Unable to create output video")

    densities = []
    recent = deque(maxlen=5)
    count = 0

    try:
        while True:
            success, frame = cap.read()

            if not success:
                break

            if count % 30 == 0:
                result = estimate_fog(frame)
                density = result["edge_density"]

                densities.append(density)
                recent.append(density)

                result = classify_edge_density(
                    float(np.median(recent))
                )

            level = result["fog_level"]
            score = result["fog_score"]

            colors = {
                "LOW": (0, 200, 0),
                "MODERATE": (0, 200, 255),
                "HIGH": (0, 0, 255),
                "UNCERTAIN": (180, 180, 180)
            }

            cv2.putText(
                frame,
                f"FogWatch | Detail loss: {score}/100",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, colors[level], 2
            )

            cv2.putText(
                frame,
                f"Visibility proxy: {level}",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, colors[level], 2
            )

            writer.write(frame)
            count += 1

    finally:
        cap.release()
        writer.release()

    if not densities:
        raise ValueError("No video frames were processed")

    summary = classify_edge_density(
        float(np.median(densities))
    )

    summary["frames_processed"] = count
    summary["output_video"] = str(output_path)

    return summary


if __name__ == "__main__":
    result = process_video(
        sys.argv[1],
        sys.argv[2]
    )

    print(json.dumps(result, indent=2))