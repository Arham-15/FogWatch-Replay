import cv2
import numpy as np
import json
import sys

from pathlib import Path
from collections import deque
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.fog import estimate_fog, classify_edge_density
from src.enhancement import enhance_frame
from src.vehicle_tracker import VehicleTracker


def process_video(
    input_path: str | Path,
    output_path: str | Path,
    enhanced_output_path: str | Path | None = None,
) -> dict[str, Any]:

    cap = cv2.VideoCapture(str(input_path))

    if not cap.isOpened():
        raise ValueError("Unable to open video")

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not np.isfinite(fps) or fps <= 0:
        cap.release()
        raise ValueError("Invalid video FPS")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        cap.release()
        raise ValueError("Invalid video dimensions")

    Path(output_path).parent.mkdir(
        parents=True, exist_ok=True
    )

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width * 2, height)
    )

    if not writer.isOpened():
        cap.release()
        raise ValueError("Unable to create output video")

    enhanced_writer = None
    if enhanced_output_path is not None:
        enhanced_output_path = Path(enhanced_output_path)
        enhanced_output_path.parent.mkdir(parents=True, exist_ok=True)
        enhanced_writer = cv2.VideoWriter(
            str(enhanced_output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height)
        )
        if not enhanced_writer.isOpened():
            cap.release()
            writer.release()
            raise ValueError("Unable to create enhanced-only output video")

    densities = []
    recent = deque(maxlen=5)
    count = 0

    colors = {
        "LOW": (0, 220, 0),
        "MODERATE": (0, 200, 255),
        "HIGH": (0, 0, 255),
        "UNCERTAIN": (180, 180, 180)
    }

    try:
        tracker = VehicleTracker()
        while True:

            success, frame = cap.read()

            if not success:
                break

            # Fog estimation on original footage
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

            # Video enhancement
            enhanced = enhance_frame(frame)

            # Vehicle detection and tracking
            annotated, vehicles = tracker.process_frame(
                frame, enhanced
            )

            original = frame.copy()

            # Create header backgrounds
            for image in (original, annotated):

                overlay = image.copy()

                cv2.rectangle(
                    overlay,
                    (0, 0),
                    (width, 120),
                    (20, 20, 20),
                    -1
                )

                cv2.addWeighted(
                    overlay, 0.75,
                    image, 0.25,
                    0, image
                )

            # Original footage information
            cv2.putText(
                original,
                "FOGWATCH | ORIGINAL",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255, 255, 255), 2
            )

            cv2.putText(
                original,
                f"Detail loss: {score}/100",
                (20, 72),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, colors[level], 2
            )

            cv2.putText(
                original,
                f"Fog level: {level}",
                (20, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, colors[level], 2
            )

            # Enhanced footage information
            cv2.putText(
                annotated,
                "FOGWATCH | ENHANCED",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255, 255, 255), 2
            )

            cv2.putText(
                annotated,
                f"Vehicles in frame: {vehicles}",
                (20, 72),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 0), 2
            )

            cv2.putText(
                annotated,
                f"Track IDs seen: {len(tracker.track_ids)}",
                (20, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 220, 0), 2
            )

            if enhanced_writer is not None:
                enhanced_writer.write(annotated)

            # Combine original and enhanced footage
            combined = np.hstack(
                (original, annotated)
            )

            cv2.line(
                combined,
                (width, 0),
                (width, height - 1),
                (255, 255, 255),
                2
            )

            writer.write(combined)
            count += 1

            if count % 100 == 0:
                print(f"Processed {count} frames")

    finally:
        cap.release()
        writer.release()
        if enhanced_writer is not None:
            enhanced_writer.release()

    if not densities:
        raise ValueError("No video frames were processed")

    # Generate combined analysis report
    summary = classify_edge_density(
        float(np.median(densities))
    )

    summary["frames_processed"] = count
    summary["total_detections"] = tracker.total_detections
    summary["unique_track_ids"] = len(tracker.track_ids)
    summary["output_video"] = str(output_path)

    return summary


if __name__ == "__main__":
    result = process_video(
        sys.argv[1],
        sys.argv[2]
    )

    print(json.dumps(result, indent=2))