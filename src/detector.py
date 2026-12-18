
import cv2
import json
import argparse
from ultralytics import YOLO


# COCO class IDs for the four vehicle categories
VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}


def detect_vehicles(input_path, output_path, report_path):

    # Load pretrained YOLO11n model
    model = YOLO("yolo11n.pt")

    # Open input video
    cap = cv2.VideoCapture(input_path)

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open input video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0 or width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("Invalid video properties.")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        output_path,
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Cannot create output video.")

    detections = []
    frame_index = 0

    print("Starting vehicle detection and tracking...")

    while True:

        success, frame = cap.read()

        if not success:
            break

        # Run YOLO with ByteTrack
        results = model.track(
            source=frame,
            device="cpu",
            conf=0.25,
            classes=list(VEHICLE_CLASSES.keys()),
            tracker="bytetrack.yaml",
            persist=True,
            verbose=False
        )

        for result in results:

            for box in result.boxes:

                class_id = int(box.cls[0])
                label = VEHICLE_CLASSES[class_id]
                confidence = float(box.conf[0])

                x1, y1, x2, y2 = map(
                    int, box.xyxy[0].tolist()
                )

                # Get tracking ID if available
                track_id = None

                if box.id is not None:
                    track_id = int(box.id[0])

                detection = {
                    "frame_index": frame_index,
                    "time_s": frame_index / fps,
                    "label": label,
                    "confidence": confidence,
                    "bbox_xyxy": [x1, y1, x2, y2]
                }

                if track_id is not None:
                    detection["track_id"] = track_id

                detections.append(detection)

                # Draw bounding box
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                # Draw label, confidence and tracking ID
                text = f"{label} ID:{track_id} {confidence:.2f}"

                cv2.putText(
                    frame,
                    text,
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

        writer.write(frame)

        frame_index += 1

        print(f"Processed frame: {frame_index}", end="\r")

    cap.release()
    writer.release()

    # Save JSON report
    report = {
        "detections": detections
    }

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n\nDetection and tracking completed!")
    print(f"Frames processed: {frame_index}")
    print(f"Vehicles detected: {len(detections)}")
    print(f"Annotated video saved: {output_path}")
    print(f"JSON report saved: {report_path}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="FogWatch Replay Vehicle Detector"
    )

    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", required=True)

    args = parser.parse_args()

    detect_vehicles(
        args.input,
        args.output,
        args.report
    )
