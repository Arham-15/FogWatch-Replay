import cv2
from ultralytics import YOLO
from src.detector import VEHICLE_CLASSES


class VehicleTracker:

    def __init__(self):
        self.model = YOLO("yolo11n.pt")
        self.track_ids = set()
        self.total_detections = 0

    def process_frame(self, original, enhanced):

        results = self.model.track(
            source=original,
            device="cpu",
            conf=0.25,
            classes=list(VEHICLE_CLASSES.keys()),
            tracker="bytetrack.yaml",
            persist=True,
            verbose=False
        )

        annotated = enhanced.copy()
        frame_count = 0

        for result in results:
            for box in result.boxes:

                class_id = int(box.cls[0])
                label = VEHICLE_CLASSES[class_id]
                confidence = float(box.conf[0])

                x1, y1, x2, y2 = map(
                    int, box.xyxy[0].tolist()
                )

                track_id = None

                if box.id is not None:
                    track_id = int(box.id[0])
                    self.track_ids.add(track_id)

                frame_count += 1
                self.total_detections += 1

                cv2.rectangle(
                    annotated,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                text = f"{label} {confidence:.2f}"

                if track_id is not None:
                    text = f"ID:{track_id} {text}"

                cv2.putText(
                    annotated,
                    text,
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2
                )

        return annotated, frame_count