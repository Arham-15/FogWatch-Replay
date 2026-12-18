\# FogWatch Vehicle Detection Module



\## Overview

This module uses YOLO11n and ByteTrack to detect and track vehicles in video footage.



\## Supported Vehicles

\- Cars

\- Motorcycles

\- Buses

\- Trucks



\## Requirements

Install project dependencies from the repository root:



pip install -r requirements.txt



\## Run



python src/detector.py --input input.mp4 --output annotated.mp4 --report detections.json



\## Outputs

1\. Annotated MP4 video with vehicle labels, confidence scores and tracking IDs.

2\. JSON report containing:

&#x20;  - frame\_index

&#x20;  - time\_s

&#x20;  - label

&#x20;  - confidence

&#x20;  - bbox\_xyxy

&#x20;  - track\_id (when available)



\## Model

YOLO11n pretrained weights are downloaded automatically by Ultralytics if they are not present locally.



\## Configuration

\- Device: CPU

\- Confidence threshold: 0.25

\- Tracker: ByteTrack

\- Vehicle class IDs: 2, 3, 5, 7



\## Notes

\- Input and output videos retain the original frame rate and dimensions.

\- JSON timestamps are calculated from the source video frame rate.

\- Empty scenes produce a valid JSON report with an empty detections list.s
