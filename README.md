
# FogWatch Replay - Video Enhancement

## About
This project enhances video contrast using OpenCV and CLAHE.

## Technology Used
- Python
- OpenCV
- CLAHE (Contrast Limited Adaptive Histogram Equalization)

## How to Install
Install the required package:

pip install -r requirements.txt

## How to Run
Use the following command:

python enhance.py --input input.mp4 --output output.mp4

## Adjust Enhancement Strength
The default CLAHE clip limit is 3.0.

You can change it using:

python enhance.py --input input.mp4 --output output.mp4 --clip-limit 3.5

## Tested Videos
- Video 1: 1920x1080, 30 FPS, 195 frames
- Video 2: 2160x3840, 25 FPS, 374 frames
- Video 3: 2160x3840, 59.94 FPS, 1012 frames

All three videos were processed successfully.
