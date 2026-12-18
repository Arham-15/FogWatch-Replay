import cv2
import argparse

# Get input and output video names
parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--clip-limit", type=float, default=3.0)
args = parser.parse_args()

# Open original video
cap = cv2.VideoCapture(args.input)

if not cap.isOpened():
    print("Error: Cannot open input video")
    exit()

# Get video information
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Create output video
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(args.output, fourcc, fps, (width, height))

if not out.isOpened():
    print("Error: Cannot create output video")
    cap.release()
    exit()

# Create CLAHE for contrast enhancement
clahe = cv2.createCLAHE(
    clipLimit=args.clip_limit,
    tileGridSize=(8, 8)
)

frame_count = 0

# Process video frame by frame
while True:
    ret, frame = cap.read()

    if not ret:
        break

    # Convert BGR to LAB colour space
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)

    # Separate brightness and colour channels
    l, a, b = cv2.split(lab)

    # Apply contrast enhancement to brightness
    enhanced_l = clahe.apply(l)

    # Combine channels again
    enhanced_lab = cv2.merge((enhanced_l, a, b))

    # Convert back to normal colour format
    enhanced_frame = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)

    # Save enhanced frame
    out.write(enhanced_frame)
    frame_count += 1

cap.release()
out.release()

print("Enhancement completed!")
print("Total frames processed:", frame_count)
print("Output saved at:", args.output)
