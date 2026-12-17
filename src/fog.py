import cv2
import numpy as np

# Median edge density from our three clear clips
CLEAR_REFERENCE = 4.13


def classify_edge_density(density):
    score = float(np.clip(
        (1 - density / CLEAR_REFERENCE) * 100,
        0, 100
    ))

    if density >= 3.25:
        level = "LOW"
    elif density > 3.0:
        level = "UNCERTAIN"
    elif score >= 60:
        level = "HIGH"
    else:
        level = "MODERATE"

    return {
        "fog_score": round(score, 2),
        "fog_level": level,
        "edge_density": round(density, 2)
    }


def estimate_fog(frame):
    frame = cv2.resize(frame, (640, 360))

    # Distant road region
    roi = frame[108:216, 96:544]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    edges = cv2.Canny(gray, 50, 150)

    density = float(np.mean(edges > 0) * 100)

    return classify_edge_density(density)