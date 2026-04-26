from pyexpat import features
from unittest import result

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time
import threading
from typing import Optional, Tuple
import csv

class AsyncResultBuffer:
    def __init__(self):
        self._lock = threading.Lock()
        self._landmarks = None
        self._handedness = None

    def update(self, result: vision.HandLandmarkerResult):
        with self._lock:
            self._landmarks = result.hand_landmarks
            self._handedness = result.handedness

    def get(self) -> Tuple[Optional[list], Optional[list]]:
        with self._lock:
            return self._landmarks, self._handedness

result_buffer = AsyncResultBuffer()

def save_data(features, label):
    with open("gesture_data.csv", "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(features + [label])

def setup_landmarker(model_path: str) -> vision.HandLandmarker:
    """Creates and configures the HandLandmarker with LIVE_STREAM mode."""
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.LIVE_STREAM,
        num_hands=2,
        result_callback=on_detection_result
    )
    return vision.HandLandmarker.create_from_options(options)

def on_detection_result(result: vision.HandLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
    result_buffer.update(result)

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),          # Thumb
    (2, 5), (5, 6), (6, 7), (7, 8),          # Index
    (9, 10), (10, 11), (11, 12),             # Middle
    (13, 14), (14, 15), (15, 16),            # Ring
    (0,17), (17, 18), (18, 19), (19, 20),    # Pinky
    (5, 9), (9, 13), (13, 17)                # Palm
)

def draw_hand_overlay(frame: cv2.Mat) -> cv2.Mat:
    """Renders landmarks, skeleton connections, and handedness labels."""
    landmarks, handedness = result_buffer.get()
    if not landmarks:
        return frame

    h, w, _ = frame.shape
    for idx, hand_landmarks in enumerate(landmarks):
        label = handedness[idx][0].category_name if handedness and idx < len(handedness) else "Unknown"

        # Draw skeleton lines
        for i, j in HAND_CONNECTIONS:
            if i < len(hand_landmarks) and j < len(hand_landmarks):
                pt1 = (int(hand_landmarks[i].x * w), int(hand_landmarks[i].y * h))
                pt2 = (int(hand_landmarks[j].x * w), int(hand_landmarks[j].y * h))
                cv2.line(frame, pt1, pt2, (121, 22, 76), 2)

        # Draw landmark points
        for lm in hand_landmarks:
            cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 4, (250, 44, 250), -1)

        # Add handedness label near wrist (landmark 0)
        wx, wy = int(hand_landmarks[0].x * w), int(hand_landmarks[0].y * h)
        cv2.putText(frame, label, (wx - 20, wy - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    return frame


def run_detection_loop(landmarker: vision.HandLandmarker):
    """Captures webcam frames and feeds them to the landmarker."""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("❌ Failed to open webcam")

    print("✅ Press 'q' to quit")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Convert BGR (OpenCV) → RGB (MediaPipe)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int(time.time() * 1000)

        # Non-blocking detection
        landmarker.detect_async(mp_image, timestamp_ms)

        # Render & display
        output_frame = draw_hand_overlay(frame)
        cv2.imshow("Hand Landmarker", output_frame)

        key = cv2.waitKey(1)

        if result.hand_landmarks:
            for hand in result.hand_landmarks:

                features = extract_features(hand)

                if key == ord('1'):
                    save_data(features, 0)

                elif key == ord('2'):
                    save_data(features, 1)

        if key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

def main():
    model_path = "hand_landmarker.task"  # ⬇️ Update to your downloaded model path
    with setup_landmarker(model_path) as landmarker:
        run_detection_loop(landmarker)

if __name__ == "__main__":
    main()