import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time
import threading
import serial
from typing import Optional, Tuple

class AsyncResultBuffer:
    def __init__(self):
        self._lock = threading.Lock()
        self._landmarks = None
        self._handedness = None
        self._gestures = None

    def update(self, result: vision.GestureRecognizerResult):
        with self._lock:
            self._landmarks = result.hand_landmarks
            self._handedness = result.handedness
            self._gestures = result.gestures

    def get(self) -> Tuple[Optional[list], Optional[list], Optional[list]]:
        with self._lock:
            return self._landmarks, self._handedness, self._gestures

result_buffer = AsyncResultBuffer()

def on_detection_result(result: vision.GestureRecognizerResult, output_image: mp.Image, timestamp_ms: int):
    result_buffer.update(result)

def setup_gesture_recognizer(model_path: str) -> vision.GestureRecognizer:
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.GestureRecognizerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.LIVE_STREAM,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        result_callback=on_detection_result
    )
    return vision.GestureRecognizer.create_from_options(options)

class ESP32Commander:
    def __init__(self, port: str, cooldown: float = 1.0):
        self.ser = None
        self.cooldown = cooldown
        self.last_gesture = "None"
        self.last_time = 0.0
        
        # Gesture → Command Mapping
        self.cmd_map = {
            "Thumb_Up": "LED_ON\n",
            "Thumb_Down": "LED_OFF\n",
            "Victory": "FAN_ON\n",
            "Closed_Fist": "FAN_OFF\n",
            "Open_Palm": "ALL_OFF\n"
        }

        try:
            self.ser = serial.Serial(port, 115200, timeout=1)
            time.sleep(2)  # Wait for ESP32 boot
            print(f"✅ Connected to ESP32 on {port}")
        except Exception as e:
            print(f"⚠️ ESP32 serial failed: {e} (Running in vision-only mode)")

    def send(self, gesture: str):
        if not self.ser:
            return
        now = time.time()
        # Ignore if same gesture or within cooldown period
        if gesture == self.last_gesture or (now - self.last_time) < self.cooldown:
            return

        if gesture in self.cmd_map:
            self.ser.write(self.cmd_map[gesture].encode())
            print(f"📡 Sent: {gesture} → {self.cmd_map[gesture].strip()}")
            self.last_gesture = gesture
            self.last_time = now

    def close(self):
        if self.ser:
            self.ser.close()

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20), (5, 9), (9, 13), (13, 17)
)

CONFIDENCE_THRESHOLD = 0.5

def draw_gesture_overlay(frame: cv2.Mat) -> str:
    landmarks, handedness, gestures = result_buffer.get()
    if not landmarks:
        return "None"

    h, w, _ = frame.shape
    recognized_gesture = "None"
    
    for idx in range(len(landmarks)):
        hand_landmarks = landmarks[idx]
        label = handedness[idx][0].category_name if handedness and idx < len(handedness) else "Unknown"
        
        gesture_name = "None"
        gesture_score = 0.0
        if gestures and idx < len(gestures) and gestures[idx]:
            top_gesture = gestures[idx][0]
            if top_gesture.score >= CONFIDENCE_THRESHOLD:
                gesture_name = top_gesture.category_name
                gesture_score = top_gesture.score

        recognized_gesture = gesture_name

        # Draw skeleton
        for i, j in HAND_CONNECTIONS:
            if i < len(hand_landmarks) and j < len(hand_landmarks):
                pt1 = (int(hand_landmarks[i].x * w), int(hand_landmarks[i].y * h))
                pt2 = (int(hand_landmarks[j].x * w), int(hand_landmarks[j].y * h))
                cv2.line(frame, pt1, pt2, (121, 22, 76), 2)

        # Draw points
        for lm in hand_landmarks:
            cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 4, (250, 44, 250), -1)

        # Draw text
        wx, wy = int(hand_landmarks[0].x * w), int(hand_landmarks[0].y * h)
        text = f"{label} | {gesture_name} ({gesture_score:.2f})"
        cv2.putText(frame, text, (wx - 40, wy - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    return recognized_gesture

def run_recognition_loop(recognizer: vision.GestureRecognizer, esp: ESP32Commander):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("❌ Failed to open webcam")

    print("✅ Press 'q' to quit")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int(time.time() * 1000)

        recognizer.recognize_async(mp_image, timestamp_ms)

        current_gesture = draw_gesture_overlay(frame)
        esp.send(current_gesture)  # Debounced serial send

        cv2.imshow("MediaPipe Gesture + ESP32 Control", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

def main():
    MODEL_PATH = "gesture_recognizer.task"
    ESP_PORT = "COM13" 
    
    with setup_gesture_recognizer(MODEL_PATH) as recognizer:
        esp = ESP32Commander(ESP_PORT, cooldown=1.0)
        try:
            run_recognition_loop(recognizer, esp)
        finally:
            esp.close()

if __name__ == "__main__":
    main()