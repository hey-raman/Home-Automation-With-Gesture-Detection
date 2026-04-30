import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time
import threading
import serial
from typing import Optional, Tuple, List

# ---------------------------------------------------------------------------
# 1. THREAD-SAFE RESULT BUFFER
# ---------------------------------------------------------------------------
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

# ---------------------------------------------------------------------------
# 2. ESP32 COMMANDER
# ---------------------------------------------------------------------------
class ESP32Commander:
    def __init__(self, port: str, cooldown: float = 1.0):
        self.ser = None
        self.cooldown = cooldown
        self.last_time = {"Left": 0.0, "Right": 0.0}
        self.last_gesture = {"Left": "None", "Right": "None"}
        
        try:
            self.ser = serial.Serial(port, 115200, timeout=1)
            time.sleep(2)
            print(f"✅ Connected to ESP32 on {port}")
        except Exception as e:
            print(f"⚠️ ESP32 serial failed: {e} (Running in vision-only mode)")

    def send(self, handedness: str, gesture: str, cmd_map: dict):
        if not self.ser or handedness not in self.last_time:
            return
        now = time.time()
        if gesture == self.last_gesture[handedness] or (now - self.last_time[handedness]) < self.cooldown:
            return
        if gesture in cmd_map:
            self.ser.write(cmd_map[gesture].encode())
            print(f"📡 [{handedness}] Sent: {gesture} → {cmd_map[gesture].strip()}")
            self.last_gesture[handedness] = gesture
            self.last_time[handedness] = now

    def close(self):
        if self.ser and self.ser.is_open:
            self.ser.close()

def handle_left_hand(gesture: str, esp: ESP32Commander):
    left_cmd_map = {
        "Thumb_Up": "LED_ON\n", "Thumb_Down": "LED_OFF\n",
        "Victory": "BRIGHTNESS_UP\n", "Closed_Fist": "BRIGHTNESS_DOWN\n", "Open_Palm": "ALL_OFF\n"
    }
    esp.send("Left", gesture, left_cmd_map)

def handle_right_hand(gesture: str, esp: ESP32Commander):
    right_cmd_map = {
        "Thumb_Up": "FAN_ON\n", "Thumb_Down": "FAN_OFF\n",
        "Victory": "AC_ON\n", "Closed_Fist": "AC_OFF\n", "Open_Palm": "ALL_OFF\n"
    }
    esp.send("Right", gesture, right_cmd_map)

# ---------------------------------------------------------------------------
# 3. VISUALIZATION
# ---------------------------------------------------------------------------
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20), (5, 9), (9, 13), (13, 17)
)
CONFIDENCE_THRESHOLD = 0.5

def draw_gesture_overlay(frame: cv2.Mat) -> List[Tuple[str, str, float]]:
    landmarks, handedness, gestures = result_buffer.get()
    if not landmarks: return []

    h, w, _ = frame.shape
    detected_hands = []
    
    for idx in range(len(landmarks)):
        hand_landmarks = landmarks[idx]
        label = handedness[idx][0].category_name if handedness and idx < len(handedness) else "Unknown"
        gesture_name = "None"
        gesture_score = 0.0
        if gestures and idx < len(gestures) and gestures[idx]:
            top = gestures[idx][0]
            if top.score >= CONFIDENCE_THRESHOLD:
                gesture_name = top.category_name
                gesture_score = top.score
        detected_hands.append((label, gesture_name, gesture_score))

        for i, j in HAND_CONNECTIONS:
            if i < len(hand_landmarks) and j < len(hand_landmarks):
                pt1 = (int(hand_landmarks[i].x * w), int(hand_landmarks[i].y * h))
                pt2 = (int(hand_landmarks[j].x * w), int(hand_landmarks[j].y * h))
                cv2.line(frame, pt1, pt2, (121, 22, 76), 2)
        for lm in hand_landmarks:
            cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 4, (250, 44, 250), -1)
        wx, wy = int(hand_landmarks[0].x * w), int(hand_landmarks[0].y * h)
        cv2.putText(frame, f"{label} | {gesture_name} ({gesture_score:.2f})", (wx - 40, wy - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    return detected_hands

# ---------------------------------------------------------------------------
# 4. MAIN LOOP (FIXED)
# ---------------------------------------------------------------------------
def run_recognition_loop(recognizer: vision.GestureRecognizer, esp: ESP32Commander):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened(): raise RuntimeError("❌ Failed to open webcam")

    print("✅ Press 'q' to quit | LEFT/RIGHT hands control devices | BOTH PALMS = Buzzer ON")
    
    left_gesture = "None"
    right_gesture = "None"
    last_buzzer_state = "OFF"  # Prevents serial spam from hand jitter

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int(time.time() * 1000)

        recognizer.recognize_async(mp_image, timestamp_ms)
        detected_hands = draw_gesture_overlay(frame)
        
        # Reset for current frame
        left_gesture = "None"
        right_gesture = "None"

        # Route & capture current gestures
        for handedness, gesture, score in detected_hands:
            if handedness == "Left":
                left_gesture = gesture
                handle_left_hand(gesture, esp)
            elif handedness == "Right":
                right_gesture = gesture
                handle_right_hand(gesture, esp)
        
        # 🔊 Dual-Hand Buzzer Logic
        if esp.ser and esp.ser.is_open:
            if left_gesture == "Open_Palm" and right_gesture == "Open_Palm":
                if last_buzzer_state != "ON":
                    esp.ser.write(b"BUZZER_ON\n")
                    last_buzzer_state = "ON"
                    print("🔊 Buzzer: ON")
            elif left_gesture == "Closed_Fist" and right_gesture == "Closed_Fist":
                if last_buzzer_state != "OFF":
                    esp.ser.write(b"BUZZER_OFF\n")
                    last_buzzer_state = "OFF"
                    print("🔇 Buzzer: OFF")

        cv2.imshow("MediaPipe Gesture + ESP32 Control", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"): break

    cap.release()
    cv2.destroyAllWindows()

# ---------------------------------------------------------------------------
# 5. ENTRY POINT
# ---------------------------------------------------------------------------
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