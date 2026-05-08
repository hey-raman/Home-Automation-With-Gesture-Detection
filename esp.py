"""
Smart Home AI Controller
Gesture + Voice controlled home automation via ESP32
LLM: Groq (llama-3.3-70b-versatile)
"""

import cv2
import time
import threading
import serial
import json
import re
import os
import warnings
from typing import Optional, Dict
from queue import Queue
from dotenv import load_dotenv

load_dotenv()

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------------------
# Optional voice / TTS imports — graceful fallback if packages are missing
# ---------------------------------------------------------------------------
try:
    import speech_recognition as sr
    import pyttsx3
    VOICE_ENABLED = True
except ImportError as e:
    print(f"⚠️  Voice/TTS packages missing ({e}). "
          "Run: pip install speechrecognition pyttsx3")
    VOICE_ENABLED = False

# ---------------------------------------------------------------------------
# Groq import — graceful fallback
# ---------------------------------------------------------------------------
try:
    from groq import Groq
    GROQ_AVAILABLE = True
except ImportError:
    print("⚠️  Groq package missing. Run: pip install groq")
    GROQ_AVAILABLE = False


# ===========================================================================
# CONFIGURATION
# ===========================================================================
CONFIG: Dict = {
    "MODEL_PATH":           "gesture_recognizer.task",
    "ESP_PORT":             os.getenv("ESP_PORT", "COM13"),
    "SERIAL_BAUD":          115200,
    "CAMERA_INDEX":         0,
    "WAKE_WORD":            "hey google",
    "CONFIDENCE_THRESHOLD": 0.5,
    "GESTURE_COOLDOWN":     1.0,    # seconds between repeated commands per hand
    "GROQ_API_KEY":         os.getenv("GROQ_API_KEY", ""),
    "GROQ_MODEL":           "llama-3.1-8b-instant",
}

DEVICES = ("light", "fan", "ac", "buzzer")

HAND_CONNECTIONS = (
    (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),(5,9),(9,13),(13,17),
)


# ===========================================================================
# THREAD-SAFE DEVICE STATE
# ===========================================================================
class DeviceState:
    """Holds on/off state for every appliance; all access is lock-protected."""

    def __init__(self):
        self._lock  = threading.Lock()
        self._state: Dict[str, bool] = {d: False for d in DEVICES}

    def get(self, device: str) -> bool:
        with self._lock:
            return self._state.get(device, False)

    def set(self, device: str, value: bool):
        with self._lock:
            if device in self._state:
                self._state[device] = value

    def set_all(self, value: bool):
        with self._lock:
            for d in self._state:
                self._state[d] = value

    def snapshot(self) -> str:
        with self._lock:
            return ", ".join(
                f"{d} {'on' if s else 'off'}" for d, s in self._state.items()
            )


# ===========================================================================
# ESP32 SERIAL CONTROLLER
# ===========================================================================
class ESP32Controller:
    """Sends newline-terminated command strings to the ESP32 over UART."""

    def __init__(self, port: str, baud: int):
        self._ser: Optional[serial.Serial] = None
        self._lock = threading.Lock()
        try:
            self._ser = serial.Serial(port, baud, timeout=1)
            time.sleep(2)
            print(f"✅  ESP32 connected on {port}")
        except Exception as e:
            print(f"⚠️  ESP32 not available: {e}  (vision/voice-only mode)")

    def send(self, command: str):
        if not self._ser or not self._ser.is_open:
            return
        with self._lock:
            line = command.strip() + "\n"
            try:
                self._ser.write(line.encode())
                print(f"📡  ESP32 ← {line.strip()}")
            except serial.SerialException as e:
                print(f"⚠️  Serial write failed: {e}")

    def close(self):
        if self._ser and self._ser.is_open:
            self._ser.close()


# ===========================================================================
# NON-BLOCKING TTS WORKER
# ===========================================================================
class TTSWorker:
    """
    Runs pyttsx3 on a dedicated NON-daemon thread so speech is never
    cut off when the main thread exits.

    pyttsx3 engines must be created, used, and destroyed on the same thread —
    so the engine lives entirely inside _run().  If it crashes, we rebuild it
    and carry on rather than silently dying.
    """

    _STOP = object()

    def __init__(self):
        self._queue: Queue = Queue()
        # Non-daemon so the thread keeps the process alive until stop() is called
        self._thread = threading.Thread(target=self._run, daemon=False, name="TTSWorker")
        self._thread.start()

    def _run(self):
        if not VOICE_ENABLED:
            return

        def _make_engine():
            eng = pyttsx3.init()
            eng.setProperty("rate", 175)
            return eng

        engine = _make_engine()

        while True:
            item = self._queue.get()
            if item is self._STOP:
                break
            print(f"🔊  {item}")
            try:
                engine.say(item)
                engine.runAndWait()
            except Exception as e:
                print(f"⚠️  TTS error: {e} — reinitialising engine")
                try:
                    engine.stop()
                except Exception:
                    pass
                try:
                    engine = _make_engine()
                except Exception as e2:
                    print(f"⚠️  TTS engine rebuild failed: {e2}")

    def speak(self, text: str):
        if text:
            self._queue.put(text)

    def stop(self):
        self._queue.put(self._STOP)
        self._thread.join(timeout=5)


# ===========================================================================
# COMMAND EXECUTOR  (shared by both gesture and voice/AI paths)
# ===========================================================================
class CommandExecutor:
    """
    Translates high-level (action, device) pairs into ESP32 commands
    and state updates.  Single source of truth for both input paths.
    """

    _CMD_MAP: Dict = {
        ("turn_on",  "light"):  ("LED_ON",     "Light on"),
        ("turn_off", "light"):  ("LED_OFF",    "Light off"),
        ("turn_on",  "fan"):    ("FAN_ON",     "Fan on"),
        ("turn_off", "fan"):    ("FAN_OFF",    "Fan off"),
        ("turn_on",  "ac"):     ("AC_ON",      "AC on"),
        ("turn_off", "ac"):     ("AC_OFF",     "AC off"),
        ("turn_on",  "buzzer"): ("BUZZER_ON",  "Buzzer on"),
        ("turn_off", "buzzer"): ("BUZZER_OFF", "Buzzer off"),
        ("all_off",  "all"):    ("ALL_OFF",    "All devices off"),
        ("all_on",   "all"):    ("ALL_ON",     "All devices on"),
    }

    def __init__(self, state: DeviceState, esp: ESP32Controller):
        self._state = state
        self._esp   = esp

    def execute(self, action: str, device: str) -> str:
        action = action.lower().strip()
        device = device.lower().strip()
        key    = (action, device)

        if key not in self._CMD_MAP:
            return f"Unknown command: {action} {device}"

        esp_cmd, reply = self._CMD_MAP[key]
        self._esp.send(esp_cmd)

        if action == "all_off":
            self._state.set_all(False)
        elif action == "all_on":
            self._state.set_all(True)
        elif action in ("turn_on", "turn_off"):
            self._state.set(device, action == "turn_on")

        return reply

    def status(self) -> str:
        return f"Status: {self._state.snapshot()}"


# ===========================================================================
# GROQ AI ASSISTANT
# ===========================================================================
class GroqAssistant:
    """
    Sends the user's spoken text to Groq (Llama 3.3 70B) and routes the
    structured JSON response through CommandExecutor.

    Conversation history is kept in-memory so the model has context across
    turns within a single session.  History is capped at 20 messages to
    avoid growing the context window indefinitely.
    """

    _SYSTEM_PROMPT = (
        "You are Mahi, a smart home voice assistant controlling lights, fan, AC, and buzzer.\n"
        "Respond ONLY with a single valid JSON object. No markdown, no extra text.\n\n"
        "Schemas:\n"
        '  Device control  → {"action":"turn_on"|"turn_off", "device":"light"|"fan"|"ac"|"buzzer"}\n'
        '  All devices     → {"action":"all_off"|"all_on",   "device":"all"}\n'
        '  Status query    → {"action":"status",              "device":"all"}\n'
        '  Conversation    → {"action":"chat",                "reply":"<your response>"}\n'
    )

    def __init__(
        self,
        api_key:  str,
        state:    DeviceState,
        executor: CommandExecutor,
        tts:      TTSWorker,
    ):
        self._state    = state
        self._executor = executor
        self._tts      = tts
        self._client: Optional[Groq] = None
        self._history  = []   # list of {"role": ..., "content": ...}

        if GROQ_AVAILABLE and api_key:
            try:
                self._client = Groq(api_key=api_key)
                print("✅  Groq assistant ready")
            except Exception as e:
                print(f"⚠️  Groq init failed: {e}")
                self._tts.speak("AI assistant offline.")
        else:
            self._tts.speak(
                "Groq API key not configured or package missing. AI features disabled."
            )

    def process(self, user_text: str) -> str:
        if not user_text.strip():
            return "I didn't catch that."
        if not self._client:
            return "AI is offline."

        # Inject fresh device state into system prompt on every turn
        system = (
            self._SYSTEM_PROMPT
            + f"\nCurrent device states: {self._state.snapshot()}"
        )

        self._history.append({"role": "user", "content": user_text})

        messages = [{"role": "system", "content": system}] + self._history

        try:
            response = self._client.chat.completions.create(
                model=CONFIG["GROQ_MODEL"],
                messages=messages,
                temperature=0.2,    # low temp → reliable JSON output
                max_tokens=256,
            )
            raw = response.choices[0].message.content.strip()

            # Save assistant reply and cap history
            self._history.append({"role": "assistant", "content": raw})
            if len(self._history) > 20:
                self._history = self._history[-20:]

            # Extract JSON object from response
            match = re.search(r"\{.*?\}", raw, re.DOTALL)
            if not match:
                raise ValueError(f"No JSON in response: {raw!r}")

            data   = json.loads(match.group())
            action = data.get("action", "").lower()
            device = data.get("device", "all").lower()

            if action == "chat":
                return data.get("reply", "How can I help?")
            if action == "status":
                return self._executor.status()
            if action in ("turn_on", "turn_off", "all_off", "all_on"):
                return self._executor.execute(action, device)

            return "Sorry, I didn't understand that command."

        except json.JSONDecodeError as e:
            print(f"⚠️  JSON parse error: {e}  raw={raw!r}")
            return "I had trouble parsing the AI response."
        except Exception as e:
            print(f"⚠️  Groq error: {e}")
            return "AI processing error."


# ===========================================================================
# VOICE WAKE-WORD LISTENER
# ===========================================================================
class VoiceListener(threading.Thread):
    """
    Listens for the wake word on a daemon thread.
    Pauses gesture mode while handling a command; always resumes via finally.
    """

    def __init__(
        self,
        assistant:      GroqAssistant,
        tts:            TTSWorker,
        gesture_active: threading.Event,
    ):
        super().__init__(daemon=True, name="VoiceListener")
        self._assistant      = assistant
        self._tts            = tts
        self._gesture_active = gesture_active
        self._stop           = threading.Event()

        if VOICE_ENABLED:
            self._rec = sr.Recognizer()
            self._rec.dynamic_energy_threshold = True
            self._mic = sr.Microphone()

    def run(self):
        if not VOICE_ENABLED:
            return
        self._tts.speak(f"Voice ready. Say '{CONFIG['WAKE_WORD']}' to begin.")
        while not self._stop.is_set():
            try:
                with self._mic as source:
                    self._rec.adjust_for_ambient_noise(source, duration=0.3)
                    audio = self._rec.listen(source, timeout=5, phrase_time_limit=4)

                heard = self._rec.recognize_google(audio).lower()
                if CONFIG["WAKE_WORD"] not in heard:
                    continue

                # Wake word detected — pause gesture mode
                self._gesture_active.clear()
                try:
                    self._tts.speak("Yes?")
                    with self._mic as source:
                        self._rec.adjust_for_ambient_noise(source, duration=0.2)
                        cmd_audio = self._rec.listen(source, timeout=6, phrase_time_limit=5)
                    command = self._rec.recognize_google(cmd_audio).strip()
                    if command:
                        reply = self._assistant.process(command)
                        self._tts.speak(reply)
                    else:
                        self._tts.speak("I didn't catch a command.")
                except sr.WaitTimeoutError:
                    self._tts.speak("I didn't hear anything.")
                except sr.UnknownValueError:
                    self._tts.speak("I couldn't understand that.")
                finally:
                    self._gesture_active.set()  # always resume gestures

            except sr.WaitTimeoutError:
                continue
            except sr.UnknownValueError:
                continue
            except Exception as e:
                print(f"⚠️  Voice error: {e}")
                self._gesture_active.set()      # safety resume
                time.sleep(0.5)

    def stop(self):
        self._stop.set()


# ===========================================================================
# ASYNC GESTURE RESULT BUFFER
# ===========================================================================
class GestureResultBuffer:
    def __init__(self):
        self._lock   = threading.Lock()
        self._result = None

    def update(self, result):
        with self._lock:
            self._result = result

    def get(self):
        with self._lock:
            return self._result


_gesture_buffer = GestureResultBuffer()


def _on_gesture_result(result, _output_image, _timestamp_ms):
    _gesture_buffer.update(result)


# ===========================================================================
# GESTURE RECOGNIZER SETUP
# ===========================================================================
def build_gesture_recognizer(model_path: str) -> vision.GestureRecognizer:
    base_opts = python.BaseOptions(model_asset_path=model_path)
    opts = vision.GestureRecognizerOptions(
        base_options=base_opts,
        running_mode=vision.RunningMode.LIVE_STREAM,
        num_hands=2,
        min_hand_detection_confidence=CONFIG["CONFIDENCE_THRESHOLD"],
        min_hand_presence_confidence=CONFIG["CONFIDENCE_THRESHOLD"],
        min_tracking_confidence=CONFIG["CONFIDENCE_THRESHOLD"],
        result_callback=_on_gesture_result,
    )
    return vision.GestureRecognizer.create_from_options(opts)


# ===========================================================================
# OVERLAY DRAWING
# ===========================================================================
def draw_hands(frame) -> Dict[str, str]:
    """
    Draws hand landmarks on the frame and returns the CURRENT gesture for
    every detected hand.  Cooldown is NOT applied here — only in GestureHandler.
    """
    result  = _gesture_buffer.get()
    current: Dict[str, str] = {}

    if not result or not result.hand_landmarks:
        return current

    h, w, _ = frame.shape

    for idx, landmarks in enumerate(result.hand_landmarks):
        label = (
            result.handedness[idx][0].category_name
            if result.handedness else "Unknown"
        )
        gesture_name, score = "None", 0.0
        if result.gestures and idx < len(result.gestures) and result.gestures[idx]:
            top = result.gestures[idx][0]
            if top.score >= CONFIG["CONFIDENCE_THRESHOLD"]:
                gesture_name, score = top.category_name, top.score

        current[label] = gesture_name

        for i, j in HAND_CONNECTIONS:
            p1 = (int(landmarks[i].x * w), int(landmarks[i].y * h))
            p2 = (int(landmarks[j].x * w), int(landmarks[j].y * h))
            cv2.line(frame, p1, p2, (121, 22, 76), 2)
        for lm in landmarks:
            cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 4, (250, 44, 250), -1)

        wx = int(landmarks[0].x * w)
        wy = int(landmarks[0].y * h)
        cv2.putText(
            frame,
            f"{label} | {gesture_name} ({score:.2f})",
            (wx - 40, wy - 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2,
        )

    return current


# ===========================================================================
# GESTURE COMMAND HANDLER
# ===========================================================================
class GestureHandler:
    """
    Maps gesture names → device commands via CommandExecutor.
    Includes:
    - Emergency buzzer priority system
    - Gesture cooldowns
    - Anti-spam TTS
    - Safe gesture lockout during emergency
    """

    _LEFT_MAP = {
        "Thumb_Up":    ("turn_on",  "light"),
        "Thumb_Down":  ("turn_off", "light"),
        "Victory":     None,   # brightness up
        "Closed_Fist": None,   # brightness down
        "Open_Palm":   ("all_off", "all"),
    }

    _LEFT_ESP = {
        "Victory":     "BRIGHTNESS_UP",
        "Closed_Fist": "BRIGHTNESS_DOWN",
    }

    _RIGHT_MAP = {
        "Thumb_Up":    ("turn_on",  "fan"),
        "Thumb_Down":  ("turn_off", "fan"),
        "Victory":     ("turn_on",  "ac"),
        "Closed_Fist": ("turn_off", "ac"),
        "Open_Palm":   ("all_off", "all"),
    }

    def __init__(
        self,
        executor: CommandExecutor,
        esp: ESP32Controller,
        tts: TTSWorker
    ):
        self._executor = executor
        self._esp = esp
        self._tts = tts

        self._last_cmd_time = {
            "Left": 0.0,
            "Right": 0.0,
        }

        self._last_spoken = {
            "Left": "",
            "Right": "",
            "SYSTEM": "",
        }

        self._buzzer_active = False

    # ==========================================================
    # Cooldown checker
    # ==========================================================
    def _cooldown_ok(self, hand: str, now: float) -> bool:
        if now - self._last_cmd_time.get(hand, 0.0) >= CONFIG["GESTURE_COOLDOWN"]:
            self._last_cmd_time[hand] = now
            return True
        return False

    # ==========================================================
    # Safe TTS helper (anti-spam)
    # ==========================================================
    def _speak_once(self, key: str, text: str):
        self._tts.speak(text)
        # if text != self._last_spoken.get(key, ""):
        #     self._tts.speak(text)
        #     self._last_spoken[key] = text

    # ==========================================================
    # Main gesture processor
    # ==========================================================
    def process(self, current_gestures: Dict[str, str]):

        now = time.time()

        left = current_gestures.get("Left", "None")
        right = current_gestures.get("Right", "None")

        # ------------------------------------------------------
        # DEBUG
        # ------------------------------------------------------
        # print(f"[GESTURES] LEFT={left} | RIGHT={right}")

        # ======================================================
        # PRIORITY 1 → Emergency Buzzer ON
        # Both Open Palms
        # ======================================================
        if (
            left == "Open_Palm"
            and right == "Open_Palm"
            and not self._buzzer_active
        ):

            reply = self._executor.execute("turn_on", "buzzer")

            self._speak_once("SYSTEM", "Emergency alarm activated")

            self._buzzer_active = True

            return

        # ======================================================
        # PRIORITY 2 → Emergency Buzzer OFF
        # Both Closed Fists
        # ======================================================
        if (
            left == "Closed_Fist"
            and right == "Closed_Fist"
            and self._buzzer_active
        ):

            reply = self._executor.execute("turn_off", "buzzer")

            self._speak_once("SYSTEM", "Emergency alarm deactivated")

            self._buzzer_active = False

            return

        # ======================================================
        # PRIORITY 3 → LOCKOUT DURING EMERGENCY
        # Ignore all other gestures
        # ======================================================
        if self._buzzer_active:
            return

        # ======================================================
        # PRIORITY 4 → LEFT HAND COMMANDS
        # ======================================================
        if left != "None" and self._cooldown_ok("Left", now):

            cmd = self._LEFT_MAP.get(left)

            # ------------------------------------------
            # Normal command execution
            # ------------------------------------------
            if cmd:

                reply = self._executor.execute(*cmd)

                self._speak_once("Left", reply)

            # ------------------------------------------
            # ESP-only commands
            # ------------------------------------------
            elif left in self._LEFT_ESP:

                esp_command = self._LEFT_ESP[left]

                self._esp.send(esp_command)

                spoken = esp_command.replace("_", " ").title()

                self._speak_once("Left", spoken)

        # ======================================================
        # PRIORITY 5 → RIGHT HAND COMMANDS
        # ======================================================
        if right != "None" and self._cooldown_ok("Right", now):

            cmd = self._RIGHT_MAP.get(right)

            if cmd:

                reply = self._executor.execute(*cmd)

                self._speak_once("Right", reply)


# ===========================================================================
# MAIN
# ===========================================================================
def main():
    state     = DeviceState()
    esp       = ESP32Controller(CONFIG["ESP_PORT"], CONFIG["SERIAL_BAUD"])
    executor  = CommandExecutor(state, esp)
    tts       = TTSWorker()
    assistant = GroqAssistant(CONFIG["GROQ_API_KEY"], state, executor, tts)

    gesture_active = threading.Event()
    gesture_active.set()

    voice_thread: Optional[VoiceListener] = None
    if VOICE_ENABLED:
        voice_thread = VoiceListener(assistant, tts, gesture_active)
        voice_thread.start()

    gesture_handler = GestureHandler(executor, esp, tts)

    try:
        recognizer = build_gesture_recognizer(CONFIG["MODEL_PATH"])
        cap        = cv2.VideoCapture(CONFIG["CAMERA_INDEX"])
        if not cap.isOpened():
            raise RuntimeError("❌  Cannot open webcam")

        print("✅  Running — press 'q' to quit")
        last_ts = -1

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("⚠️  Frame capture failed — retrying")
                time.sleep(0.05)
                continue

            if gesture_active.is_set():
                rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

                # Monotonically increasing timestamp required by MediaPipe
                ts      = max(int(time.time() * 1000), last_ts + 1)
                last_ts = ts
                recognizer.recognize_async(mp_img, ts)

                current_gestures = draw_hands(frame)
                gesture_handler.process(current_gestures)

                cv2.putText(frame, "MODE: GESTURE",
                            (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                            1.0, (0, 255, 0), 2)
            else:
                cv2.putText(frame, "MODE: VOICE  (listening...)",
                            (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                            1.0, (0, 165, 255), 2)

            cv2.imshow("Smart Home AI1", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except Exception as e:
        print(f"💥  Fatal error: {e}")
    finally:
        print("🔒  Shutting down...")
        if voice_thread:
            voice_thread.stop()
        tts.stop()
        esp.close()
        try:
            cap.release()
        except Exception:
            pass
        cv2.destroyAllWindows()
        print("👋  Goodbye")


if __name__ == "__main__":
    main()