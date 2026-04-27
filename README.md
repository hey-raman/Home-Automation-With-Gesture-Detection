# Home-Automation

A gesture-based home automation system using MediaPipe for hand tracking and gesture recognition, with optional ESP32 integration for controlling devices.

## Overview

This project provides three main functionalities:
1. **Hand Landmark Detection** - Track hand landmarks and skeleton in real-time
2. **Gesture Recognition** - Recognize predefined hand gestures (Thumb Up, Victory, Fist, etc.)
3. **ESP32 Control** - Send commands to ESP32 microcontroller based on recognized gestures to control devices like LEDs and fans

## Project Structure

```
├── main.py                 # Hand landmark detection and data collection
├── gesture.py              # Standalone gesture recognition
├── esp.py                  # Gesture recognition with ESP32 serial control
├── hand_landmarker.task    # MediaPipe hand landmark model
├── gesture_recognizer.task # MediaPipe gesture recognition model
└── requirements.txt        # Python dependencies
```

## Features

- **Real-time Hand Tracking**: Detects hand landmarks and draws skeleton overlay
- **Gesture Classification**: Recognizes gestures like:
  - Thumb Up / Thumb Down
  - Victory (Peace sign)
  - Closed Fist
  - Open Palm
- **ESP32 Integration**: Sends serial commands to control hardware:
  - `LED_ON` / `LED_OFF`
  - `FAN_ON` / `FAN_OFF`
  - `ALL_OFF`
- **Asynchronous Processing**: Non-blocking detection using MediaPipe's LIVE_STREAM mode
- **Data Collection**: Save landmark features for custom gesture training (press '1' or '2' in main.py)

## Installation

### Prerequisites

- Python 3.8+
- Webcam
- (Optional) ESP32 board with serial connection

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd Home-Automation
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### 1. Hand Landmark Detection

Run the hand landmarker to visualize hand landmarks and collect training data:

```bash
python main.py
```

**Controls:**
- Press `1` - Save current hand landmarks as gesture class 0
- Press `2` - Save current hand landmarks as gesture class 1
- Press `q` or `Esc` - Quit

Data is saved to `gesture_data.csv`.

### 2. Gesture Recognition

Run standalone gesture recognition:

```bash
python gesture.py
```

This will display recognized gestures with confidence scores overlaid on the video feed.

### 3. ESP32 Control

Run gesture recognition with ESP32 serial control:

```bash
python esp.py
```

**Note:** Update the `ESP_PORT` variable in `esp.py` (line 162) to match your ESP32's serial port (e.g., `"COM13"` on Windows or `"/dev/ttyUSB0"` on Linux).

**Gesture Commands:**
| Gesture | Command | Action |
|---------|---------|--------|
| Thumb Up | `LED_ON` | Turn on LED |
| Thumb Down | `LED_OFF` | Turn off LED |
| Victory | `FAN_ON` | Turn on fan |
| Closed Fist | `FAN_OFF` | Turn off fan |
| Open Palm | `ALL_OFF` | Turn off all devices |

## Configuration

### Adjusting Confidence Threshold

In `gesture.py` or `esp.py`, modify the `CONFIDENCE_THRESHOLD` variable (default: 0.5) to filter low-confidence gesture predictions.

### Customizing ESP32 Commands

Edit the `cmd_map` dictionary in `esp.py` (lines 53-59) to map gestures to different serial commands.

## Requirements

Key dependencies:
- `mediapipe>=0.10.33` - Hand tracking and gesture recognition
- `opencv-python` - Video capture and image processing
- `pyserial` - ESP32 serial communication
- `numpy` - Numerical operations

See `requirements.txt` for the complete list.

## ESP32 Setup

To use the ESP32 control feature:

1. Program your ESP32 to listen for serial commands at 115200 baud
2. Parse incoming commands (`LED_ON`, `FAN_OFF`, etc.)
3. Control GPIO pins accordingly

Example Arduino sketch structure:
```cpp
void setup() {
  Serial.begin(115200);
  pinMode(LED_PIN, OUTPUT);
  pinMode(FAN_PIN, OUTPUT);
}

void loop() {
  if (Serial.available()) {
    String command = Serial.readStringUntil('\n');
    // Parse and execute command
  }
}
```

## Troubleshooting

- **Webcam not opening**: Ensure no other application is using the camera
- **ESP32 connection failed**: The script will run in vision-only mode; check port and baud rate
- **Low gesture accuracy**: Adjust `CONFIDENCE_THRESHOLD` or retrain the gesture model

## License

MIT License

## Contributing

Feel free to submit issues and enhancement requests!

