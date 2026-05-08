#include <Wire.h>
#include <LiquidCrystal_I2C.h>

// LCD Config: 0x27 address, 16 columns, 2 rows
LiquidCrystal_I2C lcd(0x27, 16, 2);

// PINS
const int LED_PIN = 2;
const int FAN_PIN = 4;
const int AC_PIN = 5;
const int BUZZER_PIN = 18;

// PWM
const int PWM_FREQ = 5000;
const int PWM_RES = 8;
int brightness = 0;
const int BRIGHT_STEP = 25;

// STATE
bool ledState = false;
bool fanState = false;
bool acState = false;
bool buzzerState = false;

String command = "";

// -----------------------------
// LCD UPDATE FUNCTION
// -----------------------------
void updateLCD() {
  lcd.clear();
  
  // LINE 1: LED Status + Brightness
  lcd.setCursor(0, 0);
  if (ledState) {
    lcd.print("LED:ON ");
    if (brightness < 255) lcd.print(brightness);
    else lcd.print("MAX");
  } else {
    lcd.print("LED:OFF       ");
  }
  if (buzzerState) lcd.print(" BZ:ON");

  // LINE 2: FAN, AC, Buzzer
  lcd.setCursor(0, 1);
  lcd.print("FAN:"); lcd.print(fanState ? "ON " : "OFF");
  lcd.print(" AC:"); lcd.print(acState ? "ON" : "OFF");
  
}

// -----------------------------
// SETUP
// -----------------------------
void setup() {
  Serial.begin(115200);
  
  pinMode(LED_PIN, OUTPUT);
  pinMode(FAN_PIN, OUTPUT);
  pinMode(AC_PIN, OUTPUT);
  pinMode(BUZZER_PIN, OUTPUT);

  // PWM Init (ESP32 Core 2.0+)
  ledcAttach(LED_PIN, PWM_FREQ, PWM_RES);
  ledcWrite(LED_PIN, 0);

  digitalWrite(FAN_PIN, HIGH);
  digitalWrite(AC_PIN, LOW);
  digitalWrite(BUZZER_PIN, LOW);

  // LCD Init
  lcd.init();
  lcd.setBacklight(HIGH);  // Forces backlight pins high
  lcd.backlight();

  lcd.setCursor(0,0); lcd.print("Gesture Home");
  lcd.setCursor(0,1); lcd.print("System Ready...");
  delay(1500);
  
  updateLCD();
  Serial.println(" ESP32 + 16x2 I2C LCD Ready");
}

// -----------------------------
// LOOP
// -----------------------------
void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (command.length() > 0) {
        executeCommand(command);
        command = "";
      }
    } else {
      command += c;
    }
  }
}

// -----------------------------
// COMMAND HANDLER
// -----------------------------
void executeCommand(String cmd) {
  cmd.trim();
  Serial.print("📥 "); Serial.println(cmd);

  if (cmd == "LED_ON") { brightness = 255; ledcWrite(LED_PIN, brightness); ledState = true; }
  else if (cmd == "LED_OFF") { brightness = 0; ledcWrite(LED_PIN, brightness); ledState = false; }
  else if (cmd == "BRIGHTNESS_UP") { brightness = min(255, brightness + BRIGHT_STEP); ledcWrite(LED_PIN, brightness); if(brightness>0) ledState=true; }
  else if (cmd == "BRIGHTNESS_DOWN") { brightness = max(0, brightness - BRIGHT_STEP); ledcWrite(LED_PIN, brightness); if(brightness==0) ledState=false; }
  else if (cmd == "FAN_ON") { digitalWrite(FAN_PIN, HIGH); fanState = true; }
  else if (cmd == "FAN_OFF") { digitalWrite(FAN_PIN, LOW); fanState = false; }
  else if (cmd == "AC_ON") { digitalWrite(AC_PIN, HIGH); acState = true; }
  else if (cmd == "AC_OFF") { digitalWrite(AC_PIN, LOW); acState = +false; }
  else if (cmd == "BUZZER_ON") { digitalWrite(BUZZER_PIN, HIGH); buzzerState = true; }
  else if (cmd == "BUZZER_OFF") { digitalWrite(BUZZER_PIN, LOW); buzzerState = false; }
  else if (cmd == "ALL_OFF") {
    brightness=0; ledcWrite(LED_PIN,0); ledState=false;
    digitalWrite(FAN_PIN,LOW); fanState=false;
    digitalWrite(AC_PIN,LOW); acState=false;
    digitalWrite(BUZZER_PIN,LOW); buzzerState=false;
  }
  else { Serial.println("❓ Unknown command"); return; }
  
  updateLCD();
}