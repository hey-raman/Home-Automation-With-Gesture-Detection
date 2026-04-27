const int LED_PIN = 2;    // Built-in LED or external
const int RELAY_PIN = 4;  // Connect to relay/fan/motor

void setup() {
  Serial.begin(115200);
  pinMode(LED_PIN, OUTPUT);
  pinMode(RELAY_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);
  digitalWrite(RELAY_PIN, LOW);
  Serial.println("🟢 ESP32 Ready");
}

void loop() {
  if (Serial.available()) {
    String cmd = Serial.readStringUntil('\n');
    cmd.trim(); // Remove whitespace/newline
    
    if (cmd == "LED_ON") {
      digitalWrite(LED_PIN, HIGH);
      Serial.println("LED: ON");
    } 
    else if (cmd == "LED_OFF") {
      digitalWrite(LED_PIN, LOW);
      Serial.println("LED: OFF");
    } 
    else if (cmd == "FAN_ON") {
      digitalWrite(RELAY_PIN, HIGH);
      Serial.println("FAN: ON");
    } 
    else if (cmd == "FAN_OFF") {
      digitalWrite(RELAY_PIN, LOW);
      Serial.println("FAN: OFF");
    } 
    else if (cmd == "ALL_OFF") {
      digitalWrite(LED_PIN, LOW);
      digitalWrite(RELAY_PIN, LOW);
      Serial.println("ALL: OFF");
    }
  }
}