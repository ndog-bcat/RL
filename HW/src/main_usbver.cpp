// usbver: the same motor firmware driven over the USB serial cable instead of Wi-Fi/HTTP.
// Built only by `pio run -e usbver` (USBVER defined); main.cpp is the Wi-Fi build.
//
// Protocol, one ASCII line each way (the PC client is dynamics/usbver.py):
//   request   "<id> M <speed 0-255> <dir 1|-1>"   drive (same rules as GET /motor)
//             "<id> X"                             stop  (GET /stop)
//             "<id> S"                             status JSON (GET /status)
//   response  "@<id> <code> <body>"                code 200 / 400, body "OK", "STOP" or JSON
// Any other output line starts with "#" (diagnostics); the PC ignores it, and also ignores the
// ROM bootloader text printed at 115200 baud after a reset.
// Safety is unchanged: the 1.5 s command watchdog stops remote driving, reversals coast 200 ms,
// and the button still works. There is no Wi-Fi, so no link watchdog or self-restart: a pulled
// cable simply stops the motor through the command watchdog.
#ifdef USBVER
#include <Arduino.h>
#include <esp_system.h>
#include "reversal_guard.h"

#ifndef USB_BAUD
#define USB_BAUD 460800
#endif

constexpr int MOTOR_A = 25;
constexpr int MOTOR_B = 26;
// Same 1 kHz carrier as the Wi-Fi build: the dynamics model and every policy assume it.
constexpr int MOTOR_PWM_HZ = 1000;
constexpr int BUTTON = 27;
constexpr unsigned long TIMEOUT_MS = 1500;
constexpr size_t CMD_LINE_MAX = 48;

String bootId;
int speed = 0;
int direction = 1;
bool remoteMode = false;
unsigned long lastCommand = 0;
unsigned long lastRequest = 0;

const int speedLevels[] = {0, 64, 128, 192, 255};
int speedIndex = 0;
bool lastRaw = false;
bool stablePressed = false;
unsigned long lastChange = 0;
unsigned long pressStart = 0;

int appliedSpeed = -1;
int appliedDirection = 1;
ReversalGuard motorOutput;

char line[CMD_LINE_MAX + 1];
size_t lineLen = 0;
bool lineOverflow = false;
uint32_t requestsOk = 0;
uint32_t requestsBad = 0;
uint32_t watchdogStops = 0;

const char* resetReasonName(esp_reset_reason_t reason) {
    switch (reason) {
        case ESP_RST_POWERON:  return "POWERON";
        case ESP_RST_EXT:      return "EXTERNAL";
        case ESP_RST_SW:       return "SOFTWARE";
        case ESP_RST_PANIC:    return "PANIC";
        case ESP_RST_INT_WDT:  return "INT_WDT";
        case ESP_RST_TASK_WDT: return "TASK_WDT";
        case ESP_RST_WDT:      return "WDT";
        case ESP_RST_DEEPSLEEP:return "DEEPSLEEP";
        case ESP_RST_BROWNOUT: return "BROWNOUT";
        default:               return "OTHER";
    }
}

void updateMotor() {
    motorOutput.update(millis());
    int pwm = motorOutput.pwm();
    int dir = motorOutput.direction();
    if (pwm == appliedSpeed && (pwm == 0 || dir == appliedDirection)) {
        return;  // a repeated command must not interrupt the PWM
    }
    analogWrite(MOTOR_A, 0);
    analogWrite(MOTOR_B, 0);
    if (pwm > 0) {
        analogWrite(dir == 1 ? MOTOR_A : MOTOR_B, pwm);
    }
    appliedSpeed = pwm;
    appliedDirection = dir;
}

void setMotor(int pwm, int dir) {
    motorOutput.request(constrain(pwm, 0, 255), dir, millis());
    updateMotor();
}

void stopMotor() {
    speed = 0;
    remoteMode = false;
    setMotor(0, direction);
}

void reply(const char* id, int code, const String& body) {
    Serial.print('@');
    Serial.print(id);
    Serial.print(' ');
    Serial.print(code);
    Serial.print(' ');
    Serial.print(body);
    Serial.print('\n');
}

bool parseInt(const char* s, int lo, int hi, int& out) {
    if (!s || !*s) return false;
    char* end = nullptr;
    long v = strtol(s, &end, 10);
    if (*end != '\0' || v < lo || v > hi) return false;
    out = (int)v;
    return true;
}

String statusJson() {
    String o = "{";
    o += "\"boot_id\":\"" + bootId + "\",";
    o += "\"link\":\"usb\",";
    o += "\"uptime_ms\":" + String(millis()) + ",";
    o += "\"reset_reason\":\"" + String(resetReasonName(esp_reset_reason())) + "\",";
    o += "\"motor_pwm\":" + String(motorOutput.pwm()) + ",";
    o += "\"motor_dir\":" + String(motorOutput.direction()) + ",";
    o += "\"reverse_pending\":" + String(motorOutput.pending() ? "true" : "false") + ",";
    o += "\"reverse_delay_ms\":" + String(REVERSE_COAST_MS) + ",";
    o += "\"motor_pwm_hz\":" + String(MOTOR_PWM_HZ) + ",";
    o += "\"remote_mode\":" + String(remoteMode ? "true" : "false") + ",";
    o += "\"command_age_ms\":" + String(remoteMode ? (long)(millis() - lastCommand) : -1L) + ",";
    o += "\"usb_baud\":" + String(USB_BAUD) + ",";
    o += "\"requests_ok\":" + String(requestsOk) + ",";
    o += "\"requests_bad\":" + String(requestsBad) + ",";
    o += "\"watchdog_stops\":" + String(watchdogStops) + ",";
    o += "\"free_heap\":" + String(ESP.getFreeHeap()) + ",";
    o += "\"min_free_heap\":" + String(ESP.getMinFreeHeap());
    o += "}";
    return o;
}

void handleLine(char* text) {
    char* id = strtok(text, " ");
    char* cmd = strtok(nullptr, " ");
    if (!id || !cmd || strlen(cmd) != 1) {
        requestsBad++;
        if (id) reply(id, 400, "Bad request");
        return;
    }
    lastRequest = millis();
    if (cmd[0] == 'M') {
        int requestedSpeed, requestedDir;
        char* s = strtok(nullptr, " ");
        char* d = strtok(nullptr, " ");
        if (!parseInt(s, 0, 255, requestedSpeed) || !parseInt(d, -1, 1, requestedDir) ||
            requestedDir == 0 || strtok(nullptr, " ")) {
            requestsBad++;
            reply(id, 400, "Invalid args");
            return;
        }
        speed = requestedSpeed;
        direction = requestedDir;
        setMotor(speed, direction);
        // As with HTTP: OK means the PWM is applied, not queued (waits out a reversal coast).
        while (motorOutput.pending()) {
            updateMotor();
            delay(1);
        }
        remoteMode = speed > 0;
        lastCommand = millis();
        requestsOk++;
        reply(id, 200, "OK");
    } else if (cmd[0] == 'X') {
        stopMotor();
        requestsOk++;
        reply(id, 200, "STOP");
    } else if (cmd[0] == 'S') {
        requestsOk++;
        reply(id, 200, statusJson());
    } else {
        requestsBad++;
        reply(id, 400, "Unknown command");
    }
}

void serviceSerial() {
    while (Serial.available() > 0) {
        char c = (char)Serial.read();
        if (c == '\r') continue;
        if (c == '\n') {
            if (!lineOverflow && lineLen > 0) {
                line[lineLen] = '\0';
                handleLine(line);
            } else if (lineOverflow) {
                requestsBad++;
            }
            lineLen = 0;
            lineOverflow = false;
        } else if (lineLen < CMD_LINE_MAX) {
            line[lineLen++] = c;
        } else {
            lineOverflow = true;  // drop the whole line; the PC times out and retries
        }
    }
}

void handleButton() {
    bool raw = (digitalRead(BUTTON) == LOW);
    if (raw != lastRaw) {
        lastChange = millis();
        lastRaw = raw;
    }
    if (millis() - lastChange <= 30 || raw == stablePressed) return;

    stablePressed = raw;
    if (raw) {
        pressStart = millis();
        return;
    }
    unsigned long duration = millis() - pressStart;
    if (duration >= 800) {
        direction *= -1;
    } else {
        speedIndex = (speedIndex + 1) % 5;
        speed = speedLevels[speedIndex];
    }
    remoteMode = false;
    setMotor(speed, direction);
}

void setup() {
    digitalWrite(MOTOR_A, LOW);
    digitalWrite(MOTOR_B, LOW);
    pinMode(MOTOR_A, OUTPUT);
    pinMode(MOTOR_B, OUTPUT);
    pinMode(BUTTON, INPUT_PULLUP);
    analogWriteFrequency(MOTOR_A, MOTOR_PWM_HZ);
    analogWriteFrequency(MOTOR_B, MOTOR_PWM_HZ);
    Serial.setRxBufferSize(1024);
    Serial.begin(USB_BAUD);
    stopMotor();
    bootId = String(esp_random(), HEX);
    Serial.printf("\n# USBVER BOOT_ID=%s RESET=%s BAUD=%d\n", bootId.c_str(),
                  resetReasonName(esp_reset_reason()), USB_BAUD);
}

void loop() {
    updateMotor();
    serviceSerial();
    handleButton();
    if (remoteMode && millis() - lastCommand > TIMEOUT_MS) {
        watchdogStops++;
        stopMotor();
        Serial.printf("# T=%lu WATCHDOG_STOP\n", millis());
    }
    updateMotor();
    delay(1);
}
#endif  // USBVER
