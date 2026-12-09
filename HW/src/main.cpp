// Wi-Fi/HTTP build (env esp32dev). The USB serial build is main_usbver.cpp (env usbver).
#ifndef USBVER
#include <Arduino.h>
#include <WiFi.h>
#include <WebServer.h>
#include <esp_system.h>
#include <esp_attr.h>
#include "wifi_secrets.h"
#include "reversal_guard.h"
#include "link_watchdog.h"

constexpr int MOTOR_A = 25;
constexpr int MOTOR_B = 26;
// Motor PWM carrier (TC618CS inputs on GPIO25/26). The toy dynamics model, the simulator and every
// trained policy assume 1 kHz (the Arduino-ESP32 default); another carrier changes PWM -> speed.
constexpr int MOTOR_PWM_HZ = 1000;
constexpr int BUTTON = 27;
constexpr unsigned long TIMEOUT_MS = 1500;
WebServer server(80);
String bootId;
int speed = 0;
int direction = 1;
bool remoteMode = false;
unsigned long lastCommand = 0;

const int speedLevels[] = {0, 64, 128, 192, 255};
int speedIndex = 0;
bool lastRaw = false;
bool stablePressed = false;
unsigned long lastChange = 0;
unsigned long pressStart = 0;

int appliedSpeed = -1;
int appliedDirection = 1;
ReversalGuard motorOutput;
LinkWatchdog linkGuard;

// Wi-Fi diagnostics, updated from the network event task.
volatile uint32_t wifiDisconnects = 0;
volatile uint32_t wifiLastReason = 0;
volatile uint32_t wifiLastDisconnectMs = 0;
volatile uint32_t wifiGotIpCount = 0;

// Survives ESP.restart() (not power-on/EN) so the next boot can report why it restarted.
constexpr uint32_t PERSIST_MAGIC = 0x4C4E4B31;  // "LNK1"
RTC_NOINIT_ATTR uint32_t persistMagic;
RTC_NOINIT_ATTR uint32_t persistCause;
RTC_NOINIT_ATTR uint32_t persistSelfRestarts;
RTC_NOINIT_ATTR uint32_t persistDisconnects;
RTC_NOINIT_ATTR uint32_t persistLastReason;
RTC_NOINIT_ATTR uint32_t persistReconnects;
RTC_NOINIT_ATTR uint32_t persistGaps;
RTC_NOINIT_ATTR uint32_t persistMinFreeHeap;
RTC_NOINIT_ATTR uint32_t persistUptimeMs;
RTC_NOINIT_ATTR uint32_t persistQuickChain;
RestartCause bootCause = RestartCause::None;
uint32_t selfRestarts = 0;      // consecutive self-restarts without a power-on/EN reset
uint32_t prevDisconnects = 0;   // previous boot's counters, valid only after a self-restart
uint32_t prevLastReason = 0;
uint32_t prevReconnects = 0;
uint32_t prevGaps = 0;
uint32_t prevMinFreeHeap = 0;
uint32_t prevUptimeMs = 0;
uint32_t quickChain = 0;        // boots in a row, after self-restarts, that never established a link
bool gapLogged = false;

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
        return; // 같은 명령의 재전송은 PWM을 끊지 않음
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

bool parsePwm(const String& input, int& result) {
    if (input.length() < 1 || input.length() > 3) return false;
    for (unsigned int i = 0; i < input.length(); ++i) {
        if (input[i] < '0' || input[i] > '9') return false;
    }
    result = input.toInt();
    return result >= 0 && result <= 255;
}

void handleMotorCommand() {
    linkGuard.onHttp(millis());
    if (!server.hasArg("speed") || !server.hasArg("dir")) {
        server.send(400, "text/plain", "Missing args");
        return;
    }
    int requestedSpeed;
    String d = server.arg("dir");
    if (!parsePwm(server.arg("speed"), requestedSpeed) ||
        (d != "1" && d != "-1")) {
        server.send(400, "text/plain", "Invalid args");
        return;
    }

    speed = requestedSpeed;
    direction = d.toInt();
    setMotor(speed, direction);
    // Preserve the existing API: OK means the requested PWM was applied,
    // not merely queued. Button reversals are serviced without this wait.
    while (motorOutput.pending()) {
        updateMotor();
        delay(1);
    }
    remoteMode = speed > 0;
    lastCommand = millis();
    server.send(200, "text/plain", "OK");
}

void handleStatus() {
    linkGuard.onHttp(millis());
    String output = "{";
    output += "\"boot_id\":\"" + bootId + "\",";
    output += "\"uptime_ms\":" + String(millis()) + ",";
    output += "\"reset_reason\":\"" + String(resetReasonName(esp_reset_reason())) + "\",";
    output += "\"wifi_status\":" + String((int)WiFi.status()) + ",";
    output += "\"wifi_rssi_dbm\":" + String(WiFi.RSSI()) + ",";
    output += "\"motor_pwm\":" + String(motorOutput.pwm()) + ",";
    output += "\"motor_dir\":" + String(motorOutput.direction()) + ",";
    output += "\"reverse_pending\":" + String(motorOutput.pending() ? "true" : "false") + ",";
    output += "\"reverse_delay_ms\":" + String(REVERSE_COAST_MS) + ",";
    output += "\"motor_pwm_hz\":" + String(MOTOR_PWM_HZ) + ",";
    output += "\"remote_mode\":" + String(remoteMode ? "true" : "false") + ",";
    output += "\"command_age_ms\":" +
        String(remoteMode ? (long)(millis() - lastCommand) : -1L) + ",";
    output += "\"wifi_disconnects\":" + String(wifiDisconnects) + ",";
    output += "\"wifi_last_reason\":" + String(wifiLastReason) + ",";
    output += "\"wifi_last_disconnect_ms\":" + String(wifiLastDisconnectMs) + ",";
    output += "\"wifi_got_ip_count\":" + String(wifiGotIpCount) + ",";
    output += "\"link_reconnects\":" + String(linkGuard.reconnectCount()) + ",";
    output += "\"self_restart_cause\":\"" + String(restartCauseName(bootCause)) + "\",";
    output += "\"self_restarts\":" + String(selfRestarts) + ",";
    output += "\"quick_restart_armed\":" + String(linkGuard.quickRestartArmed() ? "true" : "false") + ",";
    output += "\"quick_chain\":" + String(quickChain) + ",";
    output += "\"prev_wifi_disconnects\":" + String(prevDisconnects) + ",";
    output += "\"prev_wifi_last_reason\":" + String(prevLastReason) + ",";
    output += "\"prev_link_reconnects\":" + String(prevReconnects) + ",";
    output += "\"link_gaps\":" + String(linkGuard.gapCount()) + ",";
    output += "\"prev_link_gaps\":" + String(prevGaps) + ",";
    // Memory: a slow decline across a session would point to a leak in the HTTP/Wi-Fi path.
    output += "\"free_heap\":" + String(ESP.getFreeHeap()) + ",";
    output += "\"min_free_heap\":" + String(ESP.getMinFreeHeap()) + ",";
    output += "\"max_alloc_heap\":" + String(ESP.getMaxAllocHeap()) + ",";
    output += "\"prev_min_free_heap\":" + String(prevMinFreeHeap) + ",";
    output += "\"prev_uptime_ms\":" + String(prevUptimeMs) + ",";
    output += "\"link_watchdog\":{\"silence_reconnect_ms\":" + String(HTTP_SILENCE_RECONNECT_MS) +
        ",\"reconnect_grace_ms\":" + String(RECONNECT_GRACE_MS) +
        ",\"wifi_down_restart_ms\":" + String(WIFI_DOWN_RESTART_MS) +
        ",\"gap_ms\":" + String(GAP_MS) +
        ",\"flap_window_ms\":" + String(FLAP_WINDOW_MS) +
        ",\"flap_restart_ms\":" + String(FLAP_RESTART_MS) +
        ",\"established_ms\":" + String(ESTABLISHED_MS) +
        ",\"link_lost_restart_ms\":" + String(LINK_LOST_RESTART_MS) +
        ",\"quick_chain_max\":" + String(QUICK_CHAIN_MAX) + "}";
    output += "}";
    server.send(200, "application/json", output);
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
    linkGuard.onLocalControl();
    setMotor(speed, direction);
}

void onWifiEvent(arduino_event_id_t event, arduino_event_info_t info) {
    if (event == ARDUINO_EVENT_WIFI_STA_DISCONNECTED) {
        wifiDisconnects = wifiDisconnects + 1;
        wifiLastReason = info.wifi_sta_disconnected.reason;
        wifiLastDisconnectMs = millis();
        Serial.printf("T=%lu WIFI_DISCONNECTED reason=%u rssi=%d count=%lu\n",
                      millis(), (unsigned)info.wifi_sta_disconnected.reason,
                      (int)info.wifi_sta_disconnected.rssi, (unsigned long)wifiDisconnects);
    } else if (event == ARDUINO_EVENT_WIFI_STA_GOT_IP) {
        wifiGotIpCount = wifiGotIpCount + 1;
        Serial.printf("T=%lu WIFI_GOT_IP %s\n", millis(), WiFi.localIP().toString().c_str());
    }
}

void loadPersistedLinkState() {
    bool restartedByUs = esp_reset_reason() == ESP_RST_SW && persistMagic == PERSIST_MAGIC;
    if (restartedByUs) {
        bootCause = (RestartCause)persistCause;
        selfRestarts = persistSelfRestarts;
        prevDisconnects = persistDisconnects;
        prevLastReason = persistLastReason;
        prevReconnects = persistReconnects;
        prevGaps = persistGaps;
        prevMinFreeHeap = persistMinFreeHeap;
        prevUptimeMs = persistUptimeMs;
        quickChain = persistQuickChain;
    }
    linkGuard.armQuickRestart(restartedByUs && quickChain < QUICK_CHAIN_MAX);
    persistMagic = 0;  // Consumed; a later power-on/EN must not reuse stale values.
}

void selfRestart(RestartCause cause) {
    stopMotor();
    persistMagic = PERSIST_MAGIC;
    persistCause = (uint32_t)cause;
    persistSelfRestarts = selfRestarts + 1;
    persistDisconnects = wifiDisconnects;
    persistLastReason = wifiLastReason;
    persistReconnects = linkGuard.reconnectCount();
    persistGaps = linkGuard.gapCount();
    persistMinFreeHeap = ESP.getMinFreeHeap();
    persistUptimeMs = millis();
    persistQuickChain = linkGuard.linkEstablished() ? 0 : quickChain + 1;
    Serial.printf("T=%lu SELF_RESTART cause=%s silence_ms=%lu wifi_down_ms=%lu gaps=%lu "
                  "free_heap=%lu min_free_heap=%lu\n", millis(),
                  restartCauseName(cause), (unsigned long)linkGuard.httpSilenceMs(millis()),
                  (unsigned long)linkGuard.wifiDownMs(millis()),
                  (unsigned long)linkGuard.gapCount(), (unsigned long)ESP.getFreeHeap(),
                  (unsigned long)ESP.getMinFreeHeap());
    Serial.flush();
    delay(50);
    ESP.restart();
}

void serviceLink() {
    uint32_t now = millis();
    bool localDriving = !remoteMode && motorOutput.pwm() > 0;
    LinkAction action = linkGuard.update(now, WiFi.status() == WL_CONNECTED, localDriving);
    if (linkGuard.gapInProgress() != gapLogged) {
        gapLogged = linkGuard.gapInProgress();
        if (gapLogged) {
            Serial.printf("T=%lu HTTP_GAP_START wifi=%d rssi=%d free_heap=%lu\n", now,
                          (int)WiFi.status(), (int)WiFi.RSSI(), (unsigned long)ESP.getFreeHeap());
        } else if (action != LinkAction::Restart) {
            Serial.printf("T=%lu HTTP_GAP_END gaps=%lu\n", now, (unsigned long)linkGuard.gapCount());
        }
    }
    switch (action) {
        case LinkAction::Reconnect:
            Serial.printf("T=%lu LINK_RECONNECT silence_ms=%lu\n", now,
                          (unsigned long)linkGuard.httpSilenceMs(now));
            WiFi.reconnect();
            break;
        case LinkAction::Restart:
            selfRestart(linkGuard.restartCause());
            break;
        default:
            break;
    }
}

void setup() {
    digitalWrite(MOTOR_A, LOW);
    digitalWrite(MOTOR_B, LOW);
    pinMode(MOTOR_A, OUTPUT);
    pinMode(MOTOR_B, OUTPUT);
    pinMode(BUTTON, INPUT_PULLUP);
    analogWriteFrequency(MOTOR_A, MOTOR_PWM_HZ);
    analogWriteFrequency(MOTOR_B, MOTOR_PWM_HZ);
    Serial.begin(115200);
    stopMotor();

    bootId = String(esp_random(), HEX);
    loadPersistedLinkState();
    Serial.printf("BOOT_ID=%s RESET=%s SELF_RESTART=%s COUNT=%lu\n", bootId.c_str(),
                  resetReasonName(esp_reset_reason()), restartCauseName(bootCause),
                  (unsigned long)selfRestarts);

    WiFi.onEvent(onWifiEvent);
    WiFi.mode(WIFI_STA);
    WiFi.setAutoReconnect(true);
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
    WiFi.setSleep(false);
    Serial.print("Connecting to SSID: ");
    Serial.println(WIFI_SSID);

    unsigned long started = millis();
    while (WiFi.status() != WL_CONNECTED && millis() - started < 30000) {
        delay(250);
    }
    if (WiFi.status() == WL_CONNECTED) {
        Serial.print("ESP32 IP: ");
        Serial.println(WiFi.localIP());
    } else {
        Serial.println("Wi-Fi connection failed");
    }

    server.on("/motor", HTTP_GET, handleMotorCommand);
    server.on("/status", HTTP_GET, handleStatus);
    server.on("/stop", HTTP_GET, []() {
        linkGuard.onHttp(millis());
        stopMotor();
        server.send(200, "text/plain", "STOP");
    });
    server.begin();
    Serial.println("HTTP server started");
}

void loop() {
    updateMotor();
    server.handleClient();
    handleButton();
    serviceLink();
    if (remoteMode && millis() - lastCommand > TIMEOUT_MS) {
        stopMotor();
    }
    updateMotor();
    delay(1);
}
#endif  // !USBVER
