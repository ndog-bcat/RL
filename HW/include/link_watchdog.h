#pragma once
#include <stdint.h>

// Self-recovery for "ESP alive but unreachable" outages seen in the 2026-12 recordings:
// the host polls at least once per second during a session, so HTTP silence after an
// active session means the link is stuck. Ladder:
//   silence >= HTTP_SILENCE_RECONNECT_MS -> Wi-Fi reconnect (same boot_id, host auto-recovers)
//   still silent RECONNECT_GRACE_MS later -> restart (host sees new boot_id)
//   Wi-Fi down >= WIFI_DOWN_RESTART_MS    -> restart
// Flapping: in old logs a link that recovered without a reboot failed again after a median
// 2.4s, while after a reboot it lasted a median 84s. So a second gap that starts within
// FLAP_WINDOW_MS of the previous gap ending restarts after FLAP_RESTART_MS of silence.
// Link lost (2026-12-09): an outage of an established link (>= ESTABLISHED_MS of requests
// without a gap) restarts after LINK_LOST_RESTART_MS of silence, Wi-Fi down or not, instead of
// waiting 8s + 10s. Rig logs: a restarted board answers again ~2.1s after boot (median, n=57),
// while a self-recovered link mostly drops again within seconds. A host that is merely holding
// (one /stop after a reboot, then waiting) has not established the link, so it keeps the slow
// ladder above and a restart cannot repeat itself during the host's resume delay.
// Exception (2026-12-09 rig run: a link that died 0.1s after a restart waited 28s): a boot that
// follows a self-restart treats its link as established from the first request, unless
// QUICK_CHAIN_MAX boots in a row never established a link (a host holding with a long resume
// delay); main.cpp keeps that count across restarts and arms the rule.
// The firmware 1.5s motor watchdog has already stopped remote driving long before.
constexpr uint32_t HTTP_SILENCE_RECONNECT_MS = 8000;
constexpr uint32_t RECONNECT_GRACE_MS = 10000;
constexpr uint32_t WIFI_DOWN_RESTART_MS = 20000;
constexpr uint32_t GAP_MS = 2000;            // host polls >= 1 Hz; longer silence is an outage
constexpr uint32_t FLAP_WINDOW_MS = 60000;
constexpr uint32_t FLAP_RESTART_MS = 3000;
constexpr uint32_t ESTABLISHED_MS = 5000;
constexpr uint32_t LINK_LOST_RESTART_MS = 3000;
constexpr uint32_t QUICK_CHAIN_MAX = 3;

enum class LinkAction { None, Reconnect, Restart };
enum class RestartCause : uint32_t { None = 0, HttpSilence = 1, WifiDown = 2, Flapping = 3, LinkLost = 4 };

inline const char* restartCauseName(RestartCause cause) {
    switch (cause) {
        case RestartCause::HttpSilence: return "HTTP_SILENCE";
        case RestartCause::WifiDown:    return "WIFI_DOWN";
        case RestartCause::Flapping:    return "FLAPPING";
        case RestartCause::LinkLost:    return "LINK_LOST";
        default:                        return "";
    }
}

class LinkWatchdog {
public:
    // Any HTTP request proves the host can reach us and (re)starts a session.
    void onHttp(uint32_t now) {
        if (gapOpen) {
            gapOpen = false;
            lastGapEnd = now;
            hadGap = true;
            gapsEnded++;
            healthySince = now;
        }
        if (!sessionActive) healthySince = now;
        lastHttp = now;
        sessionActive = true;
        reconnected = false;
    }

    // Set at boot: this boot follows a self-restart, so a lost link restarts quickly at once.
    void armQuickRestart(bool on) { quickArmed = on; }

    // Physical-button use means no host is expected; never reset under the user.
    void onLocalControl() {
        sessionActive = false;
        reconnected = false;
        gapOpen = false;
        hadGap = false;
    }

    // localDriving: motor running from the button; suppress all actions then.
    LinkAction update(uint32_t now, bool wifiConnected, bool localDriving) {
        if (!wifiConnected) {
            if (!wifiDown) {
                wifiDown = true;
                downSince = now;
            }
        } else {
            wifiDown = false;
        }
        if (localDriving) return LinkAction::None;
        if (wifiDown && uint32_t(now - downSince) >= WIFI_DOWN_RESTART_MS) {
            return restart(RestartCause::WifiDown);
        }
        if (!sessionActive) return LinkAction::None;
        uint32_t silence = now - lastHttp;
        if (!gapOpen && silence >= GAP_MS) {
            gapOpen = true;
            // A gap starts when the last request arrived (lastHttp).
            flapping = hadGap && uint32_t(lastHttp - lastGapEnd) <= FLAP_WINDOW_MS;
            established = quickArmed || uint32_t(lastHttp - healthySince) >= ESTABLISHED_MS;
        }
        if (!gapOpen && uint32_t(lastHttp - healthySince) >= ESTABLISHED_MS) everEstablished = true;
        if (gapOpen && flapping && silence >= FLAP_RESTART_MS) {
            return restart(RestartCause::Flapping);
        }
        if (gapOpen && established && silence >= LINK_LOST_RESTART_MS) {
            return restart(RestartCause::LinkLost);
        }
        if (wifiDown) return LinkAction::None;  // Auto-reconnect is already running.
        if (!reconnected && silence >= HTTP_SILENCE_RECONNECT_MS) {
            reconnected = true;
            reconnectAt = now;
            reconnects++;
            return LinkAction::Reconnect;
        }
        if (reconnected && uint32_t(now - reconnectAt) >= RECONNECT_GRACE_MS) {
            return restart(RestartCause::HttpSilence);
        }
        return LinkAction::None;
    }

    uint32_t httpSilenceMs(uint32_t now) const { return sessionActive ? now - lastHttp : 0; }
    uint32_t wifiDownMs(uint32_t now) const { return wifiDown ? now - downSince : 0; }
    bool active() const { return sessionActive; }
    bool gapInProgress() const { return gapOpen; }
    bool quickRestartArmed() const { return quickArmed; }
    bool linkEstablished() const { return everEstablished; }
    uint32_t reconnectCount() const { return reconnects; }
    uint32_t gapCount() const { return gapsEnded; }
    RestartCause restartCause() const { return cause; }

private:
    LinkAction restart(RestartCause why) {
        cause = why;
        sessionActive = false;  // One restart per lost session, never a loop.
        gapOpen = false;
        return LinkAction::Restart;
    }

    bool sessionActive = false;
    bool reconnected = false;
    bool wifiDown = false;
    bool gapOpen = false;
    bool hadGap = false;
    bool flapping = false;
    bool established = false;
    bool quickArmed = false;
    bool everEstablished = false;
    uint32_t lastHttp = 0;
    uint32_t healthySince = 0;
    uint32_t reconnectAt = 0;
    uint32_t downSince = 0;
    uint32_t lastGapEnd = 0;
    uint32_t reconnects = 0;
    uint32_t gapsEnded = 0;
    RestartCause cause = RestartCause::None;
};
