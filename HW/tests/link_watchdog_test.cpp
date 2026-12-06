#include <cassert>
#include <cstdio>
#include "link_watchdog.h"

// Host polls every `period` ms from `from` to `to` (inclusive of from).
static void poll(LinkWatchdog& w, uint32_t from, uint32_t to, uint32_t period = 1000) {
    for (uint32_t t = from; t <= to; t += period) {
        w.onHttp(t);
        assert(w.update(t, true, false) == LinkAction::None);
    }
}

int main() {
    // Idle board (no host yet) never reconnects or restarts while Wi-Fi is up.
    {
        LinkWatchdog w;
        for (uint32_t t = 0; t < 120000; t += 100) assert(w.update(t, true, false) == LinkAction::None);
    }
    // Normal polling with jitter never acts.
    {
        LinkWatchdog w;
        poll(w, 0, 300000, 1300);
        assert(w.gapCount() == 0);
    }
    // First outage: silence -> reconnect at 8s -> restart 10s later, exactly once.
    {
        LinkWatchdog w;
        w.onHttp(1000);
        assert(w.update(8999, true, false) == LinkAction::None);
        assert(w.update(9000, true, false) == LinkAction::Reconnect);
        assert(w.update(9500, true, false) == LinkAction::None);
        assert(w.update(18999, true, false) == LinkAction::None);
        assert(w.update(19000, true, false) == LinkAction::Restart);
        assert(w.restartCause() == RestartCause::HttpSilence);
        assert(!w.active());
        for (uint32_t t = 19100; t < 80000; t += 100) assert(w.update(t, true, false) == LinkAction::None);
    }
    // Flapping: a second outage within 60s of the first one ending restarts after 3s.
    {
        LinkWatchdog w;
        poll(w, 0, 10000);
        assert(w.update(12000, true, false) == LinkAction::None);  // first gap, wait
        poll(w, 13000, 20000);                                      // self-recovered
        assert(w.gapCount() == 1);
        assert(w.update(22000, true, false) == LinkAction::None);
        assert(w.update(22999, true, false) == LinkAction::None);
        assert(w.update(23000, true, false) == LinkAction::Restart);
        assert(w.restartCause() == RestartCause::Flapping);
    }
    // A second outage more than 60s after the previous one is treated as a first outage.
    {
        LinkWatchdog w;
        poll(w, 0, 10000);
        w.update(12000, true, false);
        poll(w, 13000, 80000);  // gap ended at 13000; next gap starts at 80000
        assert(w.update(83000, true, false) == LinkAction::None);
        assert(w.update(88000, true, false) == LinkAction::Reconnect);
    }
    // Host traffic after the reconnect cancels the pending slow restart; a quick
    // re-failure then counts as flapping.
    {
        LinkWatchdog w;
        w.onHttp(0);
        assert(w.update(8000, true, false) == LinkAction::Reconnect);
        w.onHttp(9000);
        assert(w.update(10999, true, false) == LinkAction::None);
        assert(w.update(11000, true, false) == LinkAction::None);   // gap opens
        assert(w.update(12000, true, false) == LinkAction::Restart);
        assert(w.restartCause() == RestartCause::Flapping);
    }
    // Wi-Fi down for 20s restarts even without a session; recovery cancels it.
    {
        LinkWatchdog w;
        assert(w.update(1000, false, false) == LinkAction::None);
        assert(w.update(15000, true, false) == LinkAction::None);
        assert(w.update(16000, false, false) == LinkAction::None);
        assert(w.update(35999, false, false) == LinkAction::None);
        assert(w.update(36000, false, false) == LinkAction::Restart);
        assert(w.restartCause() == RestartCause::WifiDown);
    }
    // Local button driving suppresses every action and clears flap history.
    {
        LinkWatchdog w;
        poll(w, 0, 10000);
        w.update(12000, true, false);
        poll(w, 13000, 20000);
        for (uint32_t t = 20000; t < 60000; t += 100) assert(w.update(t, false, true) == LinkAction::None);
        w.onLocalControl();
        assert(w.update(70000, true, false) == LinkAction::None);
    }
    // millis() wraparound.
    {
        LinkWatchdog w;
        w.onHttp(0xFFFFF000u);
        assert(w.update(0xFFFFF000u + 7999, true, false) == LinkAction::None);
        assert(w.update(0xFFFFF000u + 8000, true, false) == LinkAction::Reconnect);
        LinkWatchdog f;
        poll(f, 0xFFFF0000u, 0xFFFF0000u + 5000);
        f.update(0xFFFF0000u + 7000, true, false);
        uint32_t last = 0xFFFF0000u + 8000;
        for (int i = 0; i < 62; ++i, last += 1000) {  // 61s of polling, crossing zero
            f.onHttp(last);
            assert(f.update(last, true, false) == LinkAction::None);
        }
        last -= 1000;  // last request time; previous gap ended 61s earlier -> outside window
        assert(f.update(last + 3000, true, false) == LinkAction::None);
        f.onHttp(last + 4000);  // second gap ended (recovered) after the wrap
        last += 4000;
        for (int i = 1; i <= 5; ++i) f.onHttp(last + 1000 * i);
        last += 5000;
        assert(f.update(last + 2999, true, false) == LinkAction::None);
        assert(f.update(last + 3000, true, false) == LinkAction::Restart);
    }
    std::puts("link_watchdog_test OK");
    return 0;
}
