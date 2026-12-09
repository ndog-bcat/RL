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
    // A link that was never established (one /stop after a reboot, then the host waits):
    // silence -> reconnect at 8s -> restart 10s later, exactly once.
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
    // A second outage more than 60s after the previous one is not flapping; the link was
    // established again, so it is a link-lost restart after 3s.
    {
        LinkWatchdog w;
        poll(w, 0, 10000);
        w.update(12000, true, false);
        poll(w, 13000, 80000);  // gap ended at 13000; next gap starts at 80000
        assert(w.update(82999, true, false) == LinkAction::None);
        assert(w.update(83000, true, false) == LinkAction::Restart);
        assert(w.restartCause() == RestartCause::LinkLost);
    }
    // Established link (>= 5s of requests) lost for the first time: restart after 3s of silence.
    {
        LinkWatchdog w;
        poll(w, 0, 10000);
        assert(w.update(12000, true, false) == LinkAction::None);   // gap opens
        assert(w.update(12999, true, false) == LinkAction::None);
        assert(w.update(13000, true, false) == LinkAction::Restart);
        assert(w.restartCause() == RestartCause::LinkLost);
        assert(!w.active());
        for (uint32_t t = 13100; t < 80000; t += 100) assert(w.update(t, true, false) == LinkAction::None);
    }
    // Same with Wi-Fi itself down: no 20s wait.
    {
        LinkWatchdog w;
        poll(w, 0, 10000);
        assert(w.update(11000, false, false) == LinkAction::None);
        assert(w.update(12999, false, false) == LinkAction::None);
        assert(w.update(13000, false, false) == LinkAction::Restart);
        assert(w.restartCause() == RestartCause::LinkLost);
    }
    // A blip shorter than 3s recovers without a restart.
    {
        LinkWatchdog w;
        poll(w, 0, 10000);
        assert(w.update(12500, true, false) == LinkAction::None);
        poll(w, 12900, 20000);
        assert(w.gapCount() == 1);
    }
    // Short session (< 5s of requests) keeps the slow ladder.
    {
        LinkWatchdog w;
        poll(w, 0, 4000);
        assert(w.update(7000, true, false) == LinkAction::None);
        assert(w.update(11999, true, false) == LinkAction::None);
        assert(w.update(12000, true, false) == LinkAction::Reconnect);
    }
    // Host holding after a reboot with a 5s resume delay never triggers a second restart:
    // new boot, one /stop, 5s silence, then the resume and normal polling.
    {
        LinkWatchdog w;
        w.onHttp(2000);
        for (uint32_t t = 2000; t < 7000; t += 10) assert(w.update(t, true, false) == LinkAction::None);
        poll(w, 7000, 30000);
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
        assert(f.update(last + 2999, true, false) == LinkAction::None);
        assert(f.update(last + 3000, true, false) == LinkAction::Restart);
        assert(f.restartCause() == RestartCause::LinkLost);  // not flapping across the wrap
        // Flapping window and established-link time across the wrap.
        LinkWatchdog g;
        for (uint32_t i = 0; i <= 6000; i += 1000) g.onHttp(0xFFFFF000u + i);  // crosses zero at +4096
        assert(g.update(0xFFFFF000u + 8000, true, false) == LinkAction::None);  // gap opens
        g.onHttp(0xFFFFF000u + 8500);                          // recovered
        g.onHttp(0xFFFFF000u + 9500);
        assert(g.update(0xFFFFF000u + 12499, true, false) == LinkAction::None);
        assert(g.update(0xFFFFF000u + 12500, true, false) == LinkAction::Restart);
        assert(g.restartCause() == RestartCause::Flapping);
    }
    // Boot after a self-restart (armed): a link that dies right after the host resumes restarts
    // after 3s instead of the 18s ladder (2026-12-09: 28s outage).
    {
        LinkWatchdog w;
        w.armQuickRestart(true);
        assert(w.update(500, true, false) == LinkAction::None);   // no host yet: nothing
        w.onHttp(2000);                                            // host resumes
        w.onHttp(2100);
        assert(w.update(4099, true, false) == LinkAction::None);
        assert(w.update(4100, true, false) == LinkAction::None);  // gap opens
        assert(w.update(5099, true, false) == LinkAction::None);
        assert(w.update(5100, true, false) == LinkAction::Restart);
        assert(w.restartCause() == RestartCause::LinkLost);
        assert(!w.linkEstablished());                              // chain grows in main.cpp
    }
    // Armed boot with no host at all never restarts while Wi-Fi is up.
    {
        LinkWatchdog w;
        w.armQuickRestart(true);
        for (uint32_t t = 0; t < 120000; t += 100) assert(w.update(t, true, false) == LinkAction::None);
    }
    // Not armed (chain limit reached or power-on boot): a host holding with one /stop keeps
    // the slow ladder, so a 5s resume delay cannot cause a restart.
    {
        LinkWatchdog w;
        w.armQuickRestart(false);
        w.onHttp(1000);
        for (uint32_t t = 1000; t < 6000; t += 10) assert(w.update(t, true, false) == LinkAction::None);
    }
    // linkEstablished() becomes true after 5s of requests (resets the chain in main.cpp).
    {
        LinkWatchdog w;
        poll(w, 0, 4000);
        assert(!w.linkEstablished());
        poll(w, 5000, 5000);
        assert(w.linkEstablished());
    }
    std::puts("link_watchdog_test OK");
    return 0;
}
