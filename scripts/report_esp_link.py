"""Summarize ESP32 link health from recording logs (commands.jsonl).

For each session: communication outages and how they ended (self-recovered, firmware
self-restart, EN/power reset), plus the firmware Wi-Fi diagnostics added 2026-12-06
(disconnect count and reason, link reconnects, self-restart cause).

    python scripts/report_esp_link.py datasets/dynamics/raw
    python scripts/report_esp_link.py datasets/dynamics/raw/<session> --details
"""
import argparse
import json
from pathlib import Path

# Common ESP-IDF wifi_err_reason_t codes.
WIFI_REASONS = {
    1: 'UNSPECIFIED', 2: 'AUTH_EXPIRE', 3: 'AUTH_LEAVE', 4: 'ASSOC_EXPIRE', 8: 'ASSOC_LEAVE',
    15: '4WAY_HANDSHAKE_TIMEOUT', 200: 'BEACON_TIMEOUT', 201: 'NO_AP_FOUND', 202: 'AUTH_FAIL',
    203: 'ASSOC_FAIL', 204: 'HANDSHAKE_TIMEOUT', 205: 'CONNECTION_FAIL',
}


def reason_name(code):
    return f'{code} {WIFI_REASONS.get(code, "")}'.strip() if code else '-'


def event_time(event, previous):
    return event.get('t') or event.get('t_send') or event.get('t_ack') or previous


def analyze(path):
    events = [json.loads(line) for line in path.open(encoding='utf-8') if line.strip()]
    if not events:
        return None
    start = event_time(events[0], 0.)
    now = start
    outages, current, statuses = [], None, []
    for event in events:
        now = event_time(event, now)
        kind = event.get('event')
        status = event.get('firmware_status')
        if isinstance(status, dict):
            statuses.append(status)
        if kind == 'communication_uncertain' and current is None:
            current = dict(start=now - start, end=None, outcome='unresolved')
        elif current is not None and kind == 'communication_recovered':
            current.update(end=now - start, outcome='self-recovered (same boot)')
            outages.append(current)
            current = None
        elif current is not None and kind == 'board_reboot':
            cause = (status or {}).get('self_restart_cause') or ''
            reset = (status or {}).get('reset_reason', '?')
            current.update(end=now - start, outcome=(f'firmware self-restart ({cause})' if cause
                                                     else f'reset by EN/power ({reset})'))
            outages.append(current)
            current = None
    if current is not None:
        outages.append(current)
    return dict(duration=now - start, outages=outages, statuses=statuses)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('path', type=Path, help='Session folder or a folder of sessions')
    parser.add_argument('--details', action='store_true', help='List every outage')
    args = parser.parse_args()
    files = ([args.path / 'commands.jsonl'] if (args.path / 'commands.jsonl').exists()
             else sorted(args.path.glob('*/commands.jsonl')))
    if not files:
        parser.error(f'No commands.jsonl under {args.path}')
    for file in files:
        result = analyze(file)
        if result is None:
            continue
        outages = result['outages']
        outcomes = {}
        for outage in outages:
            outcomes[outage['outcome']] = outcomes.get(outage['outcome'], 0) + 1
        print(f"\n== {file.parent.name}  ({result['duration']:.0f}s, {len(outages)} outages)")
        for outcome, count in sorted(outcomes.items()):
            print(f'   {count:3d} x {outcome}')
        durations = sorted(o['end'] - o['start'] for o in outages if o['end'] is not None)
        if durations:
            print(f'   outage length: median {durations[len(durations)//2]:.1f}s, max {durations[-1]:.1f}s')
        diag = [s for s in result['statuses'] if 'wifi_disconnects' in s]
        if not diag:
            print('   firmware Wi-Fi diagnostics: not reported (firmware before 2026-12-06)')
        else:
            boots = {}
            for status in diag:
                boots.setdefault(status['boot_id'], []).append(status)
            for boot, history in boots.items():
                first, status = history[0], history[-1]
                print(f"   boot {boot}: reset={status.get('reset_reason')} "
                      f"self_restart={status.get('self_restart_cause') or '-'} "
                      f"wifi_disconnects={status['wifi_disconnects']} "
                      f"last_reason={reason_name(status.get('wifi_last_reason'))} "
                      f"link_reconnects={status.get('link_reconnects')} "
                      f"gaps={status.get('link_gaps', '-')} rssi={status.get('wifi_rssi_dbm')}")
                if 'free_heap' in status:
                    span = (status['uptime_ms'] - first['uptime_ms']) / 1000
                    print(f"      heap: free {first['free_heap']} -> {status['free_heap']} over {span:.0f}s, "
                          f"min {status['min_free_heap']}, largest block {status['max_alloc_heap']}")
                if status.get('self_restart_cause'):
                    print(f"      previous boot before self-restart: uptime="
                          f"{status.get('prev_uptime_ms', 0)/1000:.0f}s wifi_disconnects="
                          f"{status.get('prev_wifi_disconnects')} last_reason="
                          f"{reason_name(status.get('prev_wifi_last_reason'))} "
                          f"link_reconnects={status.get('prev_link_reconnects')} "
                          f"gaps={status.get('prev_link_gaps', '-')} "
                          f"min_free_heap={status.get('prev_min_free_heap', '-')}")
        if args.details:
            for outage in outages:
                end = f"{outage['end']:.1f}s" if outage['end'] is not None else 'end of log'
                print(f"   {outage['start']:7.1f}s -> {end}: {outage['outcome']}")


if __name__ == '__main__':
    main()
