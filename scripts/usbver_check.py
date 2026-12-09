"""usbver link check: is the usbver firmware answering on the USB cable, and how fast?

    python -m scripts.usbver_check              list serial ports
    python -m scripts.usbver_check COM7         status + 100 round trips (motor stays off)
    python -m scripts.usbver_check COM7 --spin  also drive PWM 210 forward 1 s, reverse 1 s, stop
    python -m scripts.usbver_check COM7 --reset restart the board first (EN pulse through RTS), e.g.
                                                when it does not answer right after an upload

Runs through the same client as real_runner --usbver (UsbverClient), with its watchdog and checks.
Close real_runner and the PlatformIO serial monitor first: only one program can open the port.
"""
import argparse
import json
import sys
import time

import numpy as np
import serial
from serial.tools import list_ports

from dynamics.usbver import DEFAULT_BAUD, UsbverClient


class PrintLog:
    def __init__(self):
        self.errors = []

    def write(self, row):
        if row.get('event') == 'http' and not row.get('success'):
            self.errors.append(row.get('error'))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('port', nargs='?')
    ap.add_argument('--baud', type=int, default=DEFAULT_BAUD)
    ap.add_argument('--n', type=int, default=100, help='status round trips to time')
    ap.add_argument('--spin', action='store_true', help='drive the motor briefly (keep paws and hands clear)')
    ap.add_argument('--reset', action='store_true', help='restart the board first (EN pulse via RTS, motor stops)')
    args = ap.parse_args()
    if not args.port:
        for p in list_ports.comports():
            print(f'{p.device:8s} {p.description}')
        print('\nusage: python -m scripts.usbver_check COMx  (the board is usually "CP210x" or "CH340")')
        return 0

    if args.reset:
        s = serial.Serial()
        s.port, s.baudrate = args.port, args.baud
        s.dtr = s.rts = False
        s.open()
        s.rts = True  # auto-reset circuit: RTS pulls EN low while IO0 stays released -> normal boot
        time.sleep(.1)
        s.rts = False
        s.close()
        time.sleep(1.)
        print('board restarted')

    log = PrintLog()
    client = UsbverClient(args.port, log, dict, baud=args.baud)
    try:
        client.stop()
        status = client.status()
    except Exception as exc:
        print(f'FAIL: no usbver reply on {args.port} at {args.baud} baud: {exc}')
        lines = list(client.session.diagnostics)[-5:]
        if lines:
            print('  last lines from the board:', *lines, sep='\n    ')
        print('  check: right after an upload the board may still be in download mode -> press EN or rerun with --reset;')
        print('         usbver firmware uploaded (pio run -e usbver -t upload)? port free? data cable (not charge-only)?')
        client.session.close()
        return 1
    print('OK: usbver firmware answers')
    print(json.dumps({k: status.get(k) for k in ('boot_id', 'link', 'reset_reason', 'usb_baud', 'motor_pwm_hz',
                                                  'motor_pwm', 'requests_ok', 'requests_bad')}, ensure_ascii=False))

    lat = []
    for _ in range(args.n):
        t = time.perf_counter()
        client.status()
        lat.append((time.perf_counter() - t) * 1000)
    lat = np.array(lat)
    print(f'status round trip over {args.n}: median {np.median(lat):.1f} ms, p95 {np.percentile(lat, 95):.1f} ms, '
          f'max {lat.max():.1f} ms, failures {len(log.errors)}')

    if args.spin:
        print('spin: +210 for 1 s, -210 for 1 s, stop')
        for pwm, direction in ((210, 1), (210, -1)):
            t_end = time.perf_counter() + 1.
            while time.perf_counter() < t_end:
                client.set_motor(pwm, direction)  # resent like the 0.7 s keepalive, here every 0.3 s
                time.sleep(.3)
        client.stop()
        print('motor after stop:', client.status()['motor_pwm'])

    client.stop()
    client.session.close()
    if log.errors:
        print('errors:', *log.errors[:5], sep='\n  ')
    return 0 if not log.errors else 1


if __name__ == '__main__':
    sys.exit(main())
