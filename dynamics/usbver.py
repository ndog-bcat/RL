"""usbver: drive the ESP32 over the USB serial cable instead of Wi-Fi/HTTP.

Firmware: HW/src/main_usbver.cpp (`pio run -e usbver -t upload`). Each HTTP request of the Wi-Fi build
becomes one line, and the reply carries the same body:
    "<id> M <speed> <dir>" -> "@<id> 200 OK"      (GET /motor)
    "<id> X"               -> "@<id> 200 STOP"    (GET /stop)
    "<id> S"               -> "@<id> 200 {json}"  (GET /status, same keys the client validates)
Lines starting with anything but "@" are firmware diagnostics or bootloader text and are kept in
SerialSession.diagnostics.

SerialSession looks like the requests.Session that MeasuredClient uses, so every safety rule of the
HTTP client is kept as is: request budgets and retries, boot-id checks (reboot -> REBOOT_HOLD),
output/ACK agreement, recovery stop verification and the 1.5 s firmware watchdog. A pulled cable
or a serial error raises requests.ConnectionError (-> COMM_UNAVAILABLE); the port is reopened on
the next request, so plugging the cable back in recovers the link. Reopening may reset the board,
which the client then handles as a reboot.

usage: RawPWMMotorWorker(..., ip='COM7', client_factory=UsbverClient)   (real_runner --usbver COM7)
"""
import json
import threading
import time
from collections import deque

import requests
import serial

from .motor import MeasuredClient

DEFAULT_BAUD = 460800  # must match USB_BAUD in platformio.ini [env:usbver]
COMMANDS = {'/motor': 'M', '/stop': 'X', '/status': 'S'}


def _timeout_s(timeout):
    """Seconds to wait for a reply, from a number or a urllib3 Timeout (its total budget)."""
    if timeout is None:
        return 1.
    if isinstance(timeout, (int, float)):
        return float(timeout)
    total = getattr(timeout, 'total', None)
    if isinstance(total, (int, float)):
        return float(total)
    parts = [getattr(timeout, a, None) for a in ('connect_timeout', 'read_timeout')]
    parts = [p for p in parts if isinstance(p, (int, float))]
    return float(sum(parts)) if parts else 1.


class SerialResponse:
    def __init__(self, status_code, text):
        self.status_code, self.text = status_code, text

    def json(self):
        return json.loads(self.text)


class SerialSession:
    """requests.Session stand-in: GET /motor, /stop and /status as one serial line each."""
    trust_env = False

    def __init__(self, port, baud=DEFAULT_BAUD, serial_factory=None):
        self.port, self.baud = port, baud
        self._factory = serial_factory or self._open_port
        self._ser = None
        self._request_lock = threading.Lock()
        self._cond = threading.Condition()
        self._replies = {}
        self._next_id = 1
        self.diagnostics = deque(maxlen=200)
        self.opens = 0
        self.closed = False

    def _open_port(self):
        ser = serial.Serial()
        ser.port, ser.baudrate = self.port, self.baud
        ser.timeout, ser.write_timeout = .05, .2
        # DevKit boards wire DTR/RTS to EN/IO0 for auto-reset: keep both released on open.
        ser.dtr = ser.rts = False
        ser.open()
        return ser

    def _ensure_open(self):
        if self._ser is not None:
            return self._ser
        if self.closed:
            raise requests.ConnectionError('USB serial session closed')
        try:
            ser = self._factory()
        except (serial.SerialException, OSError, ValueError) as exc:
            raise requests.ConnectionError(f'USB serial {self.port}: {exc}') from exc
        with self._cond:
            self._ser = ser
            self._replies.clear()
        self.opens += 1
        threading.Thread(target=self._read_loop, args=(ser,), daemon=True).start()
        return ser

    def _drop(self, ser):
        with self._cond:
            if self._ser is ser:
                self._ser = None
            self._cond.notify_all()
        try:
            ser.close()
        except Exception:
            pass

    def _read_loop(self, ser):
        buf = b''
        while self._ser is ser:
            try:
                chunk = ser.read(max(1, ser.in_waiting))
            except Exception:  # unplugged cable, closed port
                self._drop(ser)
                return
            if not chunk:
                continue
            buf += chunk
            while b'\n' in buf:
                raw, buf = buf.split(b'\n', 1)
                text = raw.decode('ascii', 'replace').strip()
                if text.startswith('@'):
                    head, _, rest = text[1:].partition(' ')
                    code, _, body = rest.partition(' ')
                    try:
                        rid, code = int(head), int(code)
                    except ValueError:
                        self.diagnostics.append(text)
                        continue
                    with self._cond:
                        self._replies[rid] = (code, body)
                        self._cond.notify_all()
                elif text:
                    self.diagnostics.append(text)
            if len(buf) > 8192:  # no newline in 8 kB: garbage (e.g. wrong baud), resync
                buf = b''

    def get(self, url, params=None, timeout=None, allow_redirects=False):
        endpoint = '/' + url.rstrip('/').rsplit('/', 1)[-1]
        if endpoint not in COMMANDS:
            raise ValueError(f'Unknown endpoint {endpoint}')
        command = COMMANDS[endpoint]
        if endpoint == '/motor':
            command += f" {int(params['speed'])} {int(params['dir'])}"
        return self.request(command, _timeout_s(timeout))

    def request(self, command, wait=1.):
        """Send '<id> <command>' and wait for its '@<id>' reply (raw access, e.g. for hardware tests)."""
        with self._request_lock:
            ser = self._ensure_open()
            rid, self._next_id = self._next_id, self._next_id + 1
            line = f'{rid} {command}'
            try:
                ser.write((line + '\n').encode('ascii'))
            except Exception as exc:
                self._drop(ser)
                raise requests.ConnectionError(f'USB serial write failed: {exc}') from exc
            deadline = time.monotonic() + wait
            with self._cond:
                while rid not in self._replies:
                    if self._ser is not ser:
                        raise requests.ConnectionError('USB serial disconnected')
                    left = deadline - time.monotonic()
                    if left <= 0:
                        raise requests.Timeout(f'No reply on {self.port} within {wait:.2f} s')
                    self._cond.wait(left)
                code, body = self._replies.pop(rid)
                for old in [k for k in self._replies if k < rid]:
                    del self._replies[old]  # late replies to requests that already timed out
        return SerialResponse(code, body)

    def close(self):
        self.closed = True
        ser = self._ser
        if ser is not None:
            self._drop(ser)


class UsbverClient(MeasuredClient):
    """MeasuredClient over USB serial; `port` takes the place of the IP address."""

    def __init__(self, port, event_log, context, *, baud=DEFAULT_BAUD, serial_factory=None):
        super().__init__(port, event_log, context)
        self.session.close()
        self.base_url = f'usb://{port}'
        self.session = SerialSession(port, baud, serial_factory)
