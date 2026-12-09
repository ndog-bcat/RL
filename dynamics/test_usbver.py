"""usbver client against a Python model of HW/src/main_usbver.cpp (no board needed).

python -m unittest dynamics.test_usbver
"""
import random
import threading
import time
import unittest
from functools import partial

import requests
import serial

from .config import clock
from .motor import BoardRebootError
from .raw_pwm import RawPWMMotorWorker
from .usbver import SerialSession, UsbverClient


class MemoryLog:
    def __init__(self):
        self.rows = []

    def write(self, row):
        self.rows.append(dict(row))


class FakeFirmware:
    """Line protocol, 1.5 s command watchdog and 200 ms reversal coast of main_usbver.cpp."""

    def __init__(self):
        self.lock = threading.Lock()
        self.out = bytearray()
        self.plugged, self.silent, self.reset_on_open = True, False, False
        self.lines = []
        self.boot()

    def boot(self):
        with self.lock:
            self.boot_id = '%08x' % random.getrandbits(32)
            self.pwm, self.dir, self.remote, self.last_cmd = 0, 1, False, 0.
            self.last_drive_dir, self.stopped_at = 0, -1.
            self.out += b'ets Jun  8 2016 \xff\x00 rst:0x1\n# USBVER BOOT_ID=' + self.boot_id.encode() + b'\n'
            self.rx = b''

    def tick(self):
        if self.remote and time.monotonic() - self.last_cmd > 1.5:
            self._stop()
            self.remote = False

    def _stop(self):
        if self.pwm:
            self.stopped_at = time.monotonic()
        self.pwm = 0

    def feed(self, data):
        with self.lock:
            self.tick()
            self.rx += data
            while b'\n' in self.rx:
                line, self.rx = self.rx.split(b'\n', 1)
                self.lines.append(line.decode())
                if not self.silent:
                    self._handle(line.decode().split())

    def _handle(self, parts):
        rid, cmd = parts[0], parts[1]
        if cmd == 'M':
            speed, d = int(parts[2]), int(parts[3])
            if speed == 0 or (self.pwm and d != self.last_drive_dir):
                self._stop()
            if speed and self.last_drive_dir and d != self.last_drive_dir:
                wait = .2 - (time.monotonic() - self.stopped_at)
                if wait > 0:
                    time.sleep(wait)  # firmware blocks until the coast is over
            if speed:
                self.pwm, self.dir, self.last_drive_dir = speed, d, d
            self.remote, self.last_cmd = speed > 0, time.monotonic()
            body = 'OK'
        elif cmd == 'X':
            self._stop()
            self.remote = False
            body = 'STOP'
        else:
            body = ('{"boot_id":"%s","link":"usb","motor_pwm":%d,"motor_dir":%d,"reverse_pending":false,'
                    '"remote_mode":%s}' % (self.boot_id, self.pwm, self.dir, 'true' if self.remote else 'false'))
        self.out += f'@{rid} 200 {body}\n'.encode()

    def state(self):
        with self.lock:
            self.tick()
            return self.pwm, self.dir


class FakePort:
    def __init__(self, fw):
        self.fw, self.is_open = fw, True

    @property
    def in_waiting(self):
        self._check()
        with self.fw.lock:
            return len(self.fw.out)

    def _check(self):
        if not self.fw.plugged or not self.is_open:
            raise serial.SerialException('device disconnected')

    def read(self, n=1):
        self._check()
        with self.fw.lock:
            data = bytes(self.fw.out[:n])
            del self.fw.out[:n]
        if not data:
            time.sleep(.005)
        return data

    def write(self, data):
        self._check()
        self.fw.feed(data)
        return len(data)

    def close(self):
        self.is_open = False


def factory(fw):
    if not fw.plugged:
        raise serial.SerialException('could not open port COM_FAKE')
    if fw.reset_on_open:
        fw.boot()
    return FakePort(fw)


def wait_for(cond, timeout=5.):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(.01)
    return False


class UsbverClientTests(unittest.TestCase):
    def setUp(self):
        self.fw, self.log = FakeFirmware(), MemoryLog()
        self.client = UsbverClient('COM_FAKE', self.log, dict, serial_factory=partial(factory, self.fw))

    def tearDown(self):
        self.client.session.close()

    def test_drive_reverse_stop(self):
        self.client.stop()
        status = self.client.status()
        self.assertEqual(status['boot_id'], self.fw.boot_id)
        self.client.set_motor(210, 1)
        self.assertEqual(self.fw.state(), (210, 1))
        t = time.monotonic()
        self.client.set_motor(210, -1)
        self.assertGreaterEqual(time.monotonic() - t, .15)  # waited out the coast
        self.assertEqual(self.fw.state(), (210, -1))
        self.assertEqual(self.client.status()['motor_dir'], -1)
        self.client.stop()
        self.assertEqual(self.fw.state()[0], 0)
        http = [r for r in self.log.rows if r['event'] == 'http']
        self.assertTrue(all(r['success'] for r in http))
        self.assertTrue(any('USBVER BOOT_ID' in d for d in self.client.session.diagnostics))

    def test_silent_board_times_out(self):
        self.client.stop()
        self.fw.silent = True
        t = time.monotonic()
        with self.assertRaises(requests.Timeout):
            self.client.status()
        self.assertLess(time.monotonic() - t, 1.)

    def test_unplug_then_replug(self):
        self.client.stop()
        self.client.status()
        self.fw.plugged = False
        with self.assertRaises(requests.ConnectionError):
            self.client.status()
        self.fw.plugged = True
        self.assertEqual(self.client.status()['boot_id'], self.fw.boot_id)

    def test_replug_with_reset_is_a_reboot(self):
        self.client.stop()
        self.client.status()
        self.fw.plugged = False
        with self.assertRaises(requests.ConnectionError):
            self.client.status()
        self.fw.plugged, self.fw.reset_on_open = True, True
        with self.assertRaises(BoardRebootError):
            self.client.status()

    def test_session_parses_only_replies(self):
        session = SerialSession('COM_FAKE', serial_factory=partial(factory, self.fw))
        response = session.get('usb://COM_FAKE/status', timeout=.5)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['link'], 'usb')
        session.close()


class UsbverWorkerTests(unittest.TestCase):
    """RawPWMMotorWorker (as real_runner uses it) over usbver: drive, lose the cable, reboot, resume."""

    def test_worker_recovers_from_cable_loss_and_reboot(self):
        fw = FakeFirmware()
        worker = RawPWMMotorWorker(MemoryLog(), MemoryLog(), ip='COM_FAKE',
                                   client_factory=partial(UsbverClient, serial_factory=partial(factory, fw)))
        stop = threading.Event()

        def beat():
            while not stop.is_set():
                worker.heartbeat(clock())
                time.sleep(.05)

        threading.Thread(target=beat, daemon=True).start()
        worker.start()
        try:
            time.sleep(.1)
            worker.arm()
            self.assertTrue(wait_for(lambda: worker.snapshot()['state'] == 'STOPPED'))
            worker.request_action(210)
            self.assertTrue(wait_for(lambda: fw.state() == (210, 1)))
            time.sleep(2.)  # the 0.7 s keepalive keeps it driving past the 1.5 s firmware watchdog
            self.assertEqual(fw.state(), (210, 1))

            fw.plugged = False  # cable pulled while driving
            self.assertTrue(wait_for(lambda: worker.snapshot()['state'] == 'COMM_UNAVAILABLE'))
            self.assertTrue(wait_for(lambda: fw.state()[0] == 0, 2.5))  # firmware watchdog stopped it

            fw.plugged, fw.reset_on_open = True, True  # plugged back: the board resets
            self.assertTrue(wait_for(lambda: worker.snapshot()['state'] == 'REBOOT_HOLD'))
            fw.reset_on_open = False
            self.assertTrue(worker.resume_after_reboot(worker.snapshot()['recovery_id']))
            self.assertTrue(wait_for(lambda: worker.snapshot()['state'] == 'STOPPED'))

            worker.request_action(-210)
            self.assertTrue(wait_for(lambda: fw.state() == (210, -1)))
            worker.request_action(0)
            self.assertTrue(wait_for(lambda: fw.state()[0] == 0))
        finally:
            stop.set()
            worker.abort()
            worker.join(3)
        self.assertEqual(fw.state()[0], 0)


if __name__ == '__main__':
    unittest.main()
