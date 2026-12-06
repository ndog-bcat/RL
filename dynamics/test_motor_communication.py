"""Deterministic communication tests; never connect to a physical motor."""
import unittest
from unittest.mock import patch

import requests

from .motor import (MeasuredClient, REQUEST_BUDGET_S, WATCHDOG_S, WATCHDOG_MARGIN_S,
                    MOTOR_REQUEST_BUDGET_S, ProtocolError, BoardRebootError, CommandCancelled)


class Log:
    def __init__(self):
        self.rows = []

    def write(self, row):
        self.rows.append(row)


class Response:
    status_code = 200

    def __init__(self, boot='first', pwm=210, direction=1):
        self.payload = dict(boot_id=boot, motor_pwm=pwm, motor_dir=direction,
                            reset_reason='POWERON',remote_mode=bool(pwm),reverse_pending=False)

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


class CommunicationTests(unittest.TestCase):
    def setUp(self):
        self.now = 100.
        self.clock_patch = patch('dynamics.motor.clock', lambda: self.now)
        self.clock_patch.start()
        self.sleep_patch = patch('dynamics.motor.time.sleep', self.advance)
        self.sleep_patch.start()
        self.log = Log()
        self.client = MeasuredClient('unused', self.log, lambda: {})
        self.addCleanup(self.client.session.close)
        self.addCleanup(self.clock_patch.stop)
        self.addCleanup(self.sleep_patch.stop)
        self.calls = []
        self.script = []
        self.client.session.get = self.get

    def advance(self, seconds):
        self.now += seconds

    def get(self, url, **kwargs):
        self.calls.append((url, self.now, kwargs))
        duration, result = self.script.pop(0) if self.script else (.01, Response())
        self.advance(duration)
        if isinstance(result, Exception):
            raise result
        return result

    def drive(self):
        self.client.set_motor(210, 1)
        self.client.status()

    def events(self, name):
        return [row for row in self.log.rows if row['event'] == name]

    def test_status_retry_recovers_and_records_uncertain_interval(self):
        self.drive()
        sent = self.client.last_motor_send_time
        self.script = [(.3, requests.ConnectTimeout('connect delayed')), (.01, Response())]
        self.client.status()
        self.assertEqual(len(self.events('communication_retry')), 1)
        self.assertEqual(len(self.events('communication_recovered')), 1)
        self.assertFalse(self.client.communication_uncertain)
        self.assertTrue(self.client.known)
        self.assertEqual(self.client.last_motor_send_time, sent)
        failure = [e for e in self.events('http') if not e['success']][0]
        self.assertTrue(failure['retryable'])
        interval = self.events('communication_recovered')[0]
        self.assertEqual(interval['t_start'], failure['t_send'])
        self.assertGreater(interval['t_end'], interval['t_start'])

    def test_deadline_uses_send_not_ack_and_caps_both_phases(self):
        self.script = [(.2, Response())]
        self.client.set_motor(210, 1)
        self.now = 101.2
        self.client.status()
        _, started, kwargs = self.calls[-1]
        budget = 100. + WATCHDOG_S - WATCHDOG_MARGIN_S - started
        timeout = kwargs['timeout']
        self.assertAlmostEqual(timeout.total, budget)
        self.assertLessEqual(timeout.connect_timeout + timeout.read_timeout, budget + 1e-9)
        self.assertEqual(self.client.last_motor_send_time, 100.)

    def test_expired_watchdog_does_not_send_status_or_drive(self):
        self.drive()
        self.now = 101.31
        count = len(self.calls)
        for operation in (self.client.status, lambda: self.client.set_motor(210, 1)):
            with self.assertRaises(requests.Timeout):
                operation()
        self.assertEqual(len(self.calls), count)
        # Emergency STOP remains possible after deadline expiration.
        self.client.stop()
        self.assertEqual(self.client.last_motor_send_time, 100.)

    def test_retries_shrink_timeout_and_cannot_extend_motor_deadline(self):
        self.drive()
        self.now = 100.9
        self.script = [(.2, requests.ConnectTimeout('delayed')), (.01, Response())]
        self.client.status()
        first, second = self.calls[-2:]
        deadline = 100. + WATCHDOG_S - WATCHDOG_MARGIN_S
        self.assertLess(second[2]['timeout'].total, first[2]['timeout'].total)
        self.assertAlmostEqual(second[1] + second[2]['timeout'].total, deadline)
        self.assertEqual(self.client.last_motor_send_time, 100.)

    def test_retry_uses_shared_deadline_not_new_budget(self):
        self.drive()
        start = self.now
        self.script = [(REQUEST_BUDGET_S, requests.ReadTimeout('no status'))]
        with self.assertRaises(requests.Timeout):
            self.client.status()
        self.assertEqual(len(self.events('communication_budget_exhausted')), 1)
        self.assertLessEqual(self.now - start, REQUEST_BUDGET_S + 1e-9)
        self.assertTrue(self.client.communication_uncertain)

    def test_reboot_after_connection_failure_never_reports_recovery(self):
        self.drive()
        self.script = [(.1, requests.ConnectionError('disconnected')),
                       (.01, Response(boot='second'))]
        with self.assertRaisesRegex(requests.RequestException, 'reboot'):
            self.client.status()
        reboot = self.events('board_reboot')[0]
        self.assertEqual((reboot['previous_boot_id'], reboot['boot_id']), ('first', 'second'))
        self.assertEqual(reboot['firmware_status']['reset_reason'], 'POWERON')
        self.assertFalse(self.events('communication_recovered'))
        self.assertFalse(self.client.known)

    def test_output_mismatch_is_fatal_without_retry(self):
        self.drive()
        self.script = [(.01, Response(pwm=0))]
        with self.assertRaisesRegex(requests.RequestException, 'disagrees'):
            self.client.status()
        self.assertFalse(self.events('communication_retry'))

    def test_motor_failure_is_not_replayed_or_advanced(self):
        self.drive()
        previous = self.client.last_motor_send_time
        self.script = [(.1, requests.ReadTimeout('motor ACK missing'))]
        with self.assertRaises(requests.ReadTimeout):
            self.client.set_motor(225, 1)
        self.assertEqual(self.client.last_motor_send_time, previous)
        self.assertFalse(self.events('communication_retry'))
        self.assertFalse(self.client.known)

    def test_slow_success_remains_uncertain_until_status_validation(self):
        self.script = [(.25, Response())]
        self.client.set_motor(210, 1)
        self.assertTrue(self.client.communication_uncertain)
        self.client.status()
        self.assertFalse(self.client.communication_uncertain)
        self.assertEqual(len(self.events('communication_recovered')), 1)

    def test_late_response_is_rejected(self):
        self.script = [(MOTOR_REQUEST_BUDGET_S + .05, Response())]
        with self.assertRaises(requests.Timeout):
            self.client.set_motor(210, 1)
        self.assertFalse(self.client.known)
        self.assertIsNone(self.client.last_motor_send_time)

    def test_status_attempts_are_bounded(self):
        self.drive()
        self.script = [(.01, requests.ConnectTimeout('offline'))] * 3
        with self.assertRaises(requests.ConnectTimeout):
            self.client.status()
        self.assertEqual(len(self.events('communication_retry')), 2)
        self.assertFalse(self.events('communication_recovered'))

    def test_unresolved_uncertainty_is_open_ended(self):
        from .analyze_recording import communication_uncertainty
        intervals = communication_uncertainty([
            dict(event='communication_uncertain', t_start=10.),
            dict(event='communication_recovered', t_start=10., t_end=11.),
            dict(event='communication_uncertain', t_start=12.)])
        self.assertEqual(intervals, [(10., 11.), (12., float('inf'))])

    def test_recovery_can_probe_after_watchdog_and_closes_only_after_verified_stop(self):
        self.drive()
        self.now += 3.
        self.client.begin_recovery('outage')
        self.script = [(.01, Response(pwm=0))]
        self.client.probe_status()
        self.assertTrue(self.client.communication_uncertain)
        self.assertFalse(self.client.known)
        self.assertFalse(self.events('communication_recovered'))
        self.script = [(.01, Response(pwm=0)), (.01, Response()), (.01, Response(pwm=0))]
        before = len(self.calls)
        self.client.recover_stop_and_verify()
        self.assertEqual([call[0].rsplit('/',1)[-1] for call in self.calls[before:]],
                         ['status','stop','status'])
        self.assertEqual(self.client.acknowledged.pwm, 0)
        self.assertTrue(self.client.known)
        self.assertFalse(self.client.recovery_required)
        self.assertIsNone(self.client.last_motor_send_time)
        self.assertGreaterEqual(self.events('communication_recovered')[-1]['t_end'], self.calls[-1][1])

    def test_reboot_requires_explicit_baseline_adoption_and_zero_verification(self):
        self.drive()
        self.client.begin_recovery('outage')
        self.script = [(.01, Response(boot='second',pwm=0))]
        with self.assertRaises(BoardRebootError):
            self.client.recover_stop_and_verify()
        self.assertEqual(self.client.boot_id,'first')
        self.assertFalse(self.events('communication_recovered'))
        self.script = [(.01, Response(boot='second',pwm=0)), (.01,Response()),
                       (.01, Response(boot='second',pwm=0))]
        self.client.recover_stop_and_verify(adopt_boot=True)
        self.assertEqual(self.client.boot_id,'second')
        self.assertEqual(len(self.events('boot_baseline_resynchronized')),1)

    def test_recovery_output_mismatch_remains_uncertain(self):
        self.drive()
        self.client.begin_recovery('outage')
        self.script = [(.01,Response()),(.01,Response()),(.01,Response(pwm=210))]
        with self.assertRaises(ProtocolError):
            self.client.recover_stop_and_verify()
        self.assertTrue(self.client.communication_uncertain)
        self.assertFalse(self.client.known)
        self.assertTrue(self.client.recovery_required)

    def test_user_cancel_stops_recovery_before_http(self):
        self.client.begin_recovery('outage')
        with self.assertRaises(CommandCancelled):
            self.client.recover_stop_and_verify(cancelled=lambda:True)
        self.assertEqual(self.calls,[])
        self.assertFalse(self.client.known)

    def test_malformed_status_is_protocol_error_not_transport_retry(self):
        response=Response()
        response.payload={'boot_id':'first','motor_pwm':True,'motor_dir':1}
        self.script=[(.01,response)]
        with self.assertRaises(ProtocolError):
            self.client.probe_status()
        self.assertFalse(self.events('communication_retry'))

    def test_failed_recovery_blocks_even_a_new_motor_command(self):
        self.client.begin_recovery('outage')
        with self.assertRaises(ProtocolError):
            self.client.set_motor(210,1)
        self.assertEqual(self.calls,[])

    def test_slow_but_confirmed_heartbeat_remains_eligible_for_verified_retry(self):
        self.drive()
        self.script=[(.25,Response())]
        self.client.set_motor(210,1)
        self.assertTrue(self.client.known)
        self.assertTrue(self.client.communication_uncertain)
        self.script=[(.1,requests.ConnectTimeout('temporary delay')),
                     (.01,Response()),(.01,Response())]
        self.client.set_motor(210,1)
        attempts=[e for e in self.events('http') if e['endpoint']=='/motor']
        self.assertEqual(attempts[-1]['attempt'],2)
        self.assertTrue(attempts[-1]['success'])

    def test_cancellation_after_status_verification_prevents_motor_replay(self):
        self.drive()
        self.script=[(.1,requests.ReadTimeout('missing ACK')),(.01,Response())]
        original=self.get
        def get(url,**kwargs):
            result=original(url,**kwargs)
            if url.endswith('/status'):
                self.client.cancel_requested=lambda:True
            return result
        self.client.session.get=get
        before=len(self.calls)
        with self.assertRaises(CommandCancelled):
            self.client.set_motor(210,1)
        self.assertEqual(len(self.calls)-before,2)  # failed motor + status, no replay


if __name__ == '__main__':
    unittest.main()
