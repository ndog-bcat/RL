"""Raw signed-PWM control for video measurement, separate from the RL action policy."""
import threading

import requests

from control.esp32_adapter import KEEPALIVE_S
from control.esp32_client import ESP32_IP
from .config import clock
from .motor import MeasuredClient, CONTROL_FIELDS, BoardRebootError, CommandCancelled

RAW_CONTROL_FIELDS = CONTROL_FIELDS + ['request_id', 'applied_request_id', 'applied_request_t_ack', 'applied_action',
    'recovery_id', 'awaiting_fresh_request', 'hold_reason', 'user_aborted', 'failure_request_id',
    'hold_reason_code', 'resume_attempt_id']
REVERSE_DELAY_S = .2
INTERVAL_RETRY_LIMIT = 'INTERVAL_RETRY_LIMIT'
REBOOT_RESUME = 'reboot'  # resume_automatic marker for an EN-reset recovery
WAITING_STATES = frozenset(('COMM_UNAVAILABLE', 'REBOOT_HOLD', 'CONTROL_HOLD', 'HOLD'))


def validate_pwm_action(action):
    if type(action) is not int or (action != 0 and not 180 <= abs(action) <= 255):
        raise ValueError('Expected signed integer PWM -255..-180, 0, or 180..255')
    return action


class RawPWMMotorWorker(threading.Thread):
    def __init__(self, event_log, control_log, ip=ESP32_IP, *, client_factory=None, probe_interval=.5):
        super().__init__(daemon=True)
        self.event_log, self.control_log, self.ip = event_log, control_log, ip
        self.client_factory = client_factory or MeasuredClient
        self.lock = threading.Lock()
        self.end = threading.Event()
        self.desired = self.request_id = self.applied_request_id = 0
        self.applied_request_t_ack = 0.
        self.arm_requested = False
        self.last_gui = self.last_capture = 0.
        self._context_action = self._context_request_id = 0
        self.state = 'DISARMED'
        self.reverse_until = 0.
        self.probe_interval = probe_interval
        self.resume_requested = self.user_aborted = False
        self.hold_requested = self.hold_reason = ''
        self.hold_requested_code = self.hold_reason_code = ''
        self.resume_automatic = False
        self.resume_expected_recovery = None
        self.resume_attempt_id = 0
        self.recovery_id = self._request_floor = 0
        self.failure_request_id = 0
        self.awaiting_fresh_request = False
        self._next_probe = 0.
        self._safety_stop_attempted = False
        self.data = dict(armed=False, fault='', state=self.state, applied_pwm=0,
                         applied_direction=0, applied_known=False, applied_t_ack=0.,
                         request_id=0, applied_request_id=0, applied_request_t_ack=0., applied_action=0,
                         recovery_id=0, awaiting_fresh_request=False, hold_reason='', user_aborted=False,
                         communication_uncertain=False,hold_reason_code='',resume_attempt_id=0)

    def context(self):
        return dict(episode_id=0, hardware=True, requested_action=self._context_action,
                    request_id=self._context_request_id, controller_state=self.state)

    def request_action(self, action):
        action = validate_pwm_action(action)
        with self.lock:
            timestamp = clock()
            self.request_id += 1
            request_id = self.request_id
            if not self.user_aborted:
                self.desired = action
        self.event_log.write(dict(event='action_request', t_request=timestamp,
            episode_id=0, hardware=True, request_id=request_id, action=action,
            pwm=abs(action), direction=(1 if action>0 else -1 if action<0 else 0)))
        return request_id

    def arm(self):
        with self.lock:
            self.arm_requested = True

    def resume(self, *, automatic=False, expected_recovery_id=None):
        with self.lock:
            if self.user_aborted or self.end.is_set():
                return False
            if automatic and (self.state != 'HOLD' or self.hold_reason_code != INTERVAL_RETRY_LIMIT
                              or self.recovery_id != expected_recovery_id):
                return False
            self.resume_requested = True
            self.resume_automatic = automatic
            self.resume_expected_recovery = expected_recovery_id
            return True

    def resume_after_reboot(self, expected_recovery_id):
        """Replace the operator's R after an EN reset: adopt the new boot only from
        the same REBOOT_HOLD generation. Recovery still verifies output zero; the
        sweep manager must issue a fresh request before anything drives."""
        with self.lock:
            if self.user_aborted or self.end.is_set():
                return False
            if self.state != 'REBOOT_HOLD' or self.recovery_id != expected_recovery_id:
                return False
            self.resume_requested = True
            self.resume_automatic = REBOOT_RESUME
            self.resume_expected_recovery = expected_recovery_id
            return True

    def hold(self, reason='User hold', *, code='USER_HOLD'):
        with self.lock:
            self.hold_requested = reason
            self.hold_requested_code = code

    def abort(self):
        with self.lock:
            self.user_aborted = True
            self.desired = 0
            self.resume_requested = False
        self.end.set()

    def _event(self, event, **fields):
        self.event_log.write(dict(self.context(), event=event, t=clock(),
                                  recovery_id=self.recovery_id, **fields))

    def _cancel_motor(self):
        with self.lock:
            return (self.end.is_set() or self.user_aborted or bool(self.hold_requested)
                    or self.request_id != self._context_request_id)

    def _enter_wait(self, client, state, reason, code=None):
        if self.state not in WAITING_STATES:
            self.failure_request_id = self._context_request_id
        self.recovery_id += 1
        self.state, self.hold_reason = state, str(reason)
        self.hold_reason_code = code or {'COMM_UNAVAILABLE':'COMMUNICATION_FAILURE',
            'REBOOT_HOLD':'BOARD_REBOOT','CONTROL_HOLD':'PROTOCOL_ERROR'}.get(state,'USER_HOLD')
        client.begin_recovery(str(reason))
        with self.lock:
            self.desired = 0
            self._request_floor = self.request_id
        self.awaiting_fresh_request = True
        self.applied_request_id = 0
        self.reverse_until = 0.
        self._next_probe = clock()
        self._safety_stop_attempted = False
        self._event('communication_lost' if state == 'COMM_UNAVAILABLE' else 'control_hold',
                    reason=str(reason), wait_state=state, hold_reason_code=self.hold_reason_code)

    def heartbeat(self, capture_timestamp):
        with self.lock:
            self.last_gui = clock()
            self.last_capture = capture_timestamp

    def snapshot(self):
        with self.lock:
            return dict(self.data)

    def _publish(self, client, armed, fault=''):
        applied = client.acknowledged if client else None
        pwm = applied.pwm if applied else 0
        direct = applied.direction if applied else 0
        action = self._context_action if armed else 0
        row = dict(t=clock(), episode_id=0, hardware=True, armed=armed, fault=fault,
            state=self.state, requested_action=action, requested_pwm=abs(action),
            requested_direction=(1 if action>0 else -1 if action<0 else 0),
            applied_pwm=pwm, applied_direction=direct,
            applied_known=bool(client and client.known and self.state not in WAITING_STATES),
            applied_t_ack=client.last_ack_time if client else 0.,
            remaining_s=max(0., self.reverse_until-clock()) if self.state == 'REVERSING' else 0.,
            request_id=self._context_request_id, applied_request_id=self.applied_request_id,
            applied_request_t_ack=self.applied_request_t_ack,
            applied_action=pwm*direct if pwm else 0)
        row['communication_uncertain'] = self.state in WAITING_STATES or bool(client and getattr(client, 'communication_uncertain', False))
        row.update(recovery_id=self.recovery_id, awaiting_fresh_request=self.awaiting_fresh_request,
                   hold_reason=self.hold_reason, user_aborted=self.user_aborted,
                   failure_request_id=self.failure_request_id,hold_reason_code=self.hold_reason_code,
                   resume_attempt_id=self.resume_attempt_id)
        self.control_log.write(row)
        with self.lock:
            self.data = row

    def run(self):
        client = None
        armed = False
        fault = ''
        last_sent = last_status = 0.
        last_direction = 0
        coast_ack = None
        try:
            while not self.end.is_set():
                with self.lock:
                    desired, request_id = self.desired, self.request_id
                    arm, resume = self.arm_requested, self.resume_requested
                    automatic, expected_recovery = self.resume_automatic, self.resume_expected_recovery
                    hold = self.hold_requested
                    hold_code = self.hold_requested_code
                    self.arm_requested = self.resume_requested = False
                    self.hold_requested = ''
                    gui, capture = self.last_gui, self.last_capture
                self._context_action, self._context_request_id = desired, request_id
                try:
                    if arm and not armed:
                        if clock()-gui > .75 or clock()-capture > 1.:
                            raise RuntimeError('Fresh recording and GUI heartbeat required')
                        client = self.client_factory(self.ip, self.event_log, self.context)
                        client.session.trust_env = False
                        client.cancel_requested = self._cancel_motor
                        armed = True
                        client.stop()
                        client.status()
                        self.state = 'STOPPED'
                        last_sent = last_status = clock()
                        self._event('armed')
                    if armed:
                        if clock()-gui > .75 or clock()-capture > 1.:
                            raise RuntimeError('Camera/GUI recording heartbeat lost')
                        if hold:
                            self._enter_wait(client, 'HOLD', hold, hold_code)
                        if resume and automatic:
                            if automatic == REBOOT_RESUME:
                                valid = self.state == 'REBOOT_HOLD'
                            else:
                                valid = (self.state == 'HOLD'
                                         and self.hold_reason_code == INTERVAL_RETRY_LIMIT)
                            if not valid or self.recovery_id != expected_recovery:
                                resume = False
                                self._event('automatic_resume_cancelled',reason='Hold state changed')
                            elif automatic == REBOOT_RESUME:
                                self._event('automatic_reboot_resume')
                        if self.state in WAITING_STATES:
                            # Stop takes precedence over diagnostic evidence in a held state.
                            if self.state != 'COMM_UNAVAILABLE' and not self._safety_stop_attempted:
                                self._safety_stop_attempted = True
                                try:
                                    client.stop()
                                except requests.RequestException as exc:
                                    self._event('hold_stop_unconfirmed', error=str(exc))
                            if resume or (self.state == 'COMM_UNAVAILABLE' and clock() >= self._next_probe):
                                if resume:
                                    self.resume_attempt_id += 1
                                client.recover_stop_and_verify(
                                    adopt_boot=resume and self.state == 'REBOOT_HOLD',
                                    cancelled=lambda: self.end.is_set() or self.user_aborted)
                                # Never replay commands queued before or during recovery.
                                with self.lock:
                                    self.desired = 0
                                    self._request_floor = self.request_id
                                coast_ack = clock()
                                self.reverse_until = coast_ack + REVERSE_DELAY_S
                                self.awaiting_fresh_request = True
                                self.state, self.hold_reason = 'STOPPED', ''
                                self.hold_reason_code = ''
                                last_sent = last_status = clock()
                                self._event('worker_recovered', request_floor=self._request_floor)
                            self._publish(client, armed)
                            self.end.wait(.01)
                            continue
                        if self.awaiting_fresh_request:
                            if request_id <= self._request_floor:
                                self._publish(client, armed)
                                self.end.wait(.01)
                                continue
                            self.awaiting_fresh_request = False
                        if request_id != self.applied_request_id:
                            direction = 1 if desired > 0 else -1
                            if desired == 0:
                                self.state = 'STOPPING'
                                was_driving = bool(client.acknowledged.pwm)
                                client.stop()
                                if was_driving:
                                    coast_ack = client.last_ack_time
                            else:
                                reversing = last_direction and last_direction != direction
                                if reversing and client.acknowledged.pwm:
                                    self.state = 'REVERSING'
                                    client.stop()
                                    coast_ack = client.last_ack_time
                                    self._event('reverse_coast_started', t_ack=coast_ack,
                                                action=0, delay_s=REVERSE_DELAY_S)
                                if coast_ack is not None and (reversing or self.reverse_until):
                                    self.reverse_until = coast_ack + REVERSE_DELAY_S
                                    if clock() < self.reverse_until:
                                        self.state = 'REVERSING'
                                        self._publish(client, armed)
                                        self.end.wait(.01)
                                        continue
                                if self._cancel_motor():
                                    continue
                                self.state = 'RUNNING'
                                client.set_motor(abs(desired), direction)
                                last_direction, coast_ack = direction, None
                                self.reverse_until = 0.
                            self.applied_request_id = request_id
                            self.applied_request_t_ack = client.last_ack_time
                            last_sent = clock()
                            self.state = 'RUNNING' if desired else 'STOPPED'
                        elif desired and clock()-last_sent >= KEEPALIVE_S:
                            if self._cancel_motor():
                                continue
                            client.set_motor(abs(desired), 1 if desired > 0 else -1)
                            last_sent = clock()
                        if not desired and clock()-last_status >= 1.:
                            client.status()
                            last_status = clock()
                except CommandCancelled:
                    if self.end.is_set():
                        break
                    continue
                except (requests.Timeout, requests.ConnectionError) as exc:
                    if self.state not in WAITING_STATES:
                        self._enter_wait(client, 'COMM_UNAVAILABLE', exc)
                    else:
                        self._event('recovery_wait', error=str(exc))
                    self._next_probe = clock() + self.probe_interval
                except BoardRebootError as exc:
                    self._enter_wait(client, 'REBOOT_HOLD', exc)
                except requests.RequestException as exc:
                    self._enter_wait(client, 'CONTROL_HOLD', exc)
                self._publish(client, armed)
                self.end.wait(.01)
        except Exception as error:
            fault = str(error)
            self.state = 'ERROR'
            self._event('fault', error=fault)
        finally:
            if client:
                try:
                    client.stop()
                    if fault and hasattr(client, 'diagnose_after_stop'):
                        client.diagnose_after_stop()
                except Exception as error:
                    fault = fault or str(error)
                    self._event('final_stop_unconfirmed', error=str(error))
                client.session.close()
            self.state = 'ERROR' if fault else 'DISARMED'
            self._publish(client, False, fault)
            self.end.set()
