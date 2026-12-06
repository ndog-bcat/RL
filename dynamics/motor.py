"""Independent hardware loop with timestamped requests/ACKs and existing motor FSM."""
import threading
import time

import requests
from urllib3.util import Timeout

from control.esp32_adapter import ESP32Adapter
from control.esp32_client import ESP32Client, ESP32_IP
from control.motor_controller import MotorController, MotorCommand
from control.actions import validate_action
from .config import pwm_channels,clock

WATCHDOG_S = 1.5
WATCHDOG_MARGIN_S = .2
REQUEST_BUDGET_S = .65
STOP_REQUEST_BUDGET_S = 1.1
MOTOR_REQUEST_BUDGET_S = 1.25
MOTOR_READ_TIMEOUT_S = .35
SLOW_REQUEST_S = .2


class ProtocolError(requests.RequestException):
    """An HTTP response was received, but it cannot authorize driving."""


class BoardRebootError(ProtocolError):
    pass


class CommandCancelled(Exception):
    pass


class MeasuredClient(ESP32Client):
    def __init__(self, ip, event_log, context):
        super().__init__(ip)
        self.session = requests.Session()
        self.session.trust_env = False
        self.log, self.context = event_log, context
        self.acknowledged = MotorCommand(0, 0)
        self.known = False
        self.boot_id = None
        self.last_ack_time = 0.
        # Only a successful /motor can advance this conservative deadline.
        self.last_motor_send_time = None
        self.communication_uncertain = False
        self.uncertain_since = None
        self.recovery_required = False
        self.cancel_requested = lambda: False

    def _event(self, event, **fields):
        self.log.write(dict(self.context(), event=event, t=clock(), **fields))

    def _uncertain(self, since, reason):
        if not self.communication_uncertain:
            self.communication_uncertain = True
            self.uncertain_since = since
            self._event('communication_uncertain', t_start=since, reason=reason,
                        boot_id=self.boot_id)

    def _recovered(self, payload):
        if self.communication_uncertain:
            self._event('communication_recovered', t_start=self.uncertain_since,
                        t_end=clock(), boot_id=self.boot_id, firmware_status=payload)
            self.communication_uncertain = False
            self.uncertain_since = None

    def _validate_status(self, payload, resolve_uncertainty=True, *, probe=False, adopt_boot=False):
        if (not isinstance(payload, dict) or not isinstance(payload.get('boot_id'), str)
                or not payload['boot_id'] or type(payload.get('motor_pwm')) is not int
                or not 0 <= payload['motor_pwm'] <= 255
                or type(payload.get('motor_dir')) is not int
                or payload['motor_dir'] not in (-1, 0, 1)
                or (payload['motor_pwm'] and not payload['motor_dir'])):
            raise ProtocolError('Malformed firmware status')
        current = payload['boot_id']
        if probe and (type(payload.get('remote_mode')) is not bool
                      or type(payload.get('reverse_pending')) is not bool):
            raise ProtocolError('Malformed recovery status flags')
        if self.boot_id is not None and current != self.boot_id:
            self._event('board_reboot', previous_boot_id=self.boot_id,
                        boot_id=current, firmware_status=payload)
            if not adopt_boot:
                raise BoardRebootError('ESP32 reboot detected; user resume required')
            self._event('boot_baseline_resynchronized', previous_boot_id=self.boot_id,
                        boot_id=current, firmware_status=payload)
        self.boot_id = current
        if probe:
            # A recovery probe is evidence, not permission to drive or to end
            # the uncertainty interval. Watchdog-induced zero is expected here.
            return
        if (payload['motor_pwm'] != self.acknowledged.pwm or
                (self.acknowledged.pwm and payload['motor_dir'] != self.acknowledged.direction)):
            raise ProtocolError('Firmware output disagrees with last ACK')
        self.known = True
        if resolve_uncertainty and not self.recovery_required:
            self._recovered(payload)

    def _request(self, endpoint, pwm=0, direction=0, *, _deadline=None,
                 _resolve_uncertainty=True, _probe=False, _adopt_boot=False, _single=False):
        started = clock()
        budget = (MOTOR_REQUEST_BUDGET_S if endpoint == '/motor' else
                  STOP_REQUEST_BUDGET_S if endpoint == '/stop' else REQUEST_BUDGET_S)
        deadline = min(started + budget, _deadline) if _deadline is not None else started + budget
        # Only an unchanged, previously confirmed driving command can be replayed.
        # New starts, changed PWM and reversals still fail closed on a lost ACK.
        retry_motor = (endpoint == '/motor' and pwm > 0 and self.known and
                   self.boot_id is not None and
                   self.acknowledged == MotorCommand(pwm, direction))
        verified_status = None
        # STOP must still be attempted even after a missed driving deadline.
        if endpoint != '/stop' and not _probe and self.acknowledged.pwm:
            if self.last_motor_send_time is None:
                raise ProtocolError('Unknown motor watchdog deadline')
            deadline = min(deadline, self.last_motor_send_time + WATCHDOG_S - WATCHDOG_MARGIN_S)
        max_attempts = 3 if endpoint in ('/status', '/stop') else 2 if retry_motor else 1
        if _single:
            max_attempts = 1
        for attempt in range(1, max_attempts + 1):
            if endpoint == '/motor' and self.cancel_requested():
                raise CommandCancelled('Motor request superseded or user stopped')
            remaining = deadline - clock()
            if remaining < .01:
                self.known = False
                self._uncertain(started, 'request budget exhausted')
                self._event('communication_budget_exhausted', endpoint=endpoint,
                            deadline=deadline, last_motor_send_time=self.last_motor_send_time)
                raise requests.Timeout('Communication safety budget exhausted')
            # Both phases share one budget; retries never reset it. urllib3 total
            # also deducts connection time from the response timeout. This is not
            # a hard real-time guarantee against OS stalls or trickling responses.
            connect = min(.5, remaining * .45)
            read_cap = MOTOR_READ_TIMEOUT_S if endpoint == '/motor' else .65 if endpoint == '/stop' else .5
            read = min(read_cap, max(0., remaining - connect))
            timeout = Timeout(total=remaining, connect=connect, read=read)
            try:
                result = self._attempt(endpoint, pwm, direction, attempt, timeout, deadline,
                                       retry_motor, _resolve_uncertainty, _probe, _adopt_boot)
                if verified_status is not None and not self.recovery_required:
                    self._recovered(verified_status)
                return result
            except (requests.Timeout, requests.ConnectionError) as exc:
                if attempt == max_attempts:
                    raise
                if retry_motor:
                    self._event('motor_recovery_check', endpoint=endpoint, error=str(exc),
                                deadline=deadline, remaining_s=max(0., deadline-clock()))
                    # A status ACK does not refresh the motor deadline. Validation
                    # must confirm the old boot and exact output before one replay.
                    verified_status = self._request('/status', _deadline=deadline,
                                                    _resolve_uncertainty=False)
                    self._event('communication_retry', endpoint=endpoint, attempt=attempt,
                                reason='unchanged output and boot verified',
                                remaining_s=max(0., deadline-clock()))
                    continue
                pause = min(.02, max(0., deadline-clock()-.01))
                self._event('communication_retry', endpoint=endpoint, attempt=attempt,
                            error=str(exc), remaining_s=max(0.,deadline-clock()))
                if pause:
                    time.sleep(pause)

    def _attempt(self, endpoint, pwm, direction, attempt, timeout, deadline,
                 retry_motor=False, resolve_uncertainty=True, probe=False, adopt_boot=False):
        sent = clock()
        success, error, status_code = False, '', None
        retryable = False
        payload = None
        try:
            params = {'speed':pwm,'dir':direction} if endpoint=='/motor' else None
            response = self.session.get(self.base_url+endpoint, params=params, timeout=timeout,
                                        allow_redirects=False)
            status_code = response.status_code
            if status_code >= 400:
                raise ProtocolError(f'HTTP status {status_code}')
            if response.status_code != 200:
                raise ProtocolError('Unexpected HTTP status')
            if clock() >= deadline:
                raise requests.Timeout('Response arrived after communication safety deadline')
            if clock()-sent >= SLOW_REQUEST_S:
                self._uncertain(sent, 'slow response')
            if endpoint=='/status':
                try:
                    payload = response.json()
                except ValueError as exc:
                    raise ProtocolError('Invalid status JSON') from exc
                self._validate_status(payload, resolve_uncertainty, probe=probe, adopt_boot=adopt_boot)
            else:
                self.acknowledged = MotorCommand(pwm,direction)
                self.known = not self.recovery_required
                if endpoint == '/motor':
                    self.last_motor_send_time = sent
            success = True
            return payload
        except Exception as exc:
            error = str(exc)
            retryable = (endpoint in ('/status', '/stop') or retry_motor) and isinstance(
                exc, (requests.Timeout, requests.ConnectionError))
            self.known = False
            self._uncertain(sent, error)
            raise
        finally:
            ack = clock()
            if success and endpoint!='/status':
                self.last_ack_time = ack
            a,b = pwm_channels(pwm,direction)
            self.log.write(dict(self.context(), event='http', endpoint=endpoint,
                                t_send=sent,t_ack=ack,latency_ms=(ack-sent)*1000,
                                pwm_a=a,pwm_b=b,pwm=pwm,direction=direction,
                                success=success,status_code=status_code,error=error,
                                attempt=attempt, deadline=deadline,
                                timeout_connect_s=timeout.connect_timeout,
                                timeout_read_s=timeout.read_timeout, timeout_total_s=timeout.total,
                                motor_retry_eligible=retry_motor,
                                retryable=retryable,
                                communication_uncertain=self.communication_uncertain,
                                last_motor_send_time=self.last_motor_send_time,
                                boot_id=self.boot_id,
                                firmware_status=payload))

    def set_motor(self, pwm, direction):
        if type(pwm) is not int or not 0<=pwm<=255 or direction not in (-1,1):
            raise ValueError('Invalid motor command')
        if self.recovery_required:
            raise ProtocolError('Recovery stop verification required before driving')
        self._request('/motor',pwm,direction)

    def stop(self):
        self._request('/stop')

    def status(self):
        return self._request('/status')

    def begin_recovery(self, reason):
        self.known = False
        self.recovery_required = True
        self._uncertain(clock(), reason)

    def probe_status(self, *, adopt_boot=False):
        """Read actual state even after the old motor watchdog deadline expired."""
        return self._request('/status', _probe=True, _adopt_boot=adopt_boot,
                             _resolve_uncertainty=False, _single=True)

    def recover_stop_and_verify(self, *, adopt_boot=False, cancelled=lambda: False):
        self.recovery_required = True
        self.known = False
        self._uncertain(clock(), 'recovery verification')
        for operation in (lambda: self.probe_status(adopt_boot=adopt_boot), self.stop,
                          self.probe_status):
            if cancelled():
                raise CommandCancelled('Recovery cancelled by user')
            payload = operation()
        if (payload['motor_pwm'] != 0 or payload.get('reverse_pending', False)
                or payload.get('remote_mode', False)):
            self.known = False
            raise ProtocolError('Recovery did not confirm remote output zero')
        if cancelled():
            raise CommandCancelled('Recovery cancelled by user')
        self.acknowledged = MotorCommand(0, 0)
        self.last_motor_send_time = None  # No active driving deadline after verified STOP.
        self.last_ack_time = clock()
        self.recovery_required = False
        self.known = True
        self._recovered(payload)
        self._event('recovery_stop_verified', firmware_status=payload)
        return payload

    def diagnose_after_stop(self):
        """Inspect boot identity after a fault without declaring the sweep recovered."""
        try:
            payload = self._request('/status', _resolve_uncertainty=False)
            self._event('post_fault_status', firmware_status=payload)
        except Exception as exc:
            self._event('post_fault_status_failed', error=str(exc))


class MotorWorker(threading.Thread):
    def __init__(self, command_log, control_log, *, hardware=False, ip=ESP32_IP,
                 tracking_timeout=.75, require_tracking=True):
        super().__init__(daemon=True)
        self.event_log,self.control_log = command_log,control_log
        self.hardware,self.ip = hardware,ip
        self.tracking_timeout = tracking_timeout
        self.require_tracking = require_tracking
        self.lock = threading.Lock()
        self.end = threading.Event()
        self.desired = 0.0
        self.arm_requested = self.disarm_requested = False
        self.last_tracking = self.last_gui = 0.0
        self.snapshot_data = {'armed':False,'fault':'','state':'DISARMED',
                              'applied_pwm':0,'applied_direction':0,'applied_known':False,
                              'action':0.0,'remaining_s':0.0}
        self.episode = 0
        self._context_action = 0.0
        self.controller = MotorController()

    def context(self):
        return {'episode_id':self.episode,'requested_action':self._context_action,
                'controller_state':self.controller.state.name,'hardware':self.hardware}

    def request_action(self, action):
        action = validate_action(action)
        with self.lock:
            self.desired = action
        self.event_log.write({'event':'action_request','t_request':clock(),
                              'episode_id':self.episode,'action':action,
                              'hardware':self.hardware})

    def arm(self):
        with self.lock:
            self.arm_requested = True

    def disarm(self):
        with self.lock:
            self.desired = 0.0
            self.disarm_requested = True

    def heartbeat(self, valid_capture_timestamp=None):
        with self.lock:
            self.last_gui = clock()
            if valid_capture_timestamp is not None:
                self.last_tracking = valid_capture_timestamp

    def snapshot(self):
        with self.lock:
            return dict(self.snapshot_data)

    def run(self):
        client = None
        adapter = None
        armed = False
        fault = ''
        command = MotorCommand(0,0)
        last_status = 0.0
        try:
            while not self.end.is_set():
                now = clock()
                with self.lock:
                    desired = self.desired
                    arm,disarm = self.arm_requested,self.disarm_requested
                    self.arm_requested = self.disarm_requested = False
                    tracking,gui = self.last_tracking,self.last_gui
                self._context_action = desired
                if arm and not armed and not fault:
                    if self.require_tracking and now-tracking > self.tracking_timeout:
                        self.event_log.write(dict(self.context(),event='arm_rejected',t=now,
                                                  reason='Need current valid toy velocity and pivots'))
                    elif not self.hardware:
                        self.event_log.write(dict(self.context(),event='arm_rejected',t=now,
                                                  reason='Preview mode: restart with --hardware'))
                    else:
                        client = MeasuredClient(self.ip,self.event_log,self.context)
                        client.stop()
                        client.status()
                        last_status = clock()
                        self.controller = MotorController()
                        adapter = ESP32Adapter(self.controller,client,clock=clock)
                        with self.lock:
                            self.desired = 0.0
                        desired = 0.0
                        armed = True
                        self.event_log.write(dict(self.context(),event='armed',t=clock()))
                if armed:
                    lost = (self.require_tracking and now-tracking > self.tracking_timeout) or now-gui > .75
                    if disarm or lost:
                        self.controller.stop()
                        command = adapter.update()
                        armed = False
                        with self.lock:
                            self.desired = 0.0
                        self.event_log.write(dict(self.context(),event='disarmed',t=clock(),
                                                  reason='tracking/gui timeout' if lost else 'user'))
                    else:
                        self.controller.set_action(desired)
                        command = adapter.update()
                        if clock()-last_status >= 1:
                            firmware = client.status()
                            if firmware['motor_pwm'] != client.acknowledged.pwm:
                                raise requests.RequestException('Firmware PWM disagrees with last ACK')
                            if firmware['motor_pwm'] and firmware['motor_dir'] != client.acknowledged.direction:
                                raise requests.RequestException('Firmware direction disagrees with last ACK')
                            last_status = clock()
                applied = client.acknowledged if client else MotorCommand(0,0)
                known = client.known if client else False
                row = {'t':clock(),'episode_id':self.episode,'hardware':self.hardware,
                       'armed':armed,'fault':fault,'state':self.controller.state.name if armed else 'DISARMED',
                       'requested_action':desired if armed else 0.0,
                       'requested_pwm':command.pwm if armed else 0,
                       'requested_direction':command.direction if armed else 0,
                       'applied_pwm':applied.pwm,'applied_direction':applied.direction,
                       'applied_t_ack':client.last_ack_time if client else 0.,
                       'applied_known':known,'remaining_s':self.controller.transition_remaining(clock())}
                row['communication_uncertain'] = bool(client and getattr(client, 'communication_uncertain', False))
                self.control_log.write(row)
                with self.lock:
                    self.snapshot_data = dict(row,action=row['requested_action'])
                self.end.wait(.01)
        except Exception as exc:
            fault = str(exc)
            self.controller.set_error()
            self.event_log.write(dict(self.context(),event='fault',t=clock(),error=fault))
            with self.lock:
                self.snapshot_data.update(armed=False,fault=fault,state='ERROR',applied_known=False)
        finally:
            if client:
                try:
                    client.stop()
                    if fault:
                        client.diagnose_after_stop()
                except Exception as exc:
                    self.event_log.write(dict(self.context(),event='final_stop_unconfirmed',
                                              t=clock(),error=str(exc)))
                client.session.close()


CONTROL_FIELDS = ['t','episode_id','hardware','armed','fault','state','requested_action',
                  'requested_pwm','requested_direction','applied_pwm','applied_direction',
                  'applied_known','remaining_s','applied_t_ack','communication_uncertain']
