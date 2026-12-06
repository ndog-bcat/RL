import csv
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from control.esp32_adapter import KEEPALIVE_S

import cv2
import numpy as np
import requests

from control.motor_controller import MotorCommand
from .config import clock
from .raw_pwm import RawPWMMotorWorker, validate_pwm_action, REVERSE_DELAY_S, INTERVAL_RETRY_LIMIT
from .record_actions import build_schedule, SweepProgress
from .motor import ProtocolError, BoardRebootError


class MemoryLog:
    def __init__(self):self.rows=[]
    def write(self,row):self.rows.append(dict(row))


class FakeClient:
    def __init__(self,ip,log,context):
        self.calls=[];self.known=False;self.acknowledged=MotorCommand(0,0);self.last_ack_time=0.
        self.timed_calls=[]
        self.session=type('Session',(),{'close':lambda self:None})()
        self.fail_next=False;self.block_next_stop=False
        self.communication_uncertain=False;self.recovery_required=False;self.recovery_error=None
        self.log,self.context=log,context
        self.stop_entered=threading.Event();self.release_stop=threading.Event()
    def stop(self):
        self.calls.append(('stop',))
        if self.block_next_stop:
            self.block_next_stop=False;self.stop_entered.set();self.release_stop.wait(1)
        self.acknowledged=MotorCommand(0,0);self.known=True;self.last_ack_time=clock()
        self.timed_calls.append(('stop', self.last_ack_time))
    def set_motor(self,pwm,direction):
        self.calls.append(('motor',pwm,direction))
        self.timed_calls.append(('motor',clock(),pwm,direction))
        if self.fail_next:
            error=self.fail_next if isinstance(self.fail_next,Exception) else ProtocolError('simulated bad response')
            self.fail_next=False;self.known=False;raise error
        self.acknowledged=MotorCommand(pwm,direction);self.known=True;self.last_ack_time=clock()
    def status(self):
        return dict(motor_pwm=self.acknowledged.pwm,motor_dir=self.acknowledged.direction)
    def begin_recovery(self,reason):
        self.known=False;self.communication_uncertain=True;self.recovery_required=True
    def recover_stop_and_verify(self,*,adopt_boot=False,cancelled=lambda:False):
        if cancelled():raise AssertionError('Cancelled recovery should not run')
        if self.recovery_error and not (adopt_boot and isinstance(self.recovery_error,BoardRebootError)):
            raise self.recovery_error
        if adopt_boot:self.recovery_error=None
        self.calls.append(('probe',));self.status()
        self.stop();self.calls.append(('verify',));self.status()
        self.known=True;self.communication_uncertain=False;self.recovery_required=False


class RawPWMTests(unittest.TestCase):
    def setUp(self):
        self.clients=[];self.events=MemoryLog();self.controls=MemoryLog()
        def factory(*args):
            client=FakeClient(*args);self.clients.append(client);return client
        self.worker=RawPWMMotorWorker(self.events,self.controls,client_factory=factory,probe_interval=.02)
    def tearDown(self):
        for c in self.clients:c.release_stop.set()
        self.worker.end.set()
        if self.worker.ident:self.worker.join(2)
        self.assertFalse(self.worker.is_alive())
    def wait_for(self,condition,timeout=1.):
        end=clock()+timeout
        while clock()<end:
            self.worker.heartbeat(clock())
            if condition():return
            time.sleep(.005)
        self.fail(f'Timed out; status={self.worker.snapshot()}')
    def start_armed(self):
        self.worker.heartbeat(clock());self.worker.start();self.worker.arm()
        self.wait_for(lambda:self.worker.snapshot()['armed'])
        return self.clients[0]
    def apply(self,action):
        rid=self.worker.request_action(action)
        self.wait_for(lambda:self.worker.snapshot()['applied_request_id']==rid)
        self.assertEqual(self.worker.snapshot()['applied_action'],action)
    def test_schedule_covers_range_directions_and_stops(self):
        levels,schedule=build_schedule()
        self.assertEqual(levels,[180,195,210,225,240,255])
        self.assertEqual(len(schedule),73)
        self.assertEqual(sum(s['duration_s'] for s in schedule),145)
        for level in levels:
            for direction in (-1,1):
                self.assertEqual(sorted(s['duration_s'] for s in schedule if s['action']==direction*level),[1,2,3,5])
        self.assertEqual(build_schedule(pwm_step=1,durations=[1])[0],list(range(180,256)))
        for action in (179,256,-179,1,True,180.):
            with self.assertRaises(ValueError):validate_pwm_action(action)
        for kwargs in ({'durations':[float('nan')]},{'rest':-1},{'pwm_step':0}):
            with self.assertRaises(ValueError):build_schedule(**kwargs)
    def test_disarmed_never_opens_client(self):
        self.worker.start();time.sleep(.03)
        self.assertEqual(self.clients,[])
    def test_exact_pwm_and_acknowledged_stop_before_reverse(self):
        client=self.start_armed();self.apply(180);self.apply(255)
        before=len(client.calls);self.apply(-210)
        self.assertEqual(client.calls[before:],[('stop',),('motor',210,-1)])
        stop,reverse=client.timed_calls[-2:]
        self.assertGreaterEqual(reverse[1]-stop[1],REVERSE_DELAY_S)
        coast=[r for r in self.controls.rows if r['state']=='REVERSING']
        self.assertTrue(coast)
        self.assertTrue(all(r['applied_known'] and r['applied_action']==0 for r in coast))
        self.assertTrue(all(r['applied_request_id']!=r['request_id'] for r in coast))
        self.apply(0)
        self.assertEqual(client.calls[-1],('stop',))
    def test_stop_during_coast_cancels_reverse(self):
        client=self.start_armed();self.apply(180)
        self.worker.request_action(-210)
        self.wait_for(lambda:self.worker.snapshot()['state']=='REVERSING')
        self.apply(0)
        time.sleep(REVERSE_DELAY_S+.03)
        self.assertNotIn(('motor',210,-1),client.calls)
    def test_short_explicit_stop_cannot_bypass_coast(self):
        client=self.start_armed();self.apply(180);self.apply(0)
        stop=client.timed_calls[-1]
        self.apply(-210)
        reverse=client.timed_calls[-1]
        self.assertGreaterEqual(reverse[1]-stop[1],REVERSE_DELAY_S)
    def test_end_during_coast_never_starts_reverse(self):
        client=self.start_armed();self.apply(180)
        self.worker.request_action(-210)
        self.wait_for(lambda:self.worker.snapshot()['state']=='REVERSING')
        self.worker.end.set();self.worker.join(1)
        self.assertNotIn(('motor',210,-1),client.calls)
        self.assertEqual(client.calls[-1],('stop',))
    def test_camera_failure_during_coast_never_starts_reverse(self):
        client=self.start_armed();self.apply(180)
        self.worker.request_action(-210)
        self.wait_for(lambda:self.worker.snapshot()['state']=='REVERSING')
        self.worker.heartbeat(clock()-2)
        self.assertTrue(self.worker.end.wait(.5))
        self.assertNotIn(('motor',210,-1),client.calls)
    def test_stop_cancels_pending_reverse_after_stop_ack(self):
        client=self.start_armed();self.apply(180)
        client.block_next_stop=True
        self.worker.request_action(-210)
        self.assertTrue(client.stop_entered.wait(.5))
        rid=self.worker.request_action(0);client.release_stop.set()
        self.wait_for(lambda:self.worker.snapshot()['applied_request_id']==rid)
        self.assertNotIn(('motor',210,-1),client.calls)
        self.assertEqual(self.worker.snapshot()['applied_action'],0)
    def test_keepalive_does_not_move_interval_start_ack(self):
        self.start_armed();self.apply(180)
        first=self.worker.snapshot()['applied_request_t_ack']
        self.wait_for(lambda:self.worker.snapshot()['applied_t_ack']>first,timeout=KEEPALIVE_S+.3)
        self.assertEqual(self.worker.snapshot()['applied_request_t_ack'],first)
    def test_camera_failure_stops_and_ends_worker(self):
        client=self.start_armed();self.apply(180)
        self.worker.heartbeat(clock()-2)
        self.assertTrue(self.worker.end.wait(.5))
        self.assertEqual(client.calls[-1],('stop',))
        self.assertTrue(self.worker.snapshot()['fault'])
    def test_protocol_failure_holds_recording_instead_of_ending_episode(self):
        client=self.start_armed();client.fail_next=True
        self.worker.request_action(180)
        self.wait_for(lambda:self.worker.snapshot()['state']=='CONTROL_HOLD')
        self.assertFalse(self.worker.end.is_set())
        self.assertEqual(self.worker.snapshot()['fault'],'')
        self.assertFalse(self.worker.snapshot()['applied_known'])

    def test_transport_outage_recovers_but_never_replays_queued_request(self):
        client=self.start_armed();self.apply(180)
        client.recovery_error=requests.ConnectTimeout('offline')
        client.fail_next=requests.ReadTimeout('lost ACK')
        self.worker.request_action(210)
        self.wait_for(lambda:self.worker.snapshot()['state']=='COMM_UNAVAILABLE')
        self.assertFalse(self.worker.snapshot()['applied_known'])
        self.worker.request_action(-225)  # A queued request must be invalidated at recovery.
        client.recovery_error=None
        self.wait_for(lambda:self.worker.snapshot()['state']=='STOPPED' and self.worker.snapshot()['awaiting_fresh_request'])
        count=len([c for c in client.calls if c[0]=='motor'])
        until=clock()+.3
        while clock()<until:
            self.worker.heartbeat(clock());time.sleep(.005)
        self.assertEqual(len([c for c in client.calls if c[0]=='motor']),count)
        self.assertFalse(self.worker.end.is_set())
        self.assertNotIn(('motor',225,-1),client.calls)
        self.apply(-225)
        self.assertIn(('probe',),client.calls)
        self.assertIn(('verify',),client.calls)

    def test_normal_zero_request_after_recovery_is_not_user_abort(self):
        client=self.start_armed()
        client.fail_next=requests.ConnectTimeout('offline')
        self.worker.request_action(180)
        self.wait_for(lambda:self.worker.snapshot()['recovery_id']>0 and self.worker.snapshot()['state']=='STOPPED')
        self.apply(0)
        self.assertFalse(self.worker.snapshot()['user_aborted'])
        self.assertFalse(self.worker.end.is_set())
        self.apply(180)

    def test_reboot_hold_requires_user_resume_then_a_new_action(self):
        client=self.start_armed()
        client.fail_next=requests.ReadTimeout('lost ACK')
        client.recovery_error=BoardRebootError('ESP32 reboot detected')
        self.worker.request_action(180)
        self.wait_for(lambda:self.worker.snapshot()['state']=='REBOOT_HOLD')
        before=len(client.calls)
        self.worker.request_action(225)
        self.worker.heartbeat(clock());time.sleep(.04)
        self.assertFalse(any(c[0]=='motor' for c in client.calls[before:]))
        self.worker.resume()
        self.wait_for(lambda:self.worker.snapshot()['state']=='STOPPED')
        self.assertTrue(self.worker.snapshot()['awaiting_fresh_request'])
        self.apply(225)

    def test_reboot_resume_only_from_matching_reboot_hold(self):
        w=self.worker
        w.state='REBOOT_HOLD';w.recovery_id=4
        self.assertFalse(w.resume_after_reboot(3))
        self.assertTrue(w.resume_after_reboot(4))
        for state in ('COMM_UNAVAILABLE','CONTROL_HOLD','HOLD','STOPPED'):
            w.state=state
            self.assertFalse(w.resume_after_reboot(4),state)
        w.state='REBOOT_HOLD';w.abort()
        self.assertFalse(w.resume_after_reboot(4))

    def test_en_reset_resumes_and_remeasures_without_user_r(self):
        client=self.start_armed()
        progress=SweepProgress([dict(action=180,pwm=180,direction=1,duration_s=.1,kind='drive')],
                               self.events,max_retries=1,reboot_resume_delay_s=.05)
        failed=[False]
        original=client.set_motor
        def set_motor(pwm,direction):
            if not failed[0]:
                failed[0]=True
                client.fail_next=requests.ReadTimeout('lost ACK')
                client.recovery_error=BoardRebootError('ESP32 reboot detected')
            return original(pwm,direction)
        client.set_motor=set_motor
        deadline=clock()+3.;completed=False;saw_hold=False
        while clock()<deadline:
            self.worker.heartbeat(clock());status=self.worker.snapshot()
            saw_hold|=status['state']=='REBOOT_HOLD'
            completed=progress.tick(clock(),status,self.worker)
            if completed:break
            time.sleep(.005)
        self.assertTrue(completed,self.worker.snapshot())
        self.assertTrue(saw_hold)
        self.assertEqual(progress.reboot_resumes,1)
        self.assertEqual(progress.valid_intervals,[0])
        events=[e['event'] for e in self.events.rows]
        self.assertIn('automatic_reboot_resume_scheduled',events)
        self.assertNotIn('user_resume',events)
        motors=[c for c in client.calls if c[0]=='motor']
        self.assertEqual(len(motors),2)  # failed attempt + fresh remeasurement only

    def test_reboot_countdown_is_cancelled_by_abort_or_state_change(self):
        for change in ('abort','recovered'):
            with self.subTest(change=change):
                log=MemoryLog()
                motor=type('M',(),{})();motor.end=threading.Event();motor.calls=[]
                motor.resume_after_reboot=lambda gen:motor.calls.append(gen) or True
                motor.request_action=lambda action:1
                motor.hold=lambda *args,**kwargs:None
                p=SweepProgress([dict(action=180,pwm=180,direction=1,duration_s=5.,kind='drive')],
                                log,reboot_resume_delay_s=5.)
                hold=dict(state='REBOOT_HOLD',recovery_id=1,hold_reason_code='BOARD_REBOOT')
                p.tick(10.,hold,motor)
                self.assertEqual(p.reboot_resume_at,15.)
                if change=='abort':
                    motor.end.set();p.tick(20.,hold,motor)
                else:
                    p.tick(12.,dict(hold,state='STOPPED',awaiting_fresh_request=True,applied_known=True,
                                    applied_request_id=0,applied_action=0),motor)
                    p.tick(20.,dict(hold,state='STOPPED',awaiting_fresh_request=True,applied_known=True,
                                    applied_request_id=0,applied_action=0),motor)
                self.assertEqual(motor.calls,[])
                self.assertIsNone(p.reboot_resume_at)

    def test_reboot_countdown_not_rescheduled_while_resume_is_pending(self):
        log=MemoryLog()
        motor=type('M',(),{})();motor.end=threading.Event();motor.calls=[]
        motor.resume_after_reboot=lambda gen:motor.calls.append(gen) or True
        p=SweepProgress([dict(action=180,pwm=180,direction=1,duration_s=5.,kind='drive')],
                        log,reboot_resume_delay_s=5.)
        hold=dict(state='REBOOT_HOLD',recovery_id=3,hold_reason_code='BOARD_REBOOT')
        p.tick(10.,hold,motor);p.tick(15.,hold,motor)
        self.assertEqual(motor.calls,[3])
        for t in (15.01,15.1,30.):p.tick(t,hold,motor)  # worker still verifying
        self.assertEqual(motor.calls,[3])
        self.assertEqual(sum(r['event']=='automatic_reboot_resume_scheduled' for r in log.rows),1)
        p.tick(31.,dict(hold,recovery_id=4),motor)  # verification failed: new hold
        self.assertEqual(p.reboot_resume_at,36.)

    def test_manual_policy_never_auto_resumes_reboot(self):
        log=MemoryLog()
        motor=type('M',(),{})();motor.end=threading.Event()
        motor.resume_after_reboot=lambda gen:self.fail('must not auto resume')
        p=SweepProgress([dict(action=180,pwm=180,direction=1,duration_s=5.,kind='drive')],log)
        hold=dict(state='REBOOT_HOLD',recovery_id=1,hold_reason_code='BOARD_REBOOT')
        p.tick(10.,hold,motor);p.tick(100.,hold,motor)
        self.assertIsNone(p.reboot_resume_at)

    def test_abort_during_outage_is_latched_and_cannot_resume(self):
        client=self.start_armed()
        client.recovery_error=requests.ConnectTimeout('offline')
        client.fail_next=requests.ReadTimeout('lost ACK')
        self.worker.request_action(180)
        self.wait_for(lambda:self.worker.snapshot()['state']=='COMM_UNAVAILABLE')
        before=len([c for c in client.calls if c[0]=='motor'])
        self.worker.abort();self.worker.resume();self.worker.request_action(225)
        self.worker.join(1)
        self.assertFalse(self.worker.is_alive())
        self.assertTrue(self.worker.snapshot()['user_aborted'])
        self.assertEqual(len([c for c in client.calls if c[0]=='motor']),before)

    def test_automatic_resume_only_accepts_matching_retry_limit_hold(self):
        w=self.worker
        w.state='HOLD';w.hold_reason_code=INTERVAL_RETRY_LIMIT;w.recovery_id=7
        self.assertFalse(w.resume(automatic=True,expected_recovery_id=6))
        self.assertTrue(w.resume(automatic=True,expected_recovery_id=7))
        w.state='REBOOT_HOLD'
        self.assertFalse(w.resume(automatic=True,expected_recovery_id=7))
        w.state='HOLD';w.hold_reason_code='ACK_UNCONFIRMED'
        self.assertFalse(w.resume(automatic=True,expected_recovery_id=7))
        w.abort()
        self.assertFalse(w.resume())

    def test_automatic_verification_failure_does_not_replay_old_action(self):
        client=self.start_armed();self.apply(180)
        self.worker.hold('retry limit',code=INTERVAL_RETRY_LIMIT)
        self.wait_for(lambda:self.worker.snapshot()['state']=='HOLD')
        client.recovery_error=BoardRebootError('reboot during cooldown')
        generation=self.worker.snapshot()['recovery_id']
        self.assertTrue(self.worker.resume(automatic=True,expected_recovery_id=generation))
        self.wait_for(lambda:self.worker.snapshot()['state']=='REBOOT_HOLD')
        self.assertEqual(self.worker.snapshot()['hold_reason_code'],'BOARD_REBOOT')
        self.assertFalse(self.worker.resume(automatic=True,expected_recovery_id=generation))
        self.assertFalse(self.worker.end.is_set())

    def test_manager_and_worker_automatically_remeasure_after_retry_limit(self):
        client=self.start_armed()
        original=client.set_motor
        failures=[2]
        def set_motor(pwm,direction):
            if failures[0]:
                failures[0]-=1
                client.fail_next=requests.ReadTimeout('temporary outage')
            return original(pwm,direction)
        client.set_motor=set_motor
        progress=SweepProgress([dict(action=180,pwm=180,direction=1,duration_s=.05,kind='drive')],
                               self.events,max_retries=1,cooldown_s=.02)
        deadline=clock()+3.
        completed=False
        while clock()<deadline:
            self.worker.heartbeat(clock())
            completed=progress.tick(clock(),self.worker.snapshot(),self.worker)
            if completed:break
            time.sleep(.005)
        self.assertTrue(completed,self.worker.snapshot())
        self.assertEqual(progress.auto_recoveries,{0:1})
        self.assertEqual(progress.valid_intervals,[0])
        self.assertEqual(len([e for e in self.events.rows if e['event']=='user_resume']),0)
        self.assertEqual(self.worker.snapshot()['resume_attempt_id'],1)
        self.assertFalse(self.worker.end.is_set())


class SweepRecoveryTests(unittest.TestCase):
    class Motor:
        def __init__(self):
            self.requests=[];self.holds=[];self.resumes=0;self.end=threading.Event()
            self.resume_calls=[];self.hold_codes=[]
        def request_action(self,action):self.requests.append(action);return len(self.requests)
        def hold(self,reason,*,code='USER_HOLD'):self.holds.append(reason);self.hold_codes.append(code)
        def resume(self,**kwargs):self.resumes+=1;self.resume_calls.append(kwargs);return True

    def setUp(self):
        self.log=MemoryLog();self.motor=self.Motor()
        self.schedule=[dict(action=180,pwm=180,direction=1,duration_s=5.,kind='drive')]
        self.progress=SweepProgress(self.schedule,self.log,max_retries=1)
        self.ready=dict(state='STOPPED',recovery_id=0,applied_known=True,
            applied_request_id=0,applied_request_t_ack=0.,applied_action=0,awaiting_fresh_request=False)

    def test_outage_pauses_timer_and_restarts_full_interval_with_new_id(self):
        p=self.progress
        self.assertFalse(p.tick(100.,self.ready,self.motor))
        running=dict(self.ready,state='RUNNING',applied_request_id=1,
                     applied_request_t_ack=100.1,applied_action=180)
        p.tick(100.1,running,self.motor)
        self.assertEqual(p.deadline,105.1)
        outage=dict(running,state='COMM_UNAVAILABLE',recovery_id=1,applied_known=False)
        p.tick(102.,outage,self.motor);p.tick(150.,outage,self.motor)
        self.assertIsNone(p.deadline)
        self.assertFalse(p.valid_intervals)
        recovered=dict(self.ready,recovery_id=1,awaiting_fresh_request=True)
        p.tick(151.,recovered,self.motor)
        self.assertEqual(p.request_id,2)
        self.assertEqual(self.motor.requests,[180,180])
        p.tick(151.1,dict(running,recovery_id=1),self.motor)  # old ACK cannot start the timer
        self.assertIsNone(p.deadline)
        fresh=dict(running,recovery_id=1,applied_request_id=2,applied_request_t_ack=151.2)
        p.tick(151.2,fresh,self.motor)
        self.assertEqual(p.deadline,156.2)
        self.assertTrue(p.tick(156.3,fresh,self.motor))
        self.assertEqual(p.valid_intervals,[0])
        self.assertEqual(p.interrupted_intervals,[0])

    def test_recovery_generation_detects_outage_even_if_wait_snapshot_was_missed(self):
        p=self.progress;p.tick(10.,self.ready,self.motor)
        p.tick(11.,dict(self.ready,recovery_id=1,awaiting_fresh_request=True),self.motor)
        self.assertEqual(p.request_id,2)
        self.assertEqual(len([r for r in self.log.rows if r['event']=='interval_interrupted']),1)

    def test_late_failure_invalidates_previous_interval_and_rewinds(self):
        self.schedule.append(dict(self.schedule[0],action=-180,direction=-1))
        p=self.progress;p.tick(10.,self.ready,self.motor)
        running=dict(self.ready,state='RUNNING',applied_request_id=1,
                     applied_request_t_ack=10.,applied_action=180)
        p.tick(10.,running,self.motor);p.tick(15.1,running,self.motor)
        self.assertEqual(p.valid_intervals,[0])
        self.assertEqual(p.index,1)
        recovered=dict(self.ready,recovery_id=1,failure_request_id=1,awaiting_fresh_request=True)
        p.tick(15.2,recovered,self.motor)
        self.assertEqual(p.index,0)
        self.assertEqual(p.valid_intervals,[])
        self.assertEqual(self.motor.requests,[180,-180,180])

    def test_retry_limit_holds_without_completing_and_user_can_resume(self):
        p=self.progress;p.tick(10.,self.ready,self.motor)
        recovered=dict(self.ready,recovery_id=1,awaiting_fresh_request=True)
        p.tick(11.,recovered,self.motor)  # first automatic remeasurement
        recovered['recovery_id']=2
        self.assertFalse(p.tick(12.,recovered,self.motor))
        self.assertTrue(p.retry_hold)
        self.assertTrue(self.motor.holds)
        self.assertEqual(len(self.motor.requests),2)
        p.tick(1000.,recovered,self.motor)
        self.assertEqual(len(self.motor.requests),2)
        p.resume(1001.,self.motor)
        p.tick(1002.,dict(recovered,recovery_id=3),self.motor)
        self.assertEqual(len(self.motor.requests),3)
        self.assertEqual(self.motor.resumes,1)

    def test_zero_interval_is_remeasured_not_treated_as_user_abort(self):
        self.schedule[0].update(action=0,pwm=0,direction=0,kind='coast')
        p=self.progress;p.tick(10.,self.ready,self.motor)
        p.tick(11.,dict(self.ready,state='COMM_UNAVAILABLE',recovery_id=1),self.motor)
        p.tick(20.,dict(self.ready,recovery_id=1,awaiting_fresh_request=True),self.motor)
        self.assertEqual(self.motor.requests,[0,0])

    def _cooldown_hold(self):
        p=self.progress;p.tick(10.,self.ready,self.motor)
        p.interrupt(10.1,'outage');p.retry_hold=True
        return dict(self.ready,state='HOLD',recovery_id=1,hold_reason_code=INTERVAL_RETRY_LIMIT,
                    awaiting_fresh_request=True,resume_attempt_id=0)

    def test_cooldown_is_nonblocking_and_waits_for_verification_before_new_id(self):
        status=self._cooldown_hold();p=self.progress
        p.tick(11.,status,self.motor)
        self.assertEqual(p.cooldown_until,13.5)
        p.tick(13.49,status,self.motor)
        self.assertEqual(self.motor.resumes,0)
        p.tick(13.5,status,self.motor)
        self.assertEqual(self.motor.resume_calls,[dict(automatic=True,expected_recovery_id=1)])
        self.assertEqual(len(self.motor.requests),1)
        p.tick(14.,status,self.motor)  # request is still in progress
        self.assertEqual(self.motor.resumes,1)
        p.tick(14.1,dict(self.ready,recovery_id=1,awaiting_fresh_request=True,resume_attempt_id=1),self.motor)
        self.assertEqual(self.motor.requests,[180,180])
        self.assertEqual(p.request_id,2)
        self.assertIsNone(p.deadline)
        self.assertFalse(p.retry_hold)

    def test_three_failed_cooldown_verifications_require_manual_resume(self):
        status=self._cooldown_hold();p=self.progress
        for start,end in ((11.,13.5),(13.6,16.1),(16.2,18.7)):
            p.tick(start,status,self.motor)
            p.tick(end+.001,status,self.motor)
            status['resume_attempt_id']+=1
        p.tick(19.,status,self.motor);p.tick(999.,status,self.motor)
        self.assertEqual(self.motor.resumes,3)
        self.assertEqual(p.auto_recoveries[0],3)
        self.assertTrue(p.retry_hold)
        self.assertIsNone(p.cooldown_until)
        self.assertEqual(self.motor.requests,[180])
        self.assertTrue(any(r['event']=='automatic_cooldown_limit' for r in self.log.rows))

    def test_reboot_or_protocol_hold_cancels_scheduled_automatic_resume(self):
        for state,code in (('REBOOT_HOLD','BOARD_REBOOT'),('CONTROL_HOLD','PROTOCOL_ERROR'),('HOLD','USER_HOLD')):
            with self.subTest(state=state,code=code):
                self.setUp()
                status=self._cooldown_hold();p=self.progress;p.tick(11.,status,self.motor)
                p.tick(20.,dict(status,state=state,hold_reason_code=code,recovery_id=2),self.motor)
                self.assertEqual(self.motor.resumes,0)
                self.assertIsNone(p.cooldown_until)

    def test_abort_during_cooldown_prevents_resume_and_new_requests(self):
        status=self._cooldown_hold();p=self.progress;p.tick(11.,status,self.motor)
        self.motor.end.set()
        p.tick(20.,status,self.motor)
        self.assertEqual(self.motor.resumes,0)
        self.assertEqual(self.motor.requests,[180])
        self.assertIsNone(p.cooldown_until)


class AnalysisRecoveryTests(unittest.TestCase):
    def test_permanent_failure_cutoff_is_preserved_for_old_recordings(self):
        from .analyze_recording import invalid_command_after
        events=[dict(event='http',success=False,retryable=False,t_ack=12.)]
        self.assertEqual(invalid_command_after(events),12.)
        self.assertEqual(invalid_command_after(events,episode_recovery=True),float('inf'))
        events.append(dict(event='fault',t=30.))
        self.assertEqual(invalid_command_after(events,episode_recovery=True),30.)

    def test_discarded_attempt_is_not_a_measurement_even_when_output_was_known(self):
        from .analyze_recording import measurement_windows
        rows=[dict(event='interval_started',request_id=1,t_ack=10.),
              dict(event='interval_interrupted',request_id=1,t_start=9.,t=12.),
              dict(event='interval_started',request_id=2,t_ack=20.),
              dict(event='interval_end',request_id=2,t=25.,valid=True),
              dict(event='interval_started',request_id=3,t_ack=30.)]
        self.assertEqual(measurement_windows(rows),[(20.,25.)])


class OfflineRawActionTests(unittest.TestCase):
    def test_analysis_retains_signed_pwm_without_pivots(self):
        self._run_fixture(schema=2)

    def test_recovered_output_and_discarded_measurement_are_independent(self):
        self._run_fixture(schema=3)

    def _run_fixture(self,schema):
        from . import analyze_recording
        class Detector:
            def __init__(self,*a,**kw):self.i=0
            def predict(self,frame):
                self.i+=1
                obj=dict(**{'class':'toy'},center=[20+self.i,50],confidence=.9,xyxy=[10,40,40,60])
                return obj,[obj]
        class Pivots:
            fixed=None
            moved=False
            def update(self,frame):return False,[]
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'metadata.json').write_text(json.dumps(dict(ended_at='done',workers_stopped=True,
                schema=schema,action_encoding='signed_pwm',require_pivots=False)),encoding='utf-8')
            with (root/'frames.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=['frame_id','video_index','t_capture']);w.writeheader()
                for i in range(10):w.writerow(dict(frame_id=i,video_index=i,t_capture=100+i*.1))
            events=[dict(event='action_request',action=210,t_request=100.),
                dict(event='http',success=True,endpoint='/motor',pwm=210,direction=1,pwm_a=210,pwm_b=0,t_send=100.,t_ack=100.02),
                dict(event='action_request',action=-210,t_request=100.31),
                dict(event='http',success=True,endpoint='/stop',pwm=0,direction=0,pwm_a=0,pwm_b=0,t_send=100.31,t_ack=100.33),
                dict(event='http',success=True,endpoint='/motor',pwm=210,direction=-1,pwm_a=0,pwm_b=210,t_send=100.65,t_ack=100.68),
                dict(event='action_request',action=0,t_request=100.79),
                dict(event='http',success=True,endpoint='/stop',pwm=0,direction=0,pwm_a=0,pwm_b=0,t_send=100.79,t_ack=100.81)]
            # A recovered status failure invalidates only its uncertainty window.
            events.extend([
                dict(event='communication_uncertain',t_start=100.09),
                dict(event='http',endpoint='/status',success=False,retryable=schema<3,t_send=100.09,t_ack=100.13),
                dict(event='communication_recovered',t_start=100.09,t_end=100.19)])
            if schema>=3:
                attempts=[dict(event='interval_started',request_id=1,t_ack=100.02),
                    dict(event='interval_end',request_id=1,t=100.3,valid=True),
                    dict(event='interval_interrupted',request_id=1,t_start=100.,t=100.31),
                    dict(event='interval_started',request_id=2,t_ack=100.33),
                    dict(event='interval_end',request_id=2,t=100.61,valid=True),
                    dict(event='interval_started',request_id=3,t_ack=100.68),
                    dict(event='interval_end',request_id=3,t=100.79,valid=True)]
                (root/'schedule.jsonl').write_text('\n'.join(json.dumps(e) for e in attempts),encoding='utf-8')
            (root/'commands.jsonl').write_text('\n'.join(json.dumps(e) for e in events),encoding='utf-8')
            writer=cv2.VideoWriter(str(root/'raw.avi'),cv2.VideoWriter_fourcc(*'MJPG'),10,(160,120))
            self.assertTrue(writer.isOpened())
            for i in range(10):writer.write(np.full((120,160,3),i*20,np.uint8))
            writer.release()
            with patch.object(analyze_recording,'ToyDetector',Detector),patch.object(analyze_recording,'PivotDetector',Pivots),patch.object(sys,'argv',['analyze',str(root),'--device','cpu']):
                analyze_recording.main()
            with (root/'tracks_actions.csv').open(encoding='utf-8') as file:
                rows=list(csv.DictReader(file))
            self.assertEqual(rows[2]['acked_action'],'210')
            self.assertEqual(rows[1]['communication_uncertain'],'True')
            self.assertEqual(rows[1]['command_known'],'False')
            self.assertEqual(rows[2]['communication_uncertain'],'False')
            self.assertEqual(rows[2]['command_known'],'True')
            self.assertEqual(rows[2]['measurement_valid'],'False' if schema>=3 else 'True')
            self.assertEqual(rows[5]['measurement_valid'],'True')
            self.assertEqual(rows[5]['acked_action'],'0')
            self.assertEqual(rows[5]['requested_action'],'-210')
            self.assertEqual(rows[5]['command_in_flight'],'False')
            self.assertEqual(rows[7]['acked_action'],'-210')
            self.assertEqual(rows[5]['observation_valid'],'True')
            self.assertEqual(rows[9]['acked_action'],'0')
            report=json.loads((root/'offline_analysis.json').read_text())
            self.assertIn('-210',report['speed_px_s_by_acked_action'])
            self.assertIn('0',report['speed_px_s_by_acked_action'])


if __name__=='__main__':unittest.main()


class OperatorAlertTests(unittest.TestCase):
    class Player:
        def __init__(self):self.played=[]
        def play(self,kind,text):self.played.append(kind)

    class Progress:
        reboot_resume_delay_s=5.;reboot_resume_at=None;cooldown_until=None;retry_hold=False

    def setUp(self):
        from .alerts import OperatorAlerts
        self.player=self.Player();self.progress=self.Progress()
        self.alerts=OperatorAlerts(self.player,en_after_s=5.,repeat_s=8.)

    def test_short_outage_is_silent_long_outage_asks_for_en_and_repeats(self):
        a,p=self.alerts,self.progress
        self.assertIsNone(a.update(0.,dict(state='COMM_UNAVAILABLE'),p))
        self.assertIsNone(a.update(4.9,dict(state='COMM_UNAVAILABLE'),p))
        self.assertIn('EN',a.update(5.,dict(state='COMM_UNAVAILABLE'),p))
        a.update(12.9,dict(state='COMM_UNAVAILABLE'),p);a.update(13.,dict(state='COMM_UNAVAILABLE'),p)
        self.assertEqual(self.player.played,['en_required','en_required'])

    def test_self_recovered_short_outage_plays_nothing(self):
        a,p=self.alerts,self.progress
        a.update(0.,dict(state='COMM_UNAVAILABLE'),p);a.update(1.,dict(state='STOPPED'),p)
        self.assertEqual(self.player.played,[])

    def test_en_reboot_countdown_then_recovered_chime(self):
        a,p=self.alerts,self.progress
        a.update(0.,dict(state='COMM_UNAVAILABLE'),p);a.update(6.,dict(state='COMM_UNAVAILABLE'),p)
        p.reboot_resume_at=15.
        self.assertIn('AUTO RESUME',a.update(10.,dict(state='REBOOT_HOLD'),p))
        a.update(14.,dict(state='REBOOT_HOLD'),p)
        p.reboot_resume_at=None
        a.update(16.,dict(state='STOPPED'),p)
        self.assertEqual(self.player.played,['en_required','reboot_countdown','recovered'])

    def test_manual_policy_and_protocol_hold_ask_for_r(self):
        a,p=self.alerts,self.progress
        p.reboot_resume_delay_s=None
        self.assertIn('PRESS R',a.update(0.,dict(state='REBOOT_HOLD'),p))
        self.assertIn('PRESS R',a.update(1.,dict(state='CONTROL_HOLD'),p))
        self.assertEqual(self.player.played,['manual_resume'])

    def test_cooldown_hold_is_automatic_and_silent(self):
        a,p=self.alerts,self.progress
        p.cooldown_until=3.;p.retry_hold=True
        self.assertIsNone(a.update(0.,dict(state='HOLD'),p))
        p.cooldown_until=None
        self.assertIn('PRESS R',a.update(1.,dict(state='HOLD'),p))

    def test_user_abort_silences_alerts(self):
        self.assertIsNone(self.alerts.update(10.,dict(state='COMM_UNAVAILABLE',user_aborted=True),self.progress))
        self.assertEqual(self.player.played,[])
