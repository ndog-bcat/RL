import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from control.motor_controller import MotorController
from control.esp32_adapter import ESP32Adapter
from .state import VelocityEstimator,features
from .vision import OBS_FIELDS
from .config import step_pwm_action
from .motor import MeasuredClient,MotorWorker
from .motor import CONTROL_FIELDS
from .config import clock
from .detector import select_toy
from .pivot import PivotDetector


def synthetic_episode(path,offset=0):
    path.mkdir(parents=True)
    (path/'metadata.json').write_text(json.dumps({'hardware':True,'ended_at':'synthetic fixture',
                                                 'synthetic_test_fixture':True}),encoding='utf-8')
    with (path/'observations.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=OBS_FIELDS)
        w.writeheader()
        for i,t in enumerate(np.arange(0,4,.0333333333333333)):
            row={'episode_id':0,'frame_id':i,'t_capture':100+t,'t_infer_done':100+t+.01,
                 'toy_x':offset+100+10*t,'toy_y':200,'toy_vx':10,'toy_vy':0,
                 'observation_valid':True,'toy_detected':True,'velocity_valid':True,'pivots_valid':True}
            for k,p in enumerate(((0,0),(400,0),(400,400),(0,400))):
                row[f'pivot_{k}_x']=p[0]+offset
                row[f'pivot_{k}_y']=p[1]
            w.writerow(row)
    events=[{'event':'http','endpoint':'/stop','success':True,'t_send':99.,'t_ack':99.01,'pwm_a':0,'pwm_b':0},
            {'event':'http','endpoint':'/motor','success':True,'t_send':101.25,'t_ack':101.28,'pwm_a':96,'pwm_b':0}]
    (path/'commands.jsonl').write_text('\n'.join(json.dumps(e) for e in events),encoding='utf-8')


class PipelineTests(unittest.TestCase):
    def test_motor_only_mode_arms_without_vision_and_stops_on_exit(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        import time
        from control.motor_controller import MotorCommand
        class Log:
            def write(self,row):
                pass
        class FakeClient:
            calls=[]
            def __init__(self,*args):
                self.acknowledged=MotorCommand(0,0)
                self.known=True
                self.last_ack_time=clock()
                self.session=SimpleNamespace(close=lambda:None)
            def stop(self):
                self.acknowledged=MotorCommand(0,0)
                self.last_ack_time=clock()
                self.calls.append(('stop',0))
            def status(self):
                return {'motor_pwm':self.acknowledged.pwm,'motor_dir':self.acknowledged.direction}
            def set_motor(self,pwm,direction):
                self.acknowledged=MotorCommand(pwm,direction)
                self.last_ack_time=clock()
                self.calls.append(('motor',pwm))
        worker=MotorWorker(Log(),Log(),hardware=True,require_tracking=False)
        def wait_for(predicate):
            deadline=clock()+1
            while clock()<deadline:
                worker.heartbeat()
                if predicate():
                    return True
                time.sleep(.01)
            return False
        with patch('dynamics.motor.MeasuredClient',FakeClient):
            worker.heartbeat()
            worker.start()
            worker.arm()
            try:
                self.assertTrue(wait_for(lambda:worker.snapshot()['armed']))
                worker.request_action(195)
                self.assertTrue(wait_for(lambda:worker.snapshot()['applied_pwm']==195))
                self.assertIn(worker.snapshot()['state'],('STARTING','RUNNING'))
            finally:
                worker.end.set()
                worker.join(1)
        self.assertEqual(FakeClient.calls[-1],('stop',0))

    def test_intermittent_pivot_can_be_calibrated_without_simultaneous_frames(self):
        from unittest.mock import Mock
        pivot=PivotDetector()
        positions=np.array([[100,100],[300,100],[300,300],[100,300]],np.float32)
        def detections(ids):
            corners=[(positions[i]+np.array([[-10,-10],[10,-10],[10,10],[-10,10]],np.float32)).reshape(1,4,2) for i in ids]
            return corners,np.array(ids,np.int32).reshape(-1,1),[]
        sequence=[detections([1] if k%3==0 else [0,2,3]) for k in range(15)]
        pivot.detector=Mock()
        pivot.detector.detectMarkers.side_effect=sequence
        frame=np.zeros((400,400,3),np.uint8)
        for _ in range(15):
            valid,_=pivot.update(frame)
        self.assertTrue(valid)
        np.testing.assert_allclose(pivot.fixed,positions)
        shifted=detections([1])
        shifted[0][0][:,:,0]+=20
        pivot.detector.detectMarkers.side_effect=None
        pivot.detector.detectMarkers.return_value=shifted
        self.assertFalse(pivot.update(frame)[0])
        self.assertTrue(pivot.moved)

    def test_marker_false_positive_does_not_replace_toy(self):
        marker={'corners_px':[[0,0],[20,0],[20,20],[0,20]]}
        objects=[{'class':'toy','confidence':.99,'center':[10,10]},
                 {'class':'toy','confidence':.8,'center':[40,40]}]
        self.assertIs(select_toy(objects,[marker]),objects[1])
        self.assertTrue(objects[0]['excluded_as_marker'])
        self.assertFalse(objects[1]['excluded_as_marker'])
        self.assertIsNone(select_toy(objects))

    def test_measured_speed_and_phase_report(self):
        from scripts.report_dynamics_measurements import report
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'episode'
            synthetic_episode(path)
            with (path/'controls.csv').open('w',newline='',encoding='utf-8') as f:
                writer=csv.DictWriter(f,fieldnames=CONTROL_FIELDS)
                writer.writeheader()
                for t in np.arange(100,104,.01):
                    pwm=0 if t<101.28 else 96
                    state='STOPPED' if pwm==0 else ('STARTING' if t<102.28 else 'RUNNING')
                    writer.writerow({'t':t,'state':state,'applied_pwm':pwm,'applied_direction':1 if pwm else 0,
                                     'applied_known':True,'requested_action':.3 if pwm else 0,
                                     'remaining_s':0,'armed':True})
            result=report(path)
            self.assertGreater(result['valid_measurements'],50)
            for name in ('speed_by_pwm.csv','phase_transitions.csv','motor_response.png','speed_by_pwm.png'):
                self.assertGreater((path/name).stat().st_size,50)

    def test_http_ack_logging_and_reboot_fault(self):
        import requests
        class Log:
            rows=[]
            def write(self,row):
                self.rows.append(row)
        class Response:
            status_code=200
            def raise_for_status(self):
                pass
            def json(self):
                return {'boot_id':FakeSession.boot,'motor_pwm':90,'motor_dir':-1}
        class FakeSession:
            boot='boot1'
            def get(self,*args,**kwargs):
                return Response()
        log=Log()
        client=MeasuredClient('unused',log,lambda:{'episode_id':0})
        client.session.close()
        client.session=FakeSession()
        client.set_motor(90,-1)
        self.assertTrue(client.known)
        self.assertEqual((log.rows[-1]['pwm_a'],log.rows[-1]['pwm_b']),(0,90))
        self.assertGreaterEqual(log.rows[-1]['t_ack'],log.rows[-1]['t_send'])
        client.status()
        FakeSession.boot='boot2'
        with self.assertRaises(requests.RequestException):
            client.status()
        self.assertFalse(client.known)
        self.assertFalse(log.rows[-1]['success'])

    def test_disarmed_hardware_and_preview_never_send_http(self):
        from unittest.mock import patch
        import threading
        class Log:
            def __init__(self):
                self.called=threading.Event()
            def write(self,row):
                self.called.set()
        for hardware in (True,False):
            events,controls=Log(),Log()
            worker=MotorWorker(events,controls,hardware=hardware)
            worker.heartbeat(clock())
            if not hardware:
                worker.arm()
            with patch('dynamics.motor.MeasuredClient',side_effect=AssertionError('Unexpected HTTP client')):
                worker.start()
                self.assertTrue(controls.called.wait(1))
                worker.end.set()
                worker.join(1)
            self.assertFalse(worker.snapshot()['armed'])
            self.assertFalse(worker.snapshot()['fault'])

    def test_every_integer_pwm_level_is_reachable_in_both_directions(self):
        for direction in (-1,1):
            action=0
            for pwm in range(180,256):
                action=step_pwm_action(action,direction)
                self.assertEqual(action,direction*pwm)
            self.assertEqual(step_pwm_action(action,direction),direction*255)
            for pwm in range(254,179,-1):
                action=step_pwm_action(action,-direction)
                self.assertEqual(action,direction*pwm)
            self.assertEqual(step_pwm_action(action,-direction),0)

    def test_causal_velocity_and_failure_reset(self):
        estimator=VelocityEstimator()
        for t in (0,.04,.09,.13):
            self.assertIsNone(estimator.update(t,[10*t,20*t]))
        np.testing.assert_allclose(estimator.update(.18,[1.8,3.6]),[10,20],atol=1e-8)
        estimator.update(.2,None)
        self.assertIsNone(estimator.update(.25,[999,999]))
        for t in (.3,.35,.4):
            estimator.update(t,[999,999])
        self.assertIsNone(estimator.update(1.,[999,999]))

    def test_reversal_delay_is_after_stop_ack(self):
        class Clock:
            t=0.
            def __call__(self):
                return self.t
        clock=Clock()
        class Client:
            def __init__(self):
                self.calls=[]
            def set_motor(self,pwm,direction):
                self.calls.append(('motor',clock.t,pwm,direction))
                clock.t+=.12
            def stop(self):
                self.calls.append(('stop',clock.t))
                clock.t+=.2
        controller=MotorController()
        client=Client()
        adapter=ESP32Adapter(controller,client,clock)
        controller.set_action(210)
        adapter.update()
        self.assertAlmostEqual(controller.transition_remaining(clock.t),0.)
        clock.t=1.2
        self.assertEqual(adapter.update().pwm,210)
        clock.t=1.4
        controller.set_action(-210)
        self.assertEqual(adapter.update().pwm,0)
        ack=clock.t
        self.assertAlmostEqual(ack,1.6)
        clock.t=ack+controller.config.reverse_delay-.001
        self.assertEqual(adapter.update().pwm,0)
        clock.t=ack+controller.config.reverse_delay+.001
        command=adapter.update()
        self.assertEqual((command.pwm,command.direction),(210,-1))
        self.assertAlmostEqual(controller.transition_remaining(clock.t),0.)




if __name__=='__main__':
    unittest.main()
