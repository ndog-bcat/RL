import ast
from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from .pwm_measurement import MotionThresholds,baseline_thresholds,evaluate_motion,summarize_trials
from .pwm_calibrator import PWMCalibrator


def stationary(seed=1,duration=2.4):
    rng=np.random.default_rng(seed)
    t=np.arange(0,duration+.001,.05)
    return np.c_[t,np.full(len(t),100)+rng.normal(0,.2,len(t)),
                 np.full(len(t),200)+rng.normal(0,.2,len(t))]


class MotionTests(unittest.TestCase):
    def test_stationary_noise_is_not_movement(self):
        thresholds=baseline_thresholds(stationary())
        result=evaluate_motion(stationary(2),thresholds,0,2.4)
        self.assertTrue(result['valid'])
        self.assertFalse(result['meaningful_motion'])

    def test_sustained_motion_and_roundtrip_are_detected(self):
        thresholds=baseline_thresholds(stationary())
        t=np.arange(0,2.401,.05)
        for points in (np.c_[t,100+t*25,np.full(len(t),200)],
                       np.c_[t,100+30*np.sin(t*np.pi/1.2),200+30*(1-np.cos(t*np.pi/1.2))]):
            result=evaluate_motion(points,thresholds,0,2.4)
            self.assertTrue(result['valid'])
            self.assertTrue(result['meaningful_motion'])

    def test_gaps_and_identity_jumps_are_invalid_not_still(self):
        thresholds=baseline_thresholds(stationary())
        a=stationary()
        for bad in (a[np.r_[0:10,30:len(a)]],np.c_[a[:,0],a[:,1]+np.where(a[:,0]>1,1000,0),a[:,2]]):
            result=evaluate_motion(bad,thresholds,0,2.4)
            self.assertFalse(result['valid'])
            self.assertIsNone(result['meaningful_motion'])

    def test_baseline_rejects_real_motion(self):
        a=stationary()
        a[:,1]+=a[:,0]*30
        with self.assertRaises(ValueError):
            baseline_thresholds(a)

    def test_short_detection_flicker_does_not_count_as_sustained(self):
        a=stationary()
        a[20:23,1]+=15
        result=evaluate_motion(a,baseline_thresholds(stationary(4)),0,2.4)
        self.assertTrue(result['valid'])
        self.assertFalse(result['meaningful_motion'])

    def test_confirmed_minimum_is_per_direction_and_kind(self):
        trials=[dict(direction=1,pwm=80,kind='startup',valid=True,meaningful_motion=v,median_speed_px_s=20)
                for v in (True,True,False)]
        trials += [dict(direction=-1,pwm=100,kind='startup',valid=True,meaningful_motion=True,median_speed_px_s=20)]
        result=summarize_trials(trials)
        self.assertEqual(result['directions']['1']['minimum_confirmed_start_pwm'],80)
        self.assertIsNone(result['directions']['-1']['minimum_confirmed_start_pwm'])
        self.assertIsNone(result['directions']['1']['minimum_confirmed_hold_pwm'])


class GuardTests(unittest.TestCase):
    def make_worker(self,directory):
        class Log:
            rows=[]
            def write(self,row):
                self.rows.append(row)
        class Client:
            calls=[]
            def stop(self):
                self.calls.append(('stop',))
            def set_motor(self,pwm,direction):
                self.calls.append(('motor',pwm,direction))
        worker=PWMCalibrator(None,Path(directory),Log(),Log(),ip='unused')
        worker.client=Client()
        worker.thresholds=MotionThresholds(8,8,.5,2,20)
        return worker

    def test_reversal_stops_without_queuing_and_requires_reselection(self):
        with tempfile.TemporaryDirectory() as d,patch('dynamics.pwm_calibrator.clock',return_value=10) as clock:
            worker=self.make_worker(d)
            worker.stage='DRIVE'
            worker.pwm=100
            worker.active_job={'pwm':100,'kind':'startup'}
            worker.jobs.append({'pwm':110,'kind':'startup'})
            worker.handle('direction',-1)
            self.assertEqual(worker.direction,1)
            self.assertEqual(worker.pwm,0)
            self.assertFalse(worker.jobs)
            self.assertFalse(worker.trials[-1]['valid'])
            clock.return_value=11.99
            worker.handle('direction',-1)
            self.assertEqual(worker.direction,1)
            clock.return_value=12.01
            worker.handle('direction',-1)
            self.assertEqual(worker.direction,-1)
            self.assertFalse(any(c[0]=='motor' for c in worker.client.calls))

    def test_raw_trial_uses_requested_pwm_not_fixed_90(self):
        with tempfile.TemporaryDirectory() as d,patch('dynamics.pwm_calibrator.clock',return_value=10):
            worker=self.make_worker(d)
            worker.active_job={'pwm':73,'kind':'startup'}
            worker.begin_measurement()
            self.assertEqual(worker.client.calls[-1],('motor',73,1))
            self.assertAlmostEqual(worker.phase_until,12.25)

    def test_preview_cannot_start_motor(self):
        with tempfile.TemporaryDirectory() as d,patch('dynamics.pwm_calibrator.clock',return_value=10):
            worker=self.make_worker(d)
            worker.stage='READY'
            worker.hardware=False
            worker.last_seen=10
            worker.handle('scan',None)
            self.assertEqual(worker.pwm,0)
            self.assertFalse(worker.jobs)

    def test_coarse_plan_includes_ceiling_and_does_not_reverse(self):
        with tempfile.TemporaryDirectory() as d,patch('dynamics.pwm_calibrator.clock',return_value=10):
            worker=self.make_worker(d)
            worker.stage='READY'
            worker.last_seen=10
            worker.start_next=lambda:None
            worker.handle('scan',None)
            self.assertEqual(worker.jobs[0]['pwm'],40)
            self.assertEqual(worker.jobs[-1]['pwm'],255)
            self.assertEqual(sum(j['pwm']==255 for j in worker.jobs),3)
            self.assertEqual(worker.direction,1)

    def test_numeric_script_blocks_direct_and_early_reverse(self):
        source=Path(__file__).resolve().parents[1]/'experiments/numeric_control.py'
        tree=ast.parse(source.read_text(encoding='utf-8-sig'))
        tree.body=[n for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom,ast.Assign,ast.FunctionDef))]
        namespace={}
        exec(compile(tree,str(source),'exec'),namespace)
        namespace['session'].close()
        calls=[]
        namespace['set_motor']=lambda pwm,direction:calls.append(('motor',pwm,direction))
        def stop():
            calls.append(('stop',))
            namespace['last_stop_ack']=10.
        namespace['stop_motor']=stop
        with patch.object(namespace['time'],'perf_counter',return_value=10.) as clock:
            namespace['execute']('1 100')
            namespace['execute']('-1 100')
            self.assertEqual(calls,[('motor',100,1),('stop',)])
            clock.return_value=11.99
            namespace['execute']('-1 100')
            self.assertEqual(len(calls),2)
            clock.return_value=12.01
            namespace['execute']('-1 100')
            self.assertEqual(calls[-1],('motor',100,-1))


if __name__=='__main__':
    unittest.main()
