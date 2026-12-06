"""Delay direction and filtering checks on an artificial recorded session."""
import bisect
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from .dataset import load_session
from .compare_recording import select_segment


class ActionAlignmentTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.actions=[180,-180,0];self.times=[0.,1.,1.7]
        (self.root/'metadata.json').write_text(json.dumps(dict(ended_at='done',workers_stopped=True,
            schema=3,completed=True,pivots_fixed=[[0,0],[100,0],[100,100],[0,100]])))
        self.events=[dict(event='http',success=True,endpoint='/motor' if a else '/stop',
            t_send=max(0,t-.005),t_ack=t,pwm=abs(a),direction=int(np.sign(a))) for t,a in zip(self.times,self.actions)]
        self.write_events()
        schedule=[dict(event='interval_started',request_id=1,t_ack=0.),dict(event='interval_end',request_id=1,t=3.,valid=True)]
        (self.root/'schedule.jsonl').write_text('\n'.join(json.dumps(x) for x in schedule))
        self.rows=[]
        for i in range(1,51):
            t=i/20
            self.rows.append(dict(frame_id=i,t_capture=t,toy_x=t*10,toy_y=30,toy_vx=10,toy_vy=0,
                acked_action=self.actions[bisect.bisect_right(self.times,t)-1],command_known='True',
                communication_uncertain='False',measurement_valid='True',observation_valid='True',
                velocity_valid='True',pivots_moved='False'))
        self.write_rows()

    def tearDown(self):self.temp.cleanup()

    def write_events(self):
        (self.root/'commands.jsonl').write_text('\n'.join(json.dumps(x) for x in self.events))

    def write_rows(self):
        for name in ('observations.csv','tracks_actions.csv'):
            with (self.root/name).open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(self.rows[0]));writer.writeheader();writer.writerows(self.rows)

    def test_positive_lag_uses_earlier_command_without_changing_files(self):
        before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in self.root.iterdir()}
        blocks,_=load_session(self.root,action_lag_s=.2);found=[]
        for b in blocks:
            for t,a in zip(b.times,b.actions):
                self.assertAlmostEqual(a,self.actions[bisect.bisect_right(self.times,t-.2)-1]/255)
                if abs(t-1.1)<1e-8:found.append(a)
        self.assertEqual(found,[180/255])
        self.assertEqual(before,{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in self.root.iterdir()})

    def test_zero_lag_preserves_default(self):
        old,_=load_session(self.root);zero,_=load_session(self.root,action_lag_s=0)
        self.assertEqual(len(old),len(zero))
        for a,b in zip(old,zero):
            np.testing.assert_array_equal(a.states,b.states);np.testing.assert_array_equal(a.actions,b.actions)

    def test_shifted_uncertainty_and_camera_mask_are_excluded(self):
        self.events.extend([dict(event='communication_uncertain',t_start=1.05),dict(event='communication_recovered',t_start=1.05,t_end=1.15)])
        self.write_events();self.rows[35]['measurement_valid']='False';self.rows[35]['observation_valid']='False';self.write_rows()
        blocks,_=load_session(self.root,action_lag_s=.2)
        for b in blocks:
            self.assertFalse(np.any((b.times>=1.05)&(b.times<1.35)))
            self.assertFalse(np.any((b.frame_ids>=36)&(b.frame_ids<=40)))

    def test_video_seed_has_known_delayed_commands(self):
        start,_=select_segment(self.rows,5,.5,[],action_lag_s=.2,first_ack=0.)
        self.assertGreaterEqual(float(self.rows[start]['t_capture']),.2)

    def test_invalid_lag_rejected(self):
        for lag in (-.1,2.,float('nan')):
            with self.assertRaises(ValueError):load_session(self.root,action_lag_s=lag)


if __name__=='__main__':unittest.main()
