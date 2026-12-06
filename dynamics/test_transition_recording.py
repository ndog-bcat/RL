"""Offline checks for transition coverage and recovery of driving history."""
import unittest

from .transition_schedule import build_transition_schedule
from .record_actions import TransitionProgress
from . import test_raw_pwm as helpers


class TransitionRecordingTests(unittest.TestCase):
    def test_all_signed_reversals_and_stop_conditions(self):
        levels, schedule = build_transition_schedule()
        reversals = [(schedule[i-1]['action'], s['action'])
                     for i, s in enumerate(schedule) if s['kind'] == 'reverse_drive']
        expected = {(a*sign, -b*sign) for a in levels for b in levels for sign in (1, -1)}
        self.assertEqual(set(reversals), expected)
        self.assertEqual(len(reversals), 72)
        stops = [schedule[i-1]['action'] for i,s in enumerate(schedule) if s['kind']=='stop_coast']
        self.assertEqual(set(stops), {p*sign for p in levels for sign in (1,-1)})
        self.assertEqual(len(stops), 12)
        self.assertTrue(all(s['duration_s'] <= 2 for s in schedule))
        self.assertEqual(sum(s['duration_s'] for s in schedule), 648)

    def test_invalid_duration_cannot_exceed_two_seconds(self):
        for duration in (0, -1, 2.01, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                build_transition_schedule(drive_seconds=duration)
        with self.assertRaises(ValueError):
            build_transition_schedule(levels=[180,180])

    def test_interrupted_reverse_replays_precondition_and_invalidates_old_trial(self):
        _, full = build_transition_schedule(levels=[180])
        start = next(i for i,s in enumerate(full) if s['kind']=='reverse_precondition')-1
        schedule = [dict(s, recovery_start=0) for s in full[start:start+4]]
        log = helpers.MemoryLog(); motor = helpers.SweepRecoveryTests.Motor()
        p = TransitionProgress(schedule,log)
        ready = dict(state='STOPPED',recovery_id=0,applied_known=True,
            applied_request_id=0,applied_request_t_ack=0.,applied_action=0,awaiting_fresh_request=False)
        p.tick(10,ready,motor)
        p.tick(10,dict(ready,applied_request_id=1,applied_request_t_ack=10),motor)
        p.tick(12.01,dict(ready,applied_request_id=1,applied_request_t_ack=10),motor)
        running = dict(ready,state='RUNNING',applied_request_id=2,applied_request_t_ack=12.02,applied_action=180)
        p.tick(12.02,running,motor)
        p.tick(14.03,running,motor)
        self.assertEqual(motor.requests,[0,180,-180])
        self.assertEqual(p.valid_intervals,[0,1])
        p.tick(14.1,dict(running,state='COMM_UNAVAILABLE',recovery_id=1,
                        applied_known=False,failure_request_id=3),motor)
        self.assertEqual(p.index,0)
        self.assertEqual(p.valid_intervals,[])
        self.assertEqual(p.discarded_requests,{1,2,3})
        p.tick(20,dict(ready,recovery_id=1,awaiting_fresh_request=True),motor)
        self.assertEqual(motor.requests,[0,180,-180,0])
        self.assertIsNone(p.deadline)

    def test_coast_interruption_replays_drive_and_leaves_previous_trial_valid(self):
        _, schedule = build_transition_schedule(levels=[180])
        log = helpers.MemoryLog()
        p = TransitionProgress(schedule,log)
        # First stop trial completed; failure during the second trial's coast.
        p.index = 5; p.request_id = 6
        p.valid_intervals = [0,1,2,3,4]
        p.issued = {i+1:dict(index=i,t_start=float(i),attempt=1) for i in range(6)}
        p.interrupt(20.,'outage',6)
        self.assertEqual(p.index,3)
        self.assertEqual(p.valid_intervals,[0,1,2])
        self.assertEqual(p.discarded_requests,{4,5,6})
        self.assertEqual(schedule[p.index+1]['kind'],'stop_precondition')


if __name__ == '__main__':
    unittest.main()
