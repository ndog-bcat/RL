"""Schedules for motion reversal and motor-off coast recording."""
import math


def build_transition_schedule(levels=(180, 195, 210, 225, 240, 255),
                              drive_seconds=2., coast_seconds=2., repeats=1):
    levels = list(levels)
    if (not levels or len(set(levels)) != len(levels)
            or any(type(p) is not int or not 180 <= p <= 255 for p in levels)):
        raise ValueError('levels must be unique integer PWM values in 180..255')
    if not math.isfinite(drive_seconds) or not 0 < drive_seconds <= 2:
        raise ValueError('drive-seconds must be >0 and <=2')
    if not math.isfinite(coast_seconds) or not 0 < coast_seconds <= 10:
        raise ValueError('coast-seconds must be >0 and <=10')
    if type(repeats) is not int or repeats < 1:
        raise ValueError('repeats must be positive')
    schedule = []
    trial_id = 0

    def trial(actions, trial_kind, repeat):
        nonlocal trial_id
        start = len(schedule)
        trial_id += 1
        for action, duration, kind in actions:
            schedule.append(dict(action=action, pwm=abs(action),
                direction=1 if action > 0 else -1 if action < 0 else 0,
                duration_s=float(duration), kind=kind, trial_id=trial_id,
                trial_kind=trial_kind, repeat=repeat, recovery_start=start))

    for repeat in range(repeats):
        directions = (1, -1) if repeat % 2 == 0 else (-1, 1)
        for pwm in levels:
            for sign in directions:
                trial([(0, coast_seconds, 'preparation_coast'),
                       (sign*pwm, drive_seconds, 'stop_precondition'),
                       (0, coast_seconds, 'stop_coast')], 'stop', repeat)
        for source in levels:
            for target in levels:
                for sign in directions:
                    # No explicit rest between the two drives: the existing
                    # motor worker alone inserts its STOP ACK + 200ms coast.
                    trial([(0, coast_seconds, 'preparation_coast'),
                           (sign*source, drive_seconds, 'reverse_precondition'),
                           (-sign*target, drive_seconds, 'reverse_drive'),
                           (0, coast_seconds, 'reverse_coast')], 'reverse', repeat)
    return levels, schedule
