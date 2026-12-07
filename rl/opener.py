"""Scripted opener: draw the cats' attention before the learned policy takes over.

The owner's routine (2026-12-07): forward half a lap, reverse one lap, forward half a lap, reverse one
lap, forward one lap, at PWM >= 200, with a short stop between segments to spare the motor. Laps are
measured along the loop from the toy position (plane units), so the same code runs in the simulator
and on the rig. The opener is exempt from the high-speed budget (it is the owner's attraction routine,
with direction changes); callers reset the budget when it ends.
"""
from dataclasses import dataclass

from rl.cat_toy_env import PERIMETER, loop_progress

DEFAULT_SEGMENTS = ((1, .5), (-1, 1.), (1, .5), (-1, 1.), (1, 1.))  # (direction sign, laps)


@dataclass
class OpenerConfig:
    segments: tuple = DEFAULT_SEGMENTS
    pwm: int = 210          # lowest action >= 200
    pause_s: float = .8     # stop between segments (> the 0.7 s reversal gap)
    timeout_s: float = 8.   # per segment: give up on a lap that does not progress (toy stuck / unseen)


class Opener:
    def __init__(self, cfg=None):
        self.cfg = cfg or OpenerConfig()
        self.reset()

    def reset(self):
        self.i, self.dist, self.t_seg, self.pause, self.last = 0, 0., 0., 0., None
        self.done = not self.cfg.segments

    def step(self, toy_xy, dt):
        """toy_xy: plane position or None (unseen). Returns the PWM to request this decision."""
        c = self.cfg
        if self.done:
            return 0
        if toy_xy is not None:
            p = loop_progress(toy_xy)
            if self.last is not None and self.pause <= 0:
                d = (p - self.last + PERIMETER / 2) % PERIMETER - PERIMETER / 2
                self.dist += abs(d)
            self.last = p
        if self.pause > 0:
            self.pause -= dt
            return 0
        self.t_seg += dt
        sign, laps = c.segments[self.i]
        if self.dist >= laps * PERIMETER or self.t_seg >= c.timeout_s:
            self.i += 1
            self.dist, self.t_seg = 0., 0.
            if self.i >= len(c.segments):
                self.done = True
                return 0
            self.pause = c.pause_s - dt
            return 0
        return sign * c.pwm

    @property
    def segment(self):
        return self.i
