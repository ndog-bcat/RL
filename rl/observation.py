"""Policy observation from detector-level measurements (real rig).

Mirrors CatToyEnv._frame/_observe exactly (same features, order and scaling)
so a policy trained in simulation sees the same state on the real rig. Inputs
are plane coordinates (after the pivot homography) of the toy centre and each
cat's bbox centre; None means "not detected this decision".
"""
from collections import deque

import numpy as np

from rl.cat_toy_env import CAT_NAMES, CENTER, PERIMETER, loop_progress


class ObservationBuilder:
    def __init__(self, frame_stack=3, stop_speed=.1, stop_radius=.15, stop_free_no_cat=False, stop_feature=True):
        """stop_free_no_cat: variant J, the stop timer restarts while no cat is detected.
        stop_feature: False for variant K (no stop penalty, so the stop timer is not observed)."""
        self.stop_feature = stop_feature
        self.frame_stack, self.stop_speed, self.stop_radius = frame_stack, stop_speed, stop_radius
        self.stop_free_no_cat = stop_free_no_cat
        self.toy = None
        self.toy_v = np.zeros(2)
        self.toy_visible = False
        self.cat = {n: None for n in CAT_NAMES}
        self.cat_v = {n: np.zeros(2) for n in CAT_NAMES}
        self.cat_seen = {n: False for n in CAT_NAMES}
        self.stop_anchor, self.t_stop = None, 0.
        self.frames = None

    def update(self, dt, toy_xy, cats_xy, applied_pwm, prev_request, coast_frac, extra=()):
        """dt: seconds since the previous decision. Returns the stacked observation.

        extra: variant D command-guard features (CommandGuard.features()), appended last.
        """
        first = self.frames is None
        self.toy_visible = toy_xy is not None
        if self.toy_visible:
            obs = np.asarray(toy_xy, float)
            if not first and self.toy is not None:
                self.toy_v = (obs - self.toy) / dt
            self.toy = obs
        if self.toy is None:
            raise ValueError('The toy must be detected once before the first decision')
        for n in CAT_NAMES:
            xy = cats_xy.get(n)
            self.cat_seen[n] = xy is not None
            if xy is not None:
                obs = np.asarray(xy, float)
                prev = self.cat[n]
                self.cat_v[n] = np.zeros(2) if prev is None or first else (obs - prev) / dt
                self.cat[n] = obs
        # Stop timer from the observed toy (the simulator uses its true speed).
        if not first:
            if self.stop_anchor is None and np.linalg.norm(self.toy_v) <= self.stop_speed:
                self.stop_anchor = self.toy.copy()
            if self.stop_anchor is not None:
                if np.linalg.norm(self.toy - self.stop_anchor) >= self.stop_radius:
                    self.stop_anchor, self.t_stop = None, 0.
                else:
                    self.t_stop += dt
        if self.stop_free_no_cat and not any(self.cat_seen.values()):
            self.stop_anchor, self.t_stop = None, 0.
        frame = self.frame(applied_pwm, prev_request, coast_frac, extra)
        if first:
            self.frames = deque([frame] * self.frame_stack, maxlen=self.frame_stack)
        else:
            self.frames.append(frame)
        return np.concatenate(self.frames)

    def frame(self, applied_pwm, prev_request, coast_frac, extra=()):
        s = loop_progress(self.toy) / PERIMETER * 2 * np.pi
        f = [*(self.toy - CENTER) / 1.5, *self.toy_v / 2, np.sin(s), np.cos(s), float(self.toy_visible)]
        for n in CAT_NAMES:
            if self.cat[n] is None or not self.cat_seen[n]:
                f += [0.] * 7
                continue
            rel = self.cat[n] - self.toy
            dist = float(np.linalg.norm(rel)) + 1e-6
            closing = -float(rel @ (self.cat_v[n] - self.toy_v)) / dist
            f += [1., *rel / 1.5, *self.cat_v[n] / 2, dist / 1.5, closing / 2]
        f += [applied_pwm / 255, prev_request / 255, coast_frac]
        if self.stop_feature:
            f.append(min(self.t_stop, 6.) / 3)
        f += [*extra]
        return np.asarray(f, np.float32)
