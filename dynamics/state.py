from collections import deque

import numpy as np


class VelocityEstimator:
    """Causal least-squares velocity over exactly five valid, recent observations."""
    def __init__(self, count=5, max_gap=.20):
        self.samples = deque(maxlen=count)
        self.max_gap = max_gap

    def reset(self):
        self.samples.clear()

    def update(self, timestamp, point):
        if point is None or not np.isfinite(point).all():
            self.reset()
            return None
        if self.samples and not 0 < timestamp-self.samples[-1][0] <= self.max_gap:
            self.reset()
        self.samples.append((timestamp, np.asarray(point, dtype=float)))
        if len(self.samples) < self.samples.maxlen:
            return None
        times = np.array([r[0] for r in self.samples])
        times -= times.mean()
        denom = times @ times
        if denom < 1e-10:
            return None
        points = np.array([r[1] for r in self.samples])
        return (times[:, None]*points).sum(axis=0)/denom


def features(state, pivots, pwm, previous_pwm):
    state = np.asarray(state, dtype=np.float32)
    pivots = np.asarray(pivots, dtype=np.float32)
    result = np.r_[state, (pivots-state[:2]).reshape(-1), pwm, previous_pwm].astype(np.float32)
    if result.shape != (16,) or not np.isfinite(result).all():
        raise ValueError('Expected 16 finite dynamics input features')
    return result
