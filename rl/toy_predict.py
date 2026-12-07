"""Where will the toy be? A small along-the-loop predictor for the labelling tool.

The toy is confined to the pivot loop, so its state is (arc position, arc speed). Steady speeds per
|PWM| come from the learned dynamics model (transition_context_v3, 3 s step responses); the speed
approaches the target with a first-order lag `tau`, and a direction change first coasts 0.2 s at
PWM 0 (firmware rule). Positive PWM moves toward decreasing arc position (same convention as the
simulator). `tau` and `scale` are fitted on real-rig logs (fit(): 5 runs of 2026-12-07, 2595 cases;
1 s ahead median error 0.18, 90th percentile 0.78 plane units; the real toy runs at ~0.7x the
model's steady speeds).
"""
import numpy as np

from rl.cat_toy_env import LOOP, PERIMETER, _SEG, _SEG_START, loop_progress

SPEED = {0: 0., 180: 1.11, 195: 1.57, 210: 2.40, 225: 3.14, 240: 3.53, 255: 3.92}  # arc units / s
DIRECTION = -1  # arc direction of positive PWM
TAU, SCALE = .25, .7  # fitted on the rig


def target_speed(pwm, scale=1.):
    return DIRECTION * np.sign(pwm) * SPEED[abs(int(pwm))] * scale


def point_at(s):
    """Plane point at arc position s (wraps)."""
    s = s % PERIMETER
    i = int(np.searchsorted(_SEG_START, s, side='right') - 1)
    i = min(i, len(_SEG) - 1)
    a, b = _SEG[i]
    u = (s - _SEG_START[i]) / max(1e-9, _SEG_START[i + 1] - _SEG_START[i])
    return a + u * (b - a)


def unwrap(ds):
    return (ds + PERIMETER / 2) % PERIMETER - PERIMETER / 2


def rollout(s0, v0, commands, dt, last_dir=0, tau=TAU, scale=SCALE, coast=.2):
    """commands: PWM per step of dt. Returns arc positions after each step (unwrapped, from s0)."""
    s, v, out, t_coast = float(s0), float(v0), [], 0.
    d_prev = last_dir
    for pwm in commands:
        d = int(np.sign(pwm))
        if d and d_prev and d != d_prev and t_coast < coast:
            target, t_coast = 0., t_coast + dt  # firmware coast before a reversal
        else:
            target = target_speed(pwm, scale)
            if d:
                d_prev, t_coast = d, 0.
        v += (target - v) * (1 - np.exp(-dt / tau))
        s += v * dt
        out.append(s)
    return np.array(out)


def fit(run_dirs, horizon=1., taus=(.15, .2, .25, .3, .35, .45, .6), scales=(.6, .7, .8, .9, 1., 1.1, 1.2)):
    """Grid-fit tau / scale on real runs: predict `horizon` s ahead with the commands actually applied."""
    import csv
    cases = []
    for d in run_dirs:
        rows = list(csv.DictReader(open(f'{d}/decisions.csv', encoding='utf-8')))
        t = np.array([float(r['t']) for r in rows])
        seen = np.array([r['toy_seen'] == '1' for r in rows])
        xy = np.array([[float(r['toy_x'] or 'nan'), float(r['toy_y'] or 'nan')] for r in rows])
        app = np.array([int(r['applied_pwm']) for r in rows])
        ok_state = np.array([r.get('motor_state') in ('RUNNING', 'STOPPED', 'REVERSING') for r in rows])
        s = np.array([loop_progress(p) if np.isfinite(p).all() else np.nan for p in xy])
        for k in range(2, len(rows)):
            j = np.searchsorted(t, t[k] + horizon)
            if j >= len(rows) or not (seen[k] and seen[k - 2] and seen[j]) or not ok_state[k - 2:j + 1].all():
                continue
            v0 = unwrap(s[k] - s[k - 2]) / (t[k] - t[k - 2])
            cmds = np.repeat(app[k:j], np.maximum(1, np.round(np.diff(t[k:j + 1]) / (1 / 30)).astype(int)))
            last = int(np.sign(next((a for a in app[k - 1::-1] if a), 0)))
            cases.append((s[k], v0, cmds, last, unwrap(s[j] - s[k])))
    best = None
    for tau in taus:
        for sc in scales:
            err = [abs(rollout(s0, v0, c, 1 / 30, last, tau, sc)[-1] - s0 - truth) for s0, v0, c, last, truth in cases]
            e = float(np.median(err))
            if best is None or e < best[0]:
                best = (e, tau, sc, float(np.percentile(err, 90)))
    return dict(cases=len(cases), median_err=best[0], p90_err=best[3], tau=best[1], scale=best[2])
