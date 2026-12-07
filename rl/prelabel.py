"""Rule-based draft labels for real-rig runs; the operator then corrects them in rl/label_tool.py.

The rule is the owner's labelling intent (2026-12-07), written down so that only corrections need
typing:
  - no cat in view (last 1 s)          -> stop
  - a cat approaches                    -> escape along the loop, away from it, at 210 (225 if closer
                                           than 0.8), until the approach has been over for 1 s
  - toy within 0.6 of a cat that is not approaching (old policies drove into resting cats)
                                        -> back off slowly (195), away from it
  - cats in the play area, none approaching
                                        -> go to the loop side farthest from the cats (195, the way
                                           that does not pass a cat) and shuttle there at 180 within
                                           +-0.3 of the side's middle
  - cats in view but only outside the play area (sofa, cat tower; usually resting) -> stop
"Approach" = the ThreatGate test without its near-distance rule: a cat within 2.0 moving itself
toward the toy at >= 0.3/s (1 s hold). The rule only sees logged positions, and
the logged toy did not follow these labels, so every label is a function of the logged state.

    python -m rl.prelabel runs/rl/real/20261207_193558 [more runs]    (writes prelabels.csv)
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from rl.cat_toy_env import CAT_NAMES, LOOP, PERIMETER, _SEG_START, ThreatConfig, ThreatGate, loop_progress
from rl.toy_predict import DIRECTION, point_at, unwrap

APPROACH = ThreatConfig(near=0., far=2., closing=.3, window_s=.5, hold_s=1.)
TOO_CLOSE = .6
SHUTTLE_HALF = .3
AREA = (.7 - .3, .5 - .3, 3.2 + .3, 2.3 + .3)  # pivot rectangle + 0.3: cats beyond it are not watching the loop
MOTOR_OK = ('RUNNING', 'STOPPED', 'REVERSING', 'DRY_RUN', '')
SIDES = [(float(_SEG_START[i]), float(_SEG_START[i + 1])) for i in range(len(LOOP))]  # arc range per side


def _f(x):
    return float(x) if x not in ('', None, 'nan') else np.nan


def pwm_for_arc(direction, mag):
    """PWM that moves along the loop in arc direction `direction` (+1 / -1)."""
    return int(direction * DIRECTION * mag)


def farthest_side(cats_xy):
    best, mid_best = -1., None
    for a, b in SIDES:
        mid = (a + b) / 2
        d = min(float(np.linalg.norm(point_at(mid) - c)) for c in cats_xy)
        if d > best:
            best, mid_best = d, (mid, (b - a) / 2)
    return mid_best


def label_run(run_dir):
    rows = list(csv.DictReader((Path(run_dir) / 'decisions.csv').open(encoding='utf-8')))
    gate = ThreatGate(APPROACH)
    out, last_cat_t, last_toy, last_t = [], -9., None, None
    prev_arc, prev_t = None, None
    for r in rows:
        t = float(r['t'])
        dt = .133 if last_t is None else max(1e-3, t - last_t)
        last_t = t
        if r.get('toy_x') not in ('', None):
            last_toy = np.array([_f(r['toy_x']), _f(r['toy_y'])])
        cats = {n: (np.array([_f(r[f'{n}_x']), _f(r[f'{n}_y'])]) if r.get(f'{n}_seen') == '1' else None) for n in CAT_NAMES}
        seen = {n: c for n, c in cats.items() if c is not None}
        if last_toy is None:
            out.append(None)
            continue
        gate.update(cats, last_toy, dt)
        arc = loop_progress(last_toy)
        v_arc = 0. if prev_arc is None else unwrap(arc - prev_arc) / max(1e-3, t - prev_t)
        prev_arc, prev_t = arc, t
        if seen:
            last_cat_t = t
        control = r.get('control') or 'policy'
        if control != 'policy' or r.get('motor_state', '') not in MOTOR_OK:
            out.append(None)  # opener / wait / link down: nothing to label
            continue
        if t - last_cat_t > 1.:
            out.append(0)
            continue
        if not seen:  # brief detector dropout: keep the previous label
            out.append(out[-1] if out else 0)
            continue
        near = min(seen.values(), key=lambda c: np.linalg.norm(c - last_toy))
        d_near = float(np.linalg.norm(near - last_toy))
        if gate.allowed or d_near < TOO_CLOSE:
            # Escape away from the nearest cat along the loop; avoid running into another cat.
            away = 1 if unwrap(arc - loop_progress(near)) >= 0 else -1
            others = [c for c in seen.values() if c is not near]
            for c in others:
                ahead = unwrap(loop_progress(c) - arc) * away
                if 0 < ahead < 1.5:  # the other cat sits just ahead in that direction
                    away = -away
            out.append(pwm_for_arc(away, (225 if d_near < .8 else 210) if gate.allowed else 195))
            continue
        watching = [c for c in seen.values() if AREA[0] <= c[0] <= AREA[2] and AREA[1] <= c[1] <= AREA[3]]
        if not watching:
            out.append(0)
            continue
        mid, half = farthest_side(watching)
        off = unwrap(arc - mid)
        if abs(off) > half:
            # Not on the target side yet: go there the way that does not pass a cat.
            direction = -1 if off > 0 else 1
            span = abs(off)
            for c in seen.values():
                ahead = unwrap(loop_progress(c) - arc) * direction
                if 0 < ahead < span:
                    direction = -direction
                    break
            out.append(pwm_for_arc(direction, 195))
        elif abs(off) > SHUTTLE_HALF:
            out.append(pwm_for_arc(-np.sign(off), 180))  # band edge: turn back toward the middle
        else:
            moving = np.sign(v_arc) if abs(v_arc) > .15 else (-np.sign(off) or 1)
            out.append(pwm_for_arc(int(moving), 180))  # keep shuttling the way it goes
    return rows, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+', type=Path)
    args = ap.parse_args()
    for run in args.runs:
        rows, labels = label_run(run)
        with (run / 'prelabels.csv').open('w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['k', 't', 'prelabel_pwm'])
            for k, (r, l) in enumerate(zip(rows, labels)):
                w.writerow([k, r['t'], '' if l is None else l])
        l = np.array([x for x in labels if x is not None])
        print(f'{run.name}: {len(l)}/{len(rows)} labelled | stop {np.mean(l == 0):.0%}  slow {np.mean((l != 0) & (abs(l) < 210)):.0%}  '
              f'escape {np.mean(abs(l) >= 210):.0%}')


if __name__ == '__main__':
    main()
