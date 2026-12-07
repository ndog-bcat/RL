"""Labelling clips from the cat-motion videos (clean_videos 1-8), where the real lunges are.

runs/cat_motion_analysis/tracks_raw.csv holds per-frame detections (toy, the interval's cat and the
other cat) for the 42 analysed intervals; overlapping intervals of one video are merged. Each merged
segment becomes a run-like directory under runs/rl/clips/ that rl/label_tool.py and rl/prelabel.py
read like a real-rig run:

  decisions.csv    7.5 Hz decisions (every 4th frame at 30 fps), plane positions, lunge onsets
  frames.csv       video time / frame index of the source video
  config.json      source video path, homography (camera px -> plane)
  transitions.npz  variant-H observations (ObservationBuilder + CommandGuard + ThreatGate)

The toy's motor commands were not logged in these videos. applied_pwm is ESTIMATED from the toy's
speed along the loop (nearest steady speed of rl.toy_predict, 0 below 0.35/s), so the command-history
features of these observations are approximate; positions are measured.

    python -m rl.make_clips
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from rl.cat_toy_env import CAT_NAMES, CommandGuard, ThreatGate, guard_config, loop_progress
from rl.observation import ObservationBuilder
from rl.toy_predict import DIRECTION, SCALE, SPEED, unwrap

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'runs/cat_motion_analysis'
OUT = ROOT / 'runs/rl/clips'
FPS, STEP = 30, 4  # decisions every 4 frames = 0.133 s


def estimate_pwm(v_arc):
    if abs(v_arc) < .35:
        return 0
    mags = [m for m in SPEED if m]
    m = min(mags, key=lambda p: abs(SPEED[p] * SCALE - abs(v_arc)))
    return int(np.sign(v_arc) * DIRECTION * m)


def load_tracks():
    homs = json.loads((SRC / 'homographies.json').read_text(encoding='utf-8'))
    plane = np.float32(homs['plane_points'])
    H = {k: cv2.getPerspectiveTransform(np.float32(v), plane) for k, v in homs['pivots'].items()}
    per_video = defaultdict(dict)  # video -> frame -> dict
    for r in csv.DictReader((SRC / 'tracks_raw.csv').open(encoding='utf-8-sig')):
        v, f = int(r['video']), int(r['frame'])
        d = per_video[v].setdefault(f, dict(t=float(r['t']), pk=r['pivot_key']))
        other = [n for n in CAT_NAMES if n != r['cat']][0]
        for key, px, py in (('toy', 'toy_px', 'toy_py'), (r['cat'], 'cat_px', 'cat_py'), (other, 'other_px', 'other_py')):
            if r[px] and key not in d:
                d[key] = cv2.perspectiveTransform(np.float32([[[float(r[px]), float(r[py])]]]), H[r['pivot_key']])[0, 0]
    lunges = defaultdict(list)
    for r in csv.DictReader((SRC / 'lunges.csv').open(encoding='utf-8-sig')):
        lunges[int(r['interval'].split('_')[0][1:])].append((float(r['t_onset']), r['cat']))
    return per_video, H, homs, lunges


def segments(frames):
    fs = sorted(frames)
    start = prev = fs[0]
    for f in fs[1:]:
        if f - prev > 2 * STEP:
            yield start, prev
            start = f
        prev = f
    yield start, prev


def build(video, f0, f1, frames, H, lunges):
    name = f'v{video}_{f0 / FPS:06.1f}s'
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    guard = CommandGuard(guard_config('H'))
    threat = ThreatGate()
    builder = ObservationBuilder()
    rows, obs, frame_rows = [], [], []
    last_toy, prev_arc, prev_req = None, [], 0
    pk_count = defaultdict(int)
    for k, f in enumerate(range(f0, f1 + 1, STEP)):
        d_f = frames.get(f) or frames.get(f + 1) or frames.get(f - 1)
        if d_f is None:
            continue
        pk_count[d_f['pk']] += 1
        t = d_f['t']
        toy = d_f.get('toy')
        if toy is not None:
            last_toy = np.asarray(toy, float)
        if last_toy is None:
            continue
        arc = loop_progress(last_toy)
        prev_arc.append((t, arc))
        prev_arc = prev_arc[-3:]
        v = unwrap(arc - prev_arc[0][1]) / (t - prev_arc[0][0]) if len(prev_arc) > 1 else 0.
        applied = estimate_pwm(v)
        dt = STEP / FPS
        moved = 0. if len(prev_arc) < 2 else abs(unwrap(prev_arc[-1][1] - prev_arc[-2][1]))
        guard.update(applied, moved, dt)
        cats = {n: (np.asarray(d_f[n], float) if n in d_f else None) for n in CAT_NAMES}
        threat.update(cats, last_toy, dt)
        o = builder.update(dt, toy, {n: c for n, c in cats.items() if c is not None}, applied, prev_req, 0.,
                           list(guard.features()) + threat.features())
        guard.on_request(applied)
        prev_req = applied
        onset = [c for tl, c in lunges.get(video, []) if t - dt / 2 <= tl < t + dt / 2]
        row = dict(k=len(rows), t=round(t - frames[f0]['t'], 4), dt=round(dt, 4), capture_lag_s=0., infer_s=0.,
                   toy_seen=int(toy is not None), toy_x=round(float(last_toy[0]), 4), toy_y=round(float(last_toy[1]), 4),
                   requested_pwm=applied, applied_pwm=applied, motor_state='', control='policy',
                   frame_t=round(t, 4), lunge=onset[0] if onset else '')
        for n in CAT_NAMES:
            c = cats[n]
            row.update({f'{n}_seen': int(c is not None), f'{n}_x': '' if c is None else round(float(c[0]), 4),
                        f'{n}_y': '' if c is None else round(float(c[1]), 4), f'{n}_contact': 0})
        rows.append(row)
        obs.append(o)
    if len(rows) < 10:
        return None
    for f in range(f0, f1 + 1):
        if f in frames:
            frame_rows.append(dict(frame_id=f, t_capture=frames[f]['t'], video_index=f))
    with (d / 'decisions.csv').open('w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (d / 'frames.csv').open('w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=['frame_id', 't_capture', 'video_index'])
        w.writeheader()
        w.writerows(frame_rows)
    pk = max(pk_count, key=pk_count.get)
    (d / 'config.json').write_text(json.dumps(dict(
        source='clean_video clip (commands estimated from toy speed)', video=str(ROOT / f'clean_videos/clean_video_{video}.mp4'),
        reward_variant='H', homography=H[pk].tolist(), image_size=[1920, 1080], pivot_key=pk, first_frame=f0, last_frame=f1,
        decisions=len(rows), lunges=sum(1 for r in rows if r['lunge'])), indent=2), encoding='utf-8')
    obs = np.asarray(obs, np.float32)
    np.savez(d / 'transitions.npz', obs=obs, next_obs=obs, act=np.zeros(len(obs), int), rew=np.zeros(len(obs)), done=np.zeros(len(obs)))
    return name, len(rows), sum(1 for r in rows if r['lunge'])


def main():
    per_video, H, homs, lunges = load_tracks()
    total = 0
    for video in sorted(per_video):
        for f0, f1 in segments(per_video[video]):
            res = build(video, f0, f1, per_video[video], H, lunges)
            if res:
                total += res[2]
                print(f'{res[0]}: {res[1]} decisions ({res[1] * STEP / FPS:.0f} s), lunges {res[2]}')
    print(f'lunge onsets placed: {total} of {sum(len(v) for v in lunges.values())}')


if __name__ == '__main__':
    main()
