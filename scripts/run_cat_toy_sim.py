"""Couple the learned toy dynamics model with the video-tuned cat simulator.

No hardware, no RL: the toy is driven by a scripted random-hold PWM policy
(same reversal-coast rule as the recorder) and stepped ONLY by the learned
model after a single initialisation from a held-out recorded history.

Coordinates: the toy model works in its pivot-normalised local frame; the cat
works in the plane where pivots are TL(.7,.5) TR(3.2,.5) BR(3.2,2.3) BL(.7,2.3).
A 4-point homography maps one to the other. Pivot correspondence was checked on
a raw toy-camera frame (same room, sofa at the bottom): P2=TL, P3=TR, P1=BR, P0=BL.

    python -m scripts.run_cat_toy_sim --seconds 60 --out runs/cat_toy_sim/demo
"""
import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch

from cat_sim.model import CatSimulator, ToyMotion
from cat_sim.observation import body_contains
from cat_sim.video_profiles import video_config
from dynamics.dataset import split_sessions
from dynamics.preview_model import load_model, step as model_step
from dynamics.relative_coordinates import TRANSITION_REPRESENTATION, normalize_blocks
from dynamics.transition_data import load_transition_dataset

ROOT = Path(__file__).resolve().parents[1]
PLANE = {2: (.7, .5), 3: (3.2, .5), 1: (3.2, 2.3), 0: (.7, 2.3)}  # toy pivot index -> plane
LOOP = [(.7, .5), (3.2, .5), (3.2, 2.3), (.7, 2.3)]
ACTIONS = (-255, -240, -225, -210, -195, -180, 0, 180, 195, 210, 225, 240, 255)


def loop_distance(p):
    best = 1e9
    for a, b in zip(LOOP, LOOP[1:] + LOOP[:1]):
        a, b = np.asarray(a), np.asarray(b)
        u = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
        best = min(best, float(np.linalg.norm(p - (a + u * (b - a)))))
    return best


class LearnedToy:
    def __init__(self, model_path, block_index=0):
        self.model, ckpt = load_model(model_path)
        if getattr(self.model, 'representation', None) != TRANSITION_REPRESENTATION:
            raise ValueError('Expected a pivot_transition_v1 checkpoint')
        self.history = ckpt['history']
        config = json.loads((Path(model_path).parent / 'config.json').read_text())
        blocks, _ = load_transition_dataset(ROOT / config['dataset'])
        blocks = [replace(b, representation=TRANSITION_REPRESENTATION) for b in normalize_blocks(blocks)]
        _, val = split_sessions(blocks, ckpt['preprocessing']['validation_sessions'])
        self.init_blocks = sorted((b for b in val if len(b.times) >= self.history + 5), key=lambda b: len(b.times), reverse=True)
        self.members = list(self.model.models)
        self.reset(block_index)

    def reset(self, block_index=0, member=None):
        """Re-initialise from a held-out block; member=None keeps the full ensemble mean."""
        self.model.models = self.members if member is None else [self.members[member % len(self.members)]]
        b = self.block = self.init_blocks[block_index % len(self.init_blocks)]
        h = self.history
        self.states = b.states[:h].copy()
        self.actions = b.actions[:h].copy()
        self.deltas = np.r_[0., np.diff(b.times[:h])]
        self.age = b.velocity_age[:h].copy()
        self.context = b.command_context[:h].copy()
        self.times = list(b.times[:h] - b.times[h - 1])
        self.t = 0.
        self.previous = float(self.actions[-1] * 255)
        self.last_dir = int(np.sign(self.previous))
        self.stopped_at = None
        self.last_change = 0.
        local = b.geometry[:8].reshape(4, 2)
        self.H = cv2.getPerspectiveTransform(np.float32(local), np.float32([PLANE[i] for i in range(4)]))
        self.length_scale_px = b.length_scale_px

    def to_plane(self, state):
        p = cv2.perspectiveTransform(np.float32([[state[:2], state[:2] + 1e-3 * state[2:4]]]), self.H)[0]
        return p[0], (p[1] - p[0]) / 1e-3

    def plane_state(self):
        return self.to_plane(self.states[-1])

    def step(self, desired, dt):
        t = self.t
        direction = int(np.sign(desired))
        actual = desired
        # Recorder rule: at least 0.2 s of coasting before reversing direction.
        if direction and self.last_dir and direction != self.last_dir:
            if self.previous:
                self.stopped_at = t
            if self.stopped_at is not None and t - self.stopped_at < .2 - 1e-9:
                actual = 0
        if actual:
            self.last_dir, self.stopped_at = int(np.sign(actual)), None
        elif self.previous and self.stopped_at is None:
            self.stopped_at = t
        if actual != self.previous:
            self.last_change = t
        self.actions[-1] = actual / 255
        self.context[-1] = [desired / 255, min(2., t - self.last_change), 0.]
        nxt = model_step(self.model, self.block, self.states, self.actions, self.deltas, self.age, dt, self.context)
        if not np.isfinite(nxt).all():
            raise RuntimeError('Toy rollout became non-finite')
        self.states = np.vstack((self.states[1:], nxt))
        self.t += dt
        self.times.append(self.t)
        self.age = np.r_[self.age[1:], self.times[-1] - np.mean(self.times[-self.history:])]
        self.deltas = np.r_[self.deltas[1:], dt]
        self.actions = np.r_[self.actions[1:], actual / 255]
        self.context = np.vstack((self.context[1:], [desired / 255, min(2., self.t - self.last_change), 0.]))
        self.previous = actual
        return actual


def random_hold_policy(rng):
    """Scripted stand-in for an escape policy: hold a random PWM 0.5-2 s."""
    state = dict(until=0., action=0)

    def policy(t):
        if t >= state['until']:
            state['action'] = int(rng.choice(ACTIONS))
            state['until'] = t + rng.uniform(.5, 2.)
        return state['action']
    return policy


def draw(canvas, xoff, cat_state, toy_xy, trail, label, catches):
    def px(p):
        return (xoff + int(40 + p[0] * 140), int(50 + p[1] * 140))
    for a, b in zip(LOOP, LOOP[1:] + LOOP[:1]):
        cv2.line(canvas, px(a), px(b), (70, 70, 70), 1)
    for p in LOOP:
        cv2.circle(canvas, px(p), 6, (120, 120, 120), -1)
    for a, b in zip(trail[:-1], trail[1:]):
        cv2.line(canvas, px(a), px(b), (200, 120, 40), 1)
    corners = np.array([px(c) for c in cat_state['body_corners']], np.int32)
    color = (0, 0, 230) if cat_state['state'] == 'LUNGE' else (60, 200, 60)
    cv2.polylines(canvas, [corners], True, color, 2)
    cv2.circle(canvas, px(toy_xy), 7, (255, 0, 255), -1)
    if not cat_state['target_visible']:
        cv2.putText(canvas, 'toy not seen', (xoff + 12, 470), 0, .5, (0, 160, 255), 1)
    cv2.putText(canvas, f"{label}  {cat_state['state']}/{cat_state['strategy']}  catches {catches}",
                (xoff + 12, 24), 0, .5, (230, 230, 230), 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', type=Path, default=ROOT / 'runs/dynamics/train/transition_context_v3/best_model.pt')
    ap.add_argument('--seconds', type=float, default=60.)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--block', type=int, default=0, help='held-out block used once for initialisation')
    ap.add_argument('--toy-dt', type=float, default=1 / 15, help='toy model step (training median 0.066 s)')
    ap.add_argument('--catch-padding', type=float, default=.05, help='provisional contact margin (plane units)')
    ap.add_argument('--no-video', action='store_true')
    ap.add_argument('--out', type=Path, default=ROOT / 'runs/cat_toy_sim/demo')
    args = ap.parse_args()
    torch.set_num_threads(2)
    rng = np.random.default_rng(args.seed)
    toy = LearnedToy(args.model, args.block)
    policy = random_hold_policy(rng)
    names = ('reo', 'oz')
    cats = [CatSimulator(video_config(n), seed=args.seed + i) for i, n in enumerate(names)]
    args.out.mkdir(parents=True, exist_ok=True)
    video = None
    if not args.no_video:
        video = cv2.VideoWriter(str(args.out / 'preview.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 30, (1280, 480))
    sub = 2
    cat_dt = args.toy_dt / sub
    catches = [0, 0]
    last_catch = [-9., -9.]
    trail, rows = [], []
    toy_speed, toy_loop = [], []
    with (args.out / 'trajectory.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['t', 'pwm', 'toy_x', 'toy_y', 'toy_vx', 'toy_vy', 'loop_dist'] +
                   [f'{n}_{k}' for n in names for k in ('x', 'y', 'state', 'visible', 'contact')])
        for k in range(int(args.seconds / args.toy_dt)):
            t = k * args.toy_dt
            p0, v0 = toy.plane_state()
            applied = toy.step(policy(t), args.toy_dt)
            p1, v1 = toy.plane_state()
            toy_speed.append(float(np.linalg.norm(v1)))
            toy_loop.append(loop_distance(p1))
            trail = (trail + [tuple(p1)])[-45:]
            for s in range(sub):
                a = s / sub
                pos, vel = p0 + a * (p1 - p0), v0 + a * (v1 - v0)
                frame_states = []
                for i, cat in enumerate(cats):
                    st = cat.step(ToyMotion(float(pos[0]), float(pos[1]), float(vel[0]), float(vel[1])), cat_dt)
                    contact = body_contains(st, pos, args.catch_padding)
                    tc = t + (s + 1) * cat_dt
                    if contact and tc - last_catch[i] > 1.:
                        catches[i] += 1
                    if contact:
                        last_catch[i] = tc
                    frame_states.append((st, contact))
                if video is not None:
                    canvas = np.full((480, 1280, 3), 24, np.uint8)
                    for i, (st, _) in enumerate(frame_states):
                        draw(canvas, i * 640, st, pos, trail, names[i], catches[i])
                    cv2.putText(canvas, f't={t:.1f}s  PWM {applied:+d}  learned toy model, scripted random PWM',
                                (12, 462), 0, .45, (180, 180, 180), 1)
                    video.write(canvas)
            w.writerow([round(t + args.toy_dt, 3), applied, *np.round(p1, 4), *np.round(v1, 4), round(toy_loop[-1], 4)] +
                       [x for st, c in frame_states for x in (round(st['x'], 4), round(st['y'], 4), st['state'], st['target_visible'], c)])
    if video is not None:
        video.release()
    ts, tl = np.array(toy_speed), np.array(toy_loop)
    summary = dict(
        model=str(args.model), seconds=args.seconds, toy_dt=args.toy_dt, seed=args.seed,
        init_block=dict(session=toy.block.session, block=int(toy.block.block)),
        toy=dict(speed_median=round(float(np.median(ts)), 3), speed_p90=round(float(np.percentile(ts, 90)), 3),
                 loop_distance_median=round(float(np.median(tl)), 3), loop_distance_p95=round(float(np.percentile(tl, 95)), 3),
                 loop_distance_max=round(float(tl.max()), 3)),
        catches=dict(zip(names, catches)),
        catches_per_min={n: round(c / args.seconds * 60, 2) for n, c in zip(names, catches)},
        caveats=['Scripted random PWM, not an escape policy.',
                 'Catch = toy inside cat body rectangle + padding; provisional contact proxy.',
                 'Cat parameters partly video-fitted, vision FOV/occlusion are priors.'])
    (args.out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
