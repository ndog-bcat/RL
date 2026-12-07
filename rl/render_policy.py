"""Side-by-side demo video: a trained policy vs a baseline on the same episode seed.

    python -m rl.render_policy --run runs/rl/ppo/main/seed0 --baseline random --seed 10000 --seconds 60

Both panels use the same reset seed, so cats, start positions and randomised
parameters are identical at t=0; trajectories diverge with the toy's actions.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from rl.cat_toy_env import CatToyEnv
from rl.evaluate import BASELINES, load_run_policy
from scripts.run_cat_toy_sim import LOOP

W, H, S, OX, OY = 640, 480, 140, 40, 70
COLORS = {'reo': (60, 200, 60), 'oz': (230, 160, 40)}  # BGR


def px(p, xoff):
    return (xoff + int(OX + p[0] * S), int(OY + p[1] * S))


def rollout(make_policy, seed, seconds, action_repeat=2, reward_variant='A', opener=False):
    env = CatToyEnv(action_repeat=action_repeat, episode_seconds=seconds, reward_variant=reward_variant, opener=opener)
    frames = []
    env.render_hook = lambda t, pos, states, pwm, catches: frames.append(
        (t, np.array(pos), {n: dict(corners=s['body_corners'], box=s['bbox_xyxy'], state=s['state']) for n, s in states.items()},
         pwm, catches, env._scripted))
    act = make_policy(seed)
    obs, info = env.reset(seed=seed)
    trunc = False
    while not trunc:
        obs, _, _, trunc, info = env.step(act(obs, info['action_mask']))
    return frames, info['episode_stats']


def draw(canvas, xoff, frame, trail, label):
    t, pos, cats, pwm, catches, scripted = frame
    for a, b in zip(LOOP, LOOP[1:] + LOOP[:1]):
        cv2.line(canvas, px(a, xoff), px(b, xoff), (80, 80, 80), 1)
    for p in LOOP:
        cv2.circle(canvas, px(p, xoff), 6, (120, 120, 120), -1)
    for a, b in zip(trail[:-1], trail[1:]):
        cv2.line(canvas, px(a, xoff), px(b, xoff), (200, 120, 40), 1)
    for n, c in cats.items():
        x1, y1, x2, y2 = c['box']
        cv2.rectangle(canvas, px((x1, y1), xoff), px((x2, y2), xoff), (90, 90, 90), 1)
        color = (0, 0, 230) if c['state'] == 'LUNGE' else COLORS[n]
        cv2.polylines(canvas, [np.array([px(q, xoff) for q in c['corners']], np.int32)], True, color, 2)
        cx, cy = np.mean(c['corners'], axis=0)
        cv2.putText(canvas, f"{n} {c['state']}", px((cx - .25, cy - .2), xoff), 0, .4, color, 1)
    cv2.circle(canvas, px(pos, xoff), 7, (255, 0, 255), -1)
    cv2.putText(canvas, label, (xoff + 12, 24), 0, .6, (235, 235, 235), 1)
    cv2.putText(canvas, f't={t:4.1f}s  PWM {int(pwm):+4d}  catches {catches}', (xoff + 12, 48), 0, .5, (200, 200, 200), 1)
    phase, color = ('OPENER (scripted, not scored)', (60, 200, 255)) if scripted else ('POLICY', (120, 230, 120))
    cv2.putText(canvas, phase, (xoff + 12, H - 16), 0, .5, color, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True, help='trained run directory (model.pt + config.json)')
    ap.add_argument('--baseline', default='random', help=f'{list(BASELINES)} or another run directory')
    ap.add_argument('--seed', type=int, default=10_000)
    ap.add_argument('--seconds', type=float, default=60.)
    ap.add_argument('--out', type=Path, default=None)
    ap.add_argument('--opener', action='store_true', help="scripted attraction routine first (both panels)")
    args = ap.parse_args()
    make_policy, repeat, variant = load_run_policy(args.run)
    left, ls = rollout(make_policy, args.seed, args.seconds, repeat, variant, args.opener)
    name = ' '.join(Path(args.run).parts[-3:]).upper()
    if args.baseline in BASELINES:
        right, rs = rollout(BASELINES[args.baseline], args.seed, args.seconds, 2, variant, args.opener)
        right_name, tag = f'baseline: {args.baseline}', args.baseline
    else:
        other, other_repeat, other_variant = load_run_policy(args.baseline)
        right, rs = rollout(other, args.seed, args.seconds, other_repeat, other_variant, args.opener)
        right_name = ' '.join(Path(args.baseline).parts[-3:]).upper()
        tag = '_'.join(Path(args.baseline).parts[-2:])
    out = args.out or Path(args.run) / f'demo_vs_{tag}_seed{args.seed}{"_opener" if args.opener else ""}.mp4'
    video = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*'mp4v'), 30, (2 * W, H))
    tl, tr = [], []
    for fl, fr in zip(left, right):
        tl, tr = (tl + [tuple(fl[1])])[-45:], (tr + [tuple(fr[1])])[-45:]
        canvas = np.full((H, 2 * W, 3), 24, np.uint8)
        draw(canvas, 0, fl, tl, name)
        draw(canvas, W, fr, tr, right_name)
        cv2.line(canvas, (W, 0), (W, H), (60, 60, 60), 1)
        video.write(canvas)
    video.release()
    for side, s in (('left ', ls), ('right', rs)):
        print(f'  {side}: {s["catches_per_min"]:.1f} catches/min, PWM>=240 {s["fast_frac"]:.0%}, PWM>=210 {s["fast210_frac"]:.0%}, '
              f'reversals/min {s["reversals_per_min"]:.1f}')
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
