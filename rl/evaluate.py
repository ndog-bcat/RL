"""Evaluate trained policies and baselines on the same fixed evaluation seeds.

    python -m rl.evaluate --runs runs/rl/ppo/snap_S2/seed0 runs/rl/ppo/snap_S2/seed1 --baselines random 255 stop

Each run directory with model.pt gets eval.json (greedy policy). Baselines are
written to runs/rl/baselines/<name>/eval.json. Evaluation seeds (10000+) are
never used for training resets, and domain randomisation stays on.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from rl.common import EPISODE_KEYS, ROOT

EVAL_SEED0 = 10_000


def random_hold(seed):
    rng = np.random.default_rng(seed)
    state = dict(a=6, left=0)

    def act(obs, mask=None):  # ignores the mask on purpose: the env enforces it (variant D)
        if state['left'] <= 0:
            state['a'], state['left'] = int(rng.integers(13)), int(rng.integers(4, 16))  # hold 0.5-2 s
        state['left'] -= 1
        return state['a']
    return act


BASELINES = {
    'random': random_hold,
    '255': lambda seed: (lambda obs, mask=None: 12),
    'stop': lambda seed: (lambda obs, mask=None: 6),
}


def mean_ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]  # e.g. resting-cat metrics are undefined in episodes without a resting cat
    if not len(x):
        return dict(mean=float('nan'), ci95=float('nan'))
    half = 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.
    return dict(mean=float(x.mean()), ci95=float(half))


def evaluate(make_policy, episodes, reward_variant='A', action_repeat=2):
    from rl.cat_toy_env import CatToyEnv
    env = CatToyEnv(reward_variant=reward_variant, action_repeat=action_repeat)
    rows = []
    for e in range(episodes):
        seed = EVAL_SEED0 + e
        act = make_policy(seed)
        obs, info = env.reset(seed=seed)
        total, trunc, mask = 0., False, info['action_mask']
        while not trunc:
            obs, r, _, trunc, step_info = env.step(act(obs, mask))
            mask = step_info['action_mask']
            total += r
        rows.append(dict(seed=seed, cats=list(info['cats']), ret=total, **step_info['episode_stats']))
    summary = {k: mean_ci([r[k] for r in rows]) for k in ('ret', *EPISODE_KEYS)}
    return dict(episodes=episodes, summary=summary, rows=rows)


def load_run_policy(run_dir):
    ckpt = Path(run_dir) / 'model.pt'
    config = json.loads((Path(run_dir) / 'config.json').read_text(encoding='utf-8'))
    if config['algo'] == 'ppo':
        from rl.ppo import load_policy
    else:
        from rl.dqn import load_policy
    policy = load_policy(ckpt)
    return (lambda seed: policy), config.get('action_repeat', 2), config.get('reward_variant', 'A')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='*', default=[])
    ap.add_argument('--baselines', nargs='*', default=[], choices=list(BASELINES))
    ap.add_argument('--episodes', type=int, default=30)
    ap.add_argument('--reward-variant', default='A', help='baselines only; runs use their own config')
    args = ap.parse_args()
    jobs = [(Path(r).resolve(), *load_run_policy(r)) for r in args.runs]
    jobs += [(ROOT / 'runs/rl/baselines' / b, BASELINES[b], 2, args.reward_variant) for b in args.baselines]
    for out, make_policy, action_repeat, variant in jobs:
        res = evaluate(make_policy, args.episodes, variant, action_repeat)
        if out.parent.name == 'baselines' and variant.upper() not in ('A', 'B'):
            out = out.with_name(f'{out.name}_{variant.upper()}')  # e.g. baselines/random_D
        out.mkdir(parents=True, exist_ok=True)
        (out / 'eval.json').write_text(json.dumps(res, indent=2), encoding='utf-8')
        s = res['summary']
        print(f"{str(out.relative_to(ROOT)):40s} [{variant}] return {s['ret']['mean']:7.2f}±{s['ret']['ci95']:.2f}  "
              f"catch/min {s['catches_per_min']['mean']:5.2f}±{s['catches_per_min']['ci95']:.2f}  "
              f"|pwm| {s['mean_abs_pwm']['mean']:5.1f}  >=210 {s['fast210_frac']['mean']:.0%}  "
              f"max budget {s['max_budget']['mean']:.2f}  rev/min {s['reversals_per_min']['mean']:5.2f}", flush=True)


if __name__ == '__main__':
    main()
