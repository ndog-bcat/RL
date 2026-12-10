"""Per-situation evaluation (situations introduced with variant K).

Each situation is run on its own with fixed seeds, and every toy step is split by the simulator's
ground truth into "moving is needed" (a cat pursuing / about to, or the toy inside a resting cat's
ambush range) and "not needed". The policy should stand still in the second and move in the first.

    python -m rl.eval_situations --runs runs/rl/ppo/snap_S2/seed0 --baselines stop random
    python -m rl.eval_situations --runs runs/rl/ppo/snap_S2/seed0 runs/rl/ppo/snap_S2/seed1 runs/rl/ppo/snap_S2/seed2 --variant S2

Situations always use K's cat rule (k_situations=True), so older policies (e.g. H) are compared on the
same situations; a run keeps its own observation layout, masks and gate (its config's reward variant).
--variant is the variant used for baselines. Returns are each run's own reward, so compare them only
within one variant.
Writes <run>/situations.json (or runs/rl/baselines/<name>/situations_<variant>.json).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from rl.common import ROOT
from rl.evaluate import BASELINES, load_run_policy, mean_ci

SITUATIONS = {  # mix over (chase, idle, continuous, empty, watch)
    'empty': (0, 0, 0, 1, 0),
    'rest': (0, 1, 0, 0, 0),
    'watch': (0, 0, 0, 0, 1),
    'approach': (1, 0, 0, 0, 0),
    'continuous': (0, 0, 1, 0, 0),
}
KEYS = ('catches_per_min', 'still_noneed_frac', 'noneed_dist_per_min', 'move_need_frac', 'need_frac',
        'fast210_frac', 'reversals_per_min', 'contact_frac',
        'dodge_laps_mean', 'dodge_laps_max', 'dodges_per_min', 'cmd_changes_per_min', 'speed_changes_per_min')
SEED0 = 20_000


def run_situation(make_policy, variant, mix, episodes, action_repeat=2):
    from rl.cat_toy_env import CatToyEnv
    env = CatToyEnv(reward_variant=variant, action_repeat=action_repeat, episode_mix=mix, k_situations=True)
    rows = []
    for e in range(episodes):
        act = make_policy(SEED0 + e)
        obs, info = env.reset(seed=SEED0 + e)
        trunc, mask, ret = False, info['action_mask'], 0.
        while not trunc:
            obs, r, _, trunc, info = env.step(act(obs, mask))
            mask, ret = info['action_mask'], ret + r
        s = info['episode_stats']
        rows.append(dict(ret_per_min=ret / (env.k * env.decision_dt / 60), **{k: s[k] for k in KEYS}))
    return {k: mean_ci([r[k] for r in rows]) for k in ('ret_per_min', *KEYS)}


def evaluate(make_policy, variant, episodes, action_repeat=2):
    return {name: run_situation(make_policy, variant, mix, episodes, action_repeat) for name, mix in SITUATIONS.items()}


def show(name, res):
    print(name)
    for sit, r in res.items():
        f = {k: v['mean'] for k, v in r.items()}
        print(f"  {sit:10s} return/min {f['ret_per_min']:7.2f}  catch/min {f['catches_per_min']:5.2f}  "
              f"still(no need) {f['still_noneed_frac']:5.0%}  moved/min(no need) {f['noneed_dist_per_min']:5.1f}  "
              f"moving(need) {f['move_need_frac']:5.0%}  need {f['need_frac']:4.0%}  >=210 {f['fast210_frac']:4.0%}  "
              f"rev/min {f['reversals_per_min']:5.1f}  dodge laps {f['dodge_laps_mean']:4.2f} (max {f['dodge_laps_max']:4.2f})  "
              f"speed chg/min {f['speed_changes_per_min']:5.1f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='*', default=[])
    ap.add_argument('--baselines', nargs='*', default=[], choices=list(BASELINES))
    ap.add_argument('--variant', default='K', help='situations / baselines variant')
    ap.add_argument('--episodes', type=int, default=30)
    args = ap.parse_args()
    for run in args.runs:
        make_policy, repeat, variant = load_run_policy(run)
        res = evaluate(make_policy, variant, args.episodes, repeat)
        (Path(run) / 'situations.json').write_text(json.dumps(res, indent=2), encoding='utf-8')
        show(run, res)
    for b in args.baselines:
        res = evaluate(BASELINES[b], args.variant, args.episodes)
        out = ROOT / 'runs/rl/baselines' / b
        out.mkdir(parents=True, exist_ok=True)
        (out / f'situations_{args.variant}.json').write_text(json.dumps(res, indent=2), encoding='utf-8')
        show(f'baseline {b} ({args.variant})', res)


if __name__ == '__main__':
    main()
