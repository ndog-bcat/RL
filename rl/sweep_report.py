"""Hyperparameter comparison figures + table (one factor at a time around `main`).

    python -m rl.sweep_report --out runs/rl/report_sweep

Left panels : training-episode return vs simulated time (so decision-period runs
              with different decision counts are comparable), mean over seeds,
              band = 95% t-interval.
Right panels: final greedy evaluation (30 fixed episodes per seed), dot = mean
              over seeds, whisker = 95% t-interval over seeds.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from rl.common import ROOT
from rl.report import GRID, INK, INK2, style, t_ci

SLOTS = ('#257de0', '#f47230', '#00b894')  # categorical slots 1-3, fixed order (validated, light surface)
GROUPS = [
    ('PPO: discount γ', 'ppo', [('gamma0.95', 'γ = 0.95'), ('main', 'γ = 0.99 (base)'), ('gamma0.995', 'γ = 0.995')]),
    ('PPO: entropy coefficient', 'ppo', [('ent0', 'ent = 0'), ('main', 'ent = 0.01 (base)'), ('ent0.05', 'ent = 0.05')]),
    ('PPO: decision period', 'ppo', [('ar1', '1/15 s'), ('main', '2/15 s (base)'), ('ar4', '4/15 s')]),
    ('DQN', 'dqn', [('lr3e-4', 'lr = 3e-4'), ('main', 'base (lr 1e-4, target 1000)'), ('target250', 'target = 250')]),
]
METRICS = [('ret', 'Return'), ('catches_per_min', 'Catches/min'), ('mean_abs_pwm', '|PWM|'),
           ('reversals_per_min', 'Reversals/min'), ('contact_frac', 'Contact frac')]


def runs(algo, tag):
    return sorted(p for p in (ROOT / 'runs/rl' / algo / tag).glob('seed*') if (p / 'eval.json').exists())


def curve(run, bin_hours):
    repeat = json.loads((run / 'config.json').read_text(encoding='utf-8')).get('action_repeat', 2)
    hours, ret = [], []
    with (run / 'episodes.csv').open(encoding='utf-8') as f:
        for row in csv.DictReader(f):
            hours.append(int(row['step']) * repeat / 15 / 3600)
            ret.append(float(row['return']))
    hours, ret = np.array(hours), np.array(ret)
    bins = (hours // bin_hours).astype(int)
    return {int(b): ret[bins == b].mean() for b in np.unique(bins)}, float(ret.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=ROOT / 'runs/rl/report_sweep')
    ap.add_argument('--bin-hours', type=float, default=2.)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(GROUPS), 2, figsize=(12, 3.4 * len(GROUPS)), dpi=150,
                             gridspec_kw=dict(width_ratios=[1.6, 1]))
    table = ['| Group | Setting | Seeds | ' + ' | '.join(m[1] for m in METRICS) + ' | Mean training return |',
             '|---' * (len(METRICS) + 4) + '|']
    for row_axes, (title, algo, variants) in zip(axes, GROUPS):
        ax_c, ax_e = row_axes
        labels, means, cis = [], [], []
        for (tag, label), color in zip(variants, SLOTS):
            rs = runs(algo, tag)
            if not rs:
                continue
            curves = [curve(r, args.bin_hours) for r in rs]
            common = sorted(set.intersection(*(set(c[0]) for c in curves)))
            st = np.array([t_ci([c[0][b] for c in curves]) for b in common])
            x = (np.array(common) + .5) * args.bin_hours
            ax_c.fill_between(x, st[:, 0] - st[:, 1], st[:, 0] + st[:, 1], color=color, alpha=.16, linewidth=0)
            ax_c.plot(x, st[:, 0], color=color, linewidth=2, label=label)
            evals = [json.loads((r / 'eval.json').read_text())['summary'] for r in rs]
            m = {k: t_ci([e[k]['mean'] for e in evals]) for k, _ in METRICS}
            auc = t_ci([c[1] for c in curves])
            table.append(f'| {title} | {label} | {len(rs)} | ' + ' | '.join(f'{m[k][0]:.2f} ± {m[k][1]:.2f}' for k, _ in METRICS)
                         + f' | {auc[0]:.2f} ± {auc[1]:.2f} |')
            labels.append(label)
            means.append(m['ret'][0])
            cis.append(m['ret'][1])
            ax_e.errorbar([m['ret'][0]], [len(labels) - 1], xerr=[[m['ret'][1]], [m['ret'][1]]], fmt='o', color=color,
                          markersize=8, capsize=4, linewidth=2)
            ax_e.annotate(f'{m["ret"][0]:.1f}', (m['ret'][0], len(labels) - 1), xytext=(0, 9), textcoords='offset points',
                          ha='center', color=INK, fontsize=8)
        style(ax_c, title, '')
        ax_c.set_xlabel('Simulated time (hours)', color=INK2)
        ax_c.set_ylabel('Training episode return', color=INK2)
        ax_c.legend(frameon=False, loc='lower right', fontsize=8, labelcolor=INK)
        style(ax_e, 'Final evaluation return (95% CI over seeds)', '')
        ax_e.set_yticks(range(len(labels)), labels, fontsize=8)
        ax_e.set_ylim(-.6, len(labels) - .4)
        ax_e.invert_yaxis()
        ax_e.set_xlabel('Evaluation return (higher is better)', color=INK2)
        ax_e.grid(axis='x', color=GRID, linewidth=.8)
        ax_e.grid(axis='y', visible=False)
    fig.tight_layout()
    fig.savefig(args.out / 'sweep.png', facecolor='white')
    note = ('\nEach value: mean ± 95% t-interval over seeds; per seed, the 30-episode greedy evaluation mean. '
            '"Mean training return" averages all training episodes (higher = faster/better learning, an area-under-curve proxy).\n')
    (args.out / 'sweep_table.md').write_text('\n'.join(table) + '\n' + note, encoding='utf-8')
    print('\n'.join(table) + note)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
