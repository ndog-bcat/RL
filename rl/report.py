"""Learning curves + evaluation table for the report (PNG + Markdown).

    python -m rl.report --tag main --out runs/rl/report_main

Curves: training-episode metrics binned by steps; line = mean over seeds,
band = 95% t-interval over seeds. Baselines (dashed) come from evaluate.py.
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

ALGOS = {'ppo': ('PPO', '#257de0'), 'dqn': ('DQN', '#f47230')}   # categorical slots 1, 2 (fixed order)
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
BASELINES = {'random': 'Random PWM', '255': 'Constant 255', 'stop': 'Stop'}
T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23}


def t_ci(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(x.mean()), 0.
    return float(x.mean()), T95.get(len(x) - 1, 1.96) * x.std(ddof=1) / np.sqrt(len(x))


def load_curve(run, key, bin_steps):
    steps, vals = [], []
    with (run / 'episodes.csv').open(encoding='utf-8') as f:
        for row in csv.DictReader(f):
            steps.append(int(row['step']))
            vals.append(float(row[key]))
    steps, vals = np.array(steps), np.array(vals)
    bins = (steps // bin_steps).astype(int)
    xs = np.unique(bins)
    return {int(b): vals[bins == b].mean() for b in xs}


def label_baselines(ax, refs):
    """One label per dashed line; lines closer than 4% of the axis share a label."""
    lo, hi = ax.get_ylim()
    merged = []
    for y, name in sorted(refs):
        if merged and abs(y - merged[-1][0]) < .04 * (hi - lo):
            merged[-1][1] += ' / ' + name
        else:
            merged.append([y, name])
    for y, name in merged:
        ax.text(.01, y, name, transform=ax.get_yaxis_transform(), va='bottom', color=INK2, fontsize=8)


def dodge_end_labels(ax, min_gap=.05):
    """Push apart right-end series labels that would overlap."""
    texts = sorted((t for t in ax.texts if getattr(t, 'xyann', None) is not None), key=lambda t: t.xy[1])
    lo, hi = ax.get_ylim()
    for a, b in zip(texts, texts[1:]):
        gap = (b.xy[1] - a.xy[1]) / (hi - lo)
        if gap < min_gap:
            a.xyann = (6, -6)
            b.xyann = (6, 6)


def style(ax, title, ylabel):
    ax.set_title(title, loc='left', color=INK, fontsize=11)
    ax.set_ylabel(ylabel, color=INK2)
    ax.set_xlabel('Training decisions (millions)', color=INK2)
    ax.grid(axis='y', color=GRID, linewidth=.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='main')
    ap.add_argument('--bin-steps', type=int, default=50_000)
    ap.add_argument('--out', type=Path, default=None)
    args = ap.parse_args()
    out = args.out or ROOT / f'runs/rl/report_{args.tag}'
    out.mkdir(parents=True, exist_ok=True)
    base = {b: json.loads((ROOT / 'runs/rl/baselines' / b / 'eval.json').read_text())['summary']
            for b in BASELINES if (ROOT / 'runs/rl/baselines' / b / 'eval.json').exists()}

    panels = [('return', 'Episode return (higher is better)', 'ret'),
              ('catches_per_min', 'Catches per minute (lower is better)', 'catches_per_min'),
              ('mean_abs_pwm', 'Mean |PWM| (motor load)', 'mean_abs_pwm'),
              ('reversals_per_min', 'Direction reversals per minute', 'reversals_per_min')]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), dpi=150)
    for ax, (key, title, bkey) in zip(axes.flat, panels):
        for algo, (label, color) in ALGOS.items():
            runs = sorted((ROOT / 'runs/rl' / algo / args.tag).glob('seed*'))
            curves = [load_curve(r, key, args.bin_steps) for r in runs if (r / 'episodes.csv').exists()]
            if not curves:
                continue
            common = sorted(set.intersection(*(set(c) for c in curves)))
            stats = np.array([t_ci([c[b] for c in curves]) for b in common])
            x = (np.array(common) + .5) * args.bin_steps / 1e6
            ax.fill_between(x, stats[:, 0] - stats[:, 1], stats[:, 0] + stats[:, 1], color=color, alpha=.18, linewidth=0)
            ax.plot(x, stats[:, 0], color=color, linewidth=2, label=f'{label} (n={len(curves)} seeds)')
            ax.annotate(label, (x[-1], stats[-1, 0]), xytext=(6, 0), textcoords='offset points',
                        va='center', color=INK, fontsize=9)
        refs = []
        for b, name in BASELINES.items():
            if b in base and not (key == 'return' and b == 'stop'):
                y = base[b][bkey]['mean']
                ax.axhline(y, color=INK2, linewidth=1.2, linestyle=(0, (4, 3)))
                refs.append([y, name])
        label_baselines(ax, refs)
        dodge_end_labels(ax)
        style(ax, title, '')
    axes.flat[0].legend(frameon=False, loc='lower right', fontsize=9, labelcolor=INK)
    fig.suptitle('Training curves: mean over seeds, band = 95% t-interval; dashed = baseline policy (eval)',
                 x=.01, ha='left', color=INK2, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / 'learning_curves.png', facecolor='white')

    # ---------------------------------------------------------- eval table
    rows = []
    for algo, (label, _) in ALGOS.items():
        evals = [json.loads(p.read_text())['summary'] for p in sorted((ROOT / 'runs/rl' / algo / args.tag).glob('seed*/eval.json'))]
        if evals:
            rows.append((f'{label} ({len(evals)} seeds)', {k: t_ci([e[k]['mean'] for e in evals]) for k in evals[0]}))
    for b, name in BASELINES.items():
        if b in base:
            rows.append((name, {k: (v['mean'], v['ci95']) for k, v in base[b].items()}))
    cols = [('ret', 'Return'), ('catches_per_min', 'Catches/min'), ('contact_frac', 'Contact frac'),
            ('mean_abs_pwm', '|PWM|'), ('reversals_per_min', 'Reversals/min'), ('cat_engaged_frac', 'Cat engaged')]
    lines = ['| Policy | ' + ' | '.join(c[1] for c in cols) + ' |', '|---' * (len(cols) + 1) + '|']
    for name, s in rows:
        lines.append(f'| {name} | ' + ' | '.join(f'{s[k][0]:.2f} ± {s[k][1]:.2f}' for k, _ in cols) + ' |')
    note = ('\nAlgorithms: mean ± 95% t-interval over seeds of each seed\'s 30-episode eval mean. '
            'Baselines: mean ± 95% interval over 30 eval episodes.\n')
    (out / 'eval_table.md').write_text('\n'.join(lines) + '\n' + note, encoding='utf-8')
    print('\n'.join(lines) + note)
    print('wrote', out)


if __name__ == '__main__':
    main()
