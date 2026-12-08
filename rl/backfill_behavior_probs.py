"""Add behaviour-policy probabilities to rig runs recorded before real_runner logged them.

For later off-policy PPO (importance sampling) the update needs pi_old(a|s) of every logged transition.
The rig policy acted greedily, so the probability of the logged action under the behaviour policy is 1
(deterministic), but the policy's full distribution at the decision can be recomputed from the run's
model.pt and the logged observations.

Limitation: older runs did not log the action mask (CommandGuard state), so the distribution here is
the UNMASKED softmax and mask_known=0. Runs recorded after the change store the exact masked
distribution in transitions.npz directly and need no backfill.

Writes transitions_offpolicy.npz next to transitions.npz (the original file is left untouched), with the
same keys real_runner now writes: pi_probs, mask, behavior_prob, control, override, sample_actions,
plus mask_known.

usage: python -m rl.backfill_behavior_probs runs/rl/real/20261208_*
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

CONTROL_CODE = {'policy': 0, 'routine': 1, 'opener': 2, 'wait': 3}


def backfill(run_dir):
    run_dir = Path(run_dir)
    tr = run_dir / 'transitions.npz'
    if not tr.exists():
        return f'{run_dir.name}: no transitions.npz'
    z = dict(np.load(tr))
    n = len(z['act'])
    if n == 0:
        return f'{run_dir.name}: empty'
    if 'pi_probs' in z:
        return f'{run_dir.name}: already has pi_probs'
    cfg = json.loads((run_dir / 'config.json').read_text(encoding='utf-8'))
    policy_dir = Path(cfg['run'])
    algo = json.loads((policy_dir / 'config.json').read_text(encoding='utf-8')).get('algo')
    rows = list(csv.DictReader(open(run_dir / 'decisions.csv', encoding='utf-8')))[:n]
    assert all(int(r['action']) == a for r, a in zip(rows, z['act'])), 'decisions.csv / transitions.npz out of step'
    control = np.array([CONTROL_CODE[r['control']] for r in rows], np.int8)
    override = np.array([int(r['masked_override']) for r in rows], np.int8)
    if algo == 'ppo':
        from rl.ppo import load_policy_dist
        dist = load_policy_dist(policy_dir / 'model.pt')
        pi = np.stack([dist(o) for o in z['obs']]).astype(np.float32)
    else:
        pi = np.full((n, 0), np.nan, np.float32)
    n_act = pi.shape[1]
    np.savez_compressed(run_dir / 'transitions_offpolicy.npz', **z,
                        pi_probs=pi, mask=np.ones((n, n_act), bool), mask_known=np.array(False),
                        behavior_prob=np.ones(n, np.float32), control=control, override=override,
                        sample_actions=np.array(False))
    pol = control == 0
    agree = float((pi[pol].argmax(1) == z['act'][pol]).mean()) if pol.any() and n_act else float('nan')
    return (f'{run_dir.name}: {n} transitions, policy {pol.mean():.0%}, '
            f'unmasked argmax == logged action on policy steps {agree:.1%}')


if __name__ == '__main__':
    for d in sys.argv[1:]:
        print(backfill(d), flush=True)
