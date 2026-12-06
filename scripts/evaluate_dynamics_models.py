"""Score trained dynamics checkpoints on a held-out snapshot with the training-time metrics.

    python -m scripts.evaluate_dynamics_models --dataset datasets/dynamics/train_sets/validation_<session> \
        --models runs/dynamics/train/transition_context_v1/best_model.pt runs/dynamics/train/transition_context_v2/best_model.pt
"""
import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from dynamics.dataset import make_samples
from dynamics.preview_model import load_model
from dynamics.relative_coordinates import TRANSITION_REPRESENTATION, normalize_blocks
from dynamics.train_dynamics import evaluate_one_step, evaluate_rollout
from dynamics.transition_data import load_transition_session


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--models', type=Path, nargs='+', required=True)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    blocks = []
    for folder in sorted(p for p in args.dataset.iterdir() if (p/'tracks_actions.csv').is_file()):
        blocks += load_transition_session(folder)[0]
    sessions = sorted({b.session for b in blocks})
    blocks = [replace(b, representation=TRANSITION_REPRESENTATION) for b in normalize_blocks(blocks)]
    results = {}
    for path in args.models:
        model, checkpoint = load_model(path)
        if checkpoint.get('representation') != TRANSITION_REPRESENTATION:
            raise ValueError(f'{path}: expected {TRANSITION_REPRESENTATION}')
        overlap = set(sessions) & set(checkpoint['preprocessing']['train_sessions'])
        if overlap:
            raise ValueError(f'{path} was trained on {sorted(overlap)}; not a held-out evaluation')
        samples = make_samples(blocks, history=checkpoint['history'])
        one = evaluate_one_step(model, samples)
        five, _ = evaluate_rollout(model, samples, horizon=5, history=checkpoint['history'])
        ten, _ = evaluate_rollout(model, samples, horizon=10, history=checkpoint['history'])
        twenty, _ = evaluate_rollout(model, samples, horizon=20, history=checkpoint['history'])
        results[str(path)] = dict(transitions=len(samples.x), one_step=one, rollout_5=five, rollout_10=ten,
                                  rollout_20=twenty)
        print(f"{path.parent.name:28s} n={len(samples.x)} 1-step {one['pos_rmse_px']:.1f}px | "
              f"5 {five['mean_pos_rmse_px']:.1f}/{five['final_pos_rmse_px']:.1f} | "
              f"10 {ten['mean_pos_rmse_px']:.1f}/{ten['final_pos_rmse_px']:.1f} | "
              f"20 {twenty['mean_pos_rmse_px']:.1f}/{twenty['final_pos_rmse_px']:.1f} (mean/final px)")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dict(dataset=str(args.dataset), sessions=sessions, results=results), indent=2))


if __name__ == '__main__':
    main()
