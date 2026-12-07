"""Shared pieces for the hand-written PPO / DQN trainers."""
import csv
import json
import random
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
EPISODE_KEYS = ('catches_per_min', 'contact_frac', 'mean_abs_pwm', 'fast_frac', 'reversals_per_min', 'cat_engaged_frac',
                'r_caught', 'r_speed', 'r_reversal', 'r_stop', 'r_relative',
                'fast210_frac', 'locked_frac', 'max_budget', 'overrides_per_min', 'episode_mode', 'r_budget',
                'rest_frac', 'rest_fast_frac', 'rest_reversals_per_min', 'rest_near_frac', 'threat_frac',
                'need_frac', 'still_noneed_frac', 'noneed_dist_per_min', 'move_need_frac')


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_env(**env_kwargs):
    def thunk():
        from rl.cat_toy_env import CatToyEnv  # imported in the worker process
        return CatToyEnv(**env_kwargs)
    return thunk


def make_vec_env(n_envs, **env_kwargs):
    """Async workers; SAME_STEP autoreset puts the true last observation in info['final_obs']."""
    fns = [make_env(**env_kwargs) for _ in range(n_envs)]
    return gym.vector.AsyncVectorEnv(fns, autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)


def finished_episodes(infos):
    """Yield (env_index, final_obs, episode_stats) for every env that just ended."""
    if 'final_obs' not in infos:
        return
    mask = infos['_final_obs']
    for i in np.flatnonzero(mask):
        stats = infos['final_info']['episode_stats']
        yield i, infos['final_obs'][i], {k: float(stats[k][i]) for k in EPISODE_KEYS}


def action_masks(infos, n_envs, n_actions):
    """(n_envs, n_actions) bool masks from a vector-env info dict (all allowed if absent).

    With SAME_STEP autoreset the top-level mask of a finished env is its reset mask.
    """
    m = infos.get('action_mask')
    if m is None:
        return np.ones((n_envs, n_actions), bool)
    m = np.asarray(m, bool).reshape(n_envs, n_actions).copy()
    m[~m.any(1)] = True  # never leave an env without a legal action
    return m


def final_action_mask(infos, i, n_actions):
    """Mask of the true last state of env i (for bootstrapping through truncation)."""
    fin = infos.get('final_info', {})
    if 'action_mask' not in fin:
        return np.ones(n_actions, bool)
    m = np.asarray(fin['action_mask'][i], bool)
    return m if m.any() else np.ones(n_actions, bool)


def parse_mix(text):
    """'0.5,0.2,0.2,0.1' -> (chase, idle, continuous[, empty]) tuple; '' -> None (continuous only)."""
    return tuple(float(x) for x in text.split(',')) if text else None


def masked_logits(logits, mask):
    return logits if mask is None else logits.masked_fill(~mask, -1e9)


class RunningMeanStd:
    """Running observation statistics (parallel-variance update)."""

    def __init__(self, shape, clip=10.):
        self.mean = np.zeros(shape, np.float64)
        self.var = np.ones(shape, np.float64)
        self.count = 1e-4
        self.clip = clip

    def update(self, x):
        x = np.asarray(x, np.float64).reshape(-1, self.mean.shape[0])
        b_mean, b_var, b_count = x.mean(0), x.var(0), x.shape[0]
        delta, total = b_mean - self.mean, self.count + b_count
        self.mean = self.mean + delta * b_count / total
        m2 = self.var * self.count + b_var * b_count + delta ** 2 * self.count * b_count / total
        self.var, self.count = m2 / total, total

    def normalize(self, x):
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -self.clip, self.clip).astype(np.float32)

    def state_dict(self):
        return dict(mean=self.mean.tolist(), var=self.var.tolist(), count=self.count, clip=self.clip)

    @classmethod
    def from_dict(cls, d):
        rms = cls(len(d['mean']), d['clip'])
        rms.mean, rms.var, rms.count = np.array(d['mean']), np.array(d['var']), d['count']
        return rms


def mlp(in_dim, out_dim, hidden, activation=nn.Tanh, out_gain=1.):
    layers, last = [], in_dim
    for h in hidden:
        lin = nn.Linear(last, h)
        nn.init.orthogonal_(lin.weight, np.sqrt(2))
        nn.init.zeros_(lin.bias)
        layers += [lin, activation()]
        last = h
    out = nn.Linear(last, out_dim)
    nn.init.orthogonal_(out.weight, out_gain)
    nn.init.zeros_(out.bias)
    return nn.Sequential(*layers, out)


class RunLogger:
    """episodes.csv (one row per finished training episode) + TensorBoard scalars."""

    def __init__(self, out_dir, config):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / 'config.json').write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding='utf-8')
        self.f = (self.dir / 'episodes.csv').open('w', newline='', encoding='utf-8')
        self.csv = csv.writer(self.f)
        self.csv.writerow(['step', 'return', *EPISODE_KEYS])
        from torch.utils.tensorboard import SummaryWriter
        self.tb = SummaryWriter(str(self.dir / 'tb'))

    def episode(self, step, ret, stats):
        self.csv.writerow([step, round(ret, 4), *(round(stats[k], 4) for k in EPISODE_KEYS)])
        self.tb.add_scalar('episode/return', ret, step)
        for k in ('catches_per_min', 'mean_abs_pwm', 'reversals_per_min'):
            self.tb.add_scalar(f'episode/{k}', stats[k], step)

    def scalars(self, step, **values):
        for k, v in values.items():
            self.tb.add_scalar(k, v, step)

    def close(self):
        self.f.close()
        self.tb.close()
