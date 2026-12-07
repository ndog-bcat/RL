"""Double DQN (replay buffer, target network, epsilon-greedy) for the 13-PWM cat-toy environment.

    python -m rl.dqn --seed 0 --total-steps 1000000 --tag base
"""
import argparse
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rl.common import (ROOT, RunLogger, RunningMeanStd, action_masks, final_action_mask, finished_episodes, make_vec_env,
                       masked_logits, mlp, parse_mix, set_seed)


@dataclass
class DQNConfig:
    seed: int = 0
    total_steps: int = 1_000_000   # agent decisions summed over all envs
    n_envs: int = 8
    buffer_size: int = 300_000
    batch: int = 256
    lr: float = 1e-4
    gamma: float = 0.99
    learning_starts: int = 20_000
    updates_per_step: int = 2      # gradient steps per vector step (= 0.25 per transition with 8 envs)
    target_period: int = 1_000     # gradient steps between hard target updates
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_fraction: float = 0.2      # fraction of training over which epsilon decays
    hidden: tuple = (256, 256)
    reward_variant: str = 'A'
    episode_mix: str = ''          # 'chase,idle,continuous' probabilities; '' = 60 s only
    action_repeat: int = 2         # toy steps (1/15 s) per decision
    tag: str = 'base'


class Replay:
    """Stores raw observations; they are normalised with the current statistics when sampled."""

    def __init__(self, size, obs_dim, n_actions):
        self.next_mask = np.ones((size, n_actions), bool)  # legal actions in the next state (target argmax)
        self.obs = np.zeros((size, obs_dim), np.float32)
        self.next_obs = np.zeros((size, obs_dim), np.float32)
        self.act = np.zeros(size, np.int64)
        self.rew = np.zeros(size, np.float32)
        self.done = np.zeros(size, np.float32)
        self.size, self.ptr, self.full = size, 0, False

    def add(self, o, a, r, o2, d, m2):
        n = len(a)
        idx = (self.ptr + np.arange(n)) % self.size
        self.obs[idx], self.act[idx], self.rew[idx], self.next_obs[idx], self.done[idx] = o, a, r, o2, d
        self.next_mask[idx] = m2
        self.full |= self.ptr + n >= self.size
        self.ptr = (self.ptr + n) % self.size

    def sample(self, n, rng):
        idx = rng.integers(0, self.size if self.full else self.ptr, n)
        return self.obs[idx], self.act[idx], self.rew[idx], self.next_obs[idx], self.done[idx], self.next_mask[idx]


def train(cfg: DQNConfig):
    set_seed(cfg.seed)
    torch.set_num_threads(4)
    rng = np.random.default_rng(cfg.seed)
    out = ROOT / 'runs/rl/dqn' / cfg.tag / f'seed{cfg.seed}'
    log = RunLogger(out, dict(algo='dqn', **asdict(cfg)))
    envs = make_vec_env(cfg.n_envs, reward_variant=cfg.reward_variant, action_repeat=cfg.action_repeat,
                        episode_mix=parse_mix(cfg.episode_mix))
    obs_dim, n_act = envs.single_observation_space.shape[0], envs.single_action_space.n
    q = mlp(obs_dim, n_act, cfg.hidden, activation=nn.ReLU)
    q_target = mlp(obs_dim, n_act, cfg.hidden, activation=nn.ReLU)
    q_target.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=cfg.lr)
    rms = RunningMeanStd(obs_dim)
    buf = Replay(cfg.buffer_size, obs_dim, n_act)

    N = cfg.n_envs
    obs, info = envs.reset(seed=cfg.seed)
    mask = action_masks(info, N, n_act)
    ep_ret = np.zeros(N)
    step, grad_steps, t0, loss = 0, 0, time.time(), torch.tensor(0.)
    decay_steps = cfg.eps_fraction * cfg.total_steps
    while step < cfg.total_steps:
        eps = max(cfg.eps_end, cfg.eps_start - (cfg.eps_start - cfg.eps_end) * step / decay_steps)
        rms.update(obs)
        with torch.no_grad():
            greedy = masked_logits(q(torch.from_numpy(rms.normalize(obs))), torch.from_numpy(mask)).argmax(1).numpy()
        explore = rng.random(N) < eps
        rand = np.array([rng.choice(np.flatnonzero(m)) for m in mask])  # uniform over legal actions
        act = np.where(explore, rand, greedy)
        next_obs, rew, term, trunc, info = envs.step(act)
        next_mask = action_masks(info, N, n_act)
        real_next_mask = next_mask.copy()
        step += N
        ep_ret += rew
        # On a time-limit ending the stored next state is the true last state and
        # done = terminated only, so the target still bootstraps through truncation.
        real_next = next_obs.copy()
        for i, final_obs, stats in finished_episodes(info):
            real_next[i] = final_obs
            real_next_mask[i] = final_action_mask(info, i, n_act)
            log.episode(step, ep_ret[i], stats)
            ep_ret[i] = 0.
        buf.add(obs, act, rew, real_next, term.astype(np.float32), real_next_mask)
        obs, mask = next_obs, next_mask

        if step >= cfg.learning_starts:
            for _ in range(cfg.updates_per_step):
                o, a, r, o2, d, m2 = buf.sample(cfg.batch, rng)
                o, o2 = torch.from_numpy(rms.normalize(o)), torch.from_numpy(rms.normalize(o2))
                a, r, d = torch.from_numpy(a), torch.from_numpy(r), torch.from_numpy(d)
                with torch.no_grad():
                    # Double DQN: online net picks the action, target net evaluates it.
                    a2 = masked_logits(q(o2), torch.from_numpy(m2)).argmax(1, keepdim=True)
                    target = r + cfg.gamma * (1 - d) * q_target(o2).gather(1, a2).squeeze(1)
                pred = q(o).gather(1, a[:, None]).squeeze(1)
                loss = F.smooth_l1_loss(pred, target)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(q.parameters(), 10.)
                opt.step()
                grad_steps += 1
                if grad_steps % cfg.target_period == 0:
                    q_target.load_state_dict(q.state_dict())
            if grad_steps % 200 == 0:
                log.scalars(step, **{'loss/td': loss.item(), 'explore/epsilon': eps,
                                     'perf/steps_per_s': step / (time.time() - t0)})
        if step % (N * 2500) == 0 or step >= cfg.total_steps:
            print(f'[dqn seed{cfg.seed}] {step:>8d} steps  {step / (time.time() - t0):6.0f} sps  eps {eps:.3f}', flush=True)
            torch.save(dict(algo='dqn', state_dict=q.state_dict(), obs_rms=rms.state_dict(), config=asdict(cfg),
                            obs_dim=obs_dim, n_actions=n_act), out / 'model.pt')
    envs.close()
    log.close()
    return out


def load_policy(path):
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    q = mlp(ckpt['obs_dim'], ckpt['n_actions'], tuple(ckpt['config']['hidden']), activation=nn.ReLU)
    q.load_state_dict(ckpt['state_dict'])
    q.eval()
    rms = RunningMeanStd.from_dict(ckpt['obs_rms'])

    def act(obs, mask=None):
        with torch.no_grad():
            m = None if mask is None else torch.as_tensor(np.asarray(mask, bool))[None]
            return int(masked_logits(q(torch.from_numpy(rms.normalize(obs[None]))), m)[0].argmax())
    return act


def main():
    ap = argparse.ArgumentParser()
    for k, v in asdict(DQNConfig()).items():
        name = '--' + k.replace('_', '-')
        if isinstance(v, tuple):
            ap.add_argument(name, type=int, nargs='+', default=list(v))
        else:
            ap.add_argument(name, type=type(v), default=v)
    args = vars(ap.parse_args())
    args['hidden'] = tuple(args['hidden'])
    print('saved to', train(DQNConfig(**args)))


if __name__ == '__main__':
    main()
