"""PPO (clipped surrogate, GAE) for the discrete 13-PWM cat-toy environment.

    python -m rl.ppo --seed 0 --total-steps 1000000 --tag base
"""
import argparse
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from rl.common import (ROOT, RunLogger, RunningMeanStd, action_masks, finished_episodes, make_vec_env, masked_logits,
                       mlp, parse_mix, set_seed)


@dataclass
class PPOConfig:
    seed: int = 0
    total_steps: int = 1_000_000   # agent decisions summed over all envs
    n_envs: int = 8
    n_steps: int = 256             # rollout length per env
    epochs: int = 10
    minibatch: int = 512
    lr: float = 3e-4
    anneal_lr: bool = True
    gamma: float = 0.99            # decision = 0.133 s -> ~13 s horizon
    gae_lambda: float = 0.95
    clip: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden: tuple = (128, 128)
    reward_variant: str = 'A'
    episode_mix: str = ''          # 'chase,idle,continuous' probabilities, e.g. '0.5,0.3,0.2'; '' = 60 s only
    action_repeat: int = 2         # toy steps (1/15 s) per decision
    tag: str = 'base'


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden):
        super().__init__()
        self.pi = mlp(obs_dim, n_actions, hidden, out_gain=0.01)
        self.v = mlp(obs_dim, 1, hidden, out_gain=1.)

    def dist(self, obs, mask=None):
        # Masked actions get ~zero probability; the same mask is reused in the update.
        return Categorical(logits=masked_logits(self.pi(obs), mask))

    def value(self, obs):
        return self.v(obs).squeeze(-1)


def train(cfg: PPOConfig):
    set_seed(cfg.seed)
    torch.set_num_threads(4)
    out = ROOT / 'runs/rl/ppo' / cfg.tag / f'seed{cfg.seed}'
    log = RunLogger(out, dict(algo='ppo', **asdict(cfg)))
    envs = make_vec_env(cfg.n_envs, reward_variant=cfg.reward_variant, action_repeat=cfg.action_repeat,
                        episode_mix=parse_mix(cfg.episode_mix))
    obs_dim, n_act = envs.single_observation_space.shape[0], envs.single_action_space.n
    net = ActorCritic(obs_dim, n_act, cfg.hidden)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, eps=1e-5)
    rms = RunningMeanStd(obs_dim)

    N, T = cfg.n_envs, cfg.n_steps
    buf_obs = np.zeros((T, N, obs_dim), np.float32)
    buf_act = np.zeros((T, N), np.int64)
    buf_logp = np.zeros((T, N), np.float32)
    buf_rew = np.zeros((T, N), np.float32)
    buf_done = np.zeros((T, N), np.float32)
    buf_val = np.zeros((T, N), np.float32)
    buf_mask = np.ones((T, N, n_act), bool)

    obs, info = envs.reset(seed=cfg.seed)
    mask = action_masks(info, N, n_act)
    ep_ret = np.zeros(N)
    n_updates = cfg.total_steps // (N * T)
    step, t0 = 0, time.time()
    for update in range(n_updates):
        if cfg.anneal_lr:
            opt.param_groups[0]['lr'] = cfg.lr * (1 - update / n_updates)
        # ---------------------------------------------------------- rollout
        for t in range(T):
            rms.update(obs)
            o = rms.normalize(obs)
            with torch.no_grad():
                ot = torch.from_numpy(o)
                d = net.dist(ot, torch.from_numpy(mask))
                a = d.sample()
                buf_logp[t], buf_val[t] = d.log_prob(a).numpy(), net.value(ot).numpy()
            buf_obs[t], buf_act[t], buf_mask[t] = o, a.numpy(), mask
            obs, rew, term, trunc, info = envs.step(a.numpy())
            mask = action_masks(info, N, n_act)
            step += N
            ep_ret += rew
            rew = rew.astype(np.float32)
            # Time-limit truncation is not a real ending: bootstrap from the true last state.
            for i, final_obs, stats in finished_episodes(info):
                if trunc[i] and not term[i]:
                    with torch.no_grad():
                        rew[i] += cfg.gamma * net.value(torch.from_numpy(rms.normalize(final_obs[None])))[0].item()
                log.episode(step, ep_ret[i], stats)
                ep_ret[i] = 0.
            buf_rew[t], buf_done[t] = rew, (term | trunc)
        # -------------------------------------------------------------- GAE
        with torch.no_grad():
            next_val = net.value(torch.from_numpy(rms.normalize(obs))).numpy()
        adv = np.zeros((T, N), np.float32)
        last = np.zeros(N, np.float32)
        for t in reversed(range(T)):
            nv = next_val if t == T - 1 else buf_val[t + 1]
            nonterminal = 1. - buf_done[t]
            delta = buf_rew[t] + cfg.gamma * nv * nonterminal - buf_val[t]
            last = delta + cfg.gamma * cfg.gae_lambda * nonterminal * last
            adv[t] = last
        ret = adv + buf_val
        # ----------------------------------------------------------- update
        b_obs = torch.from_numpy(buf_obs.reshape(-1, obs_dim))
        b_act = torch.from_numpy(buf_act.reshape(-1))
        b_mask = torch.from_numpy(buf_mask.reshape(-1, n_act))
        b_logp = torch.from_numpy(buf_logp.reshape(-1))
        b_adv = torch.from_numpy(adv.reshape(-1))
        b_ret = torch.from_numpy(ret.reshape(-1))
        idx = np.arange(N * T)
        clip_fracs = []
        for _ in range(cfg.epochs):
            np.random.shuffle(idx)
            for s in range(0, N * T, cfg.minibatch):
                mb = torch.from_numpy(idx[s:s + cfg.minibatch])
                d = net.dist(b_obs[mb], b_mask[mb])
                logp = d.log_prob(b_act[mb])
                ratio = torch.exp(logp - b_logp[mb])
                a_mb = b_adv[mb]
                a_mb = (a_mb - a_mb.mean()) / (a_mb.std() + 1e-8)
                pg_loss = -torch.min(ratio * a_mb, torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * a_mb).mean()
                v_loss = 0.5 * ((net.value(b_obs[mb]) - b_ret[mb]) ** 2).mean()
                entropy = d.entropy().mean()
                loss = pg_loss + cfg.vf_coef * v_loss - cfg.ent_coef * entropy
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
                opt.step()
                clip_fracs.append(((ratio - 1).abs() > cfg.clip).float().mean().item())
        log.scalars(step, **{'loss/policy': pg_loss.item(), 'loss/value': v_loss.item(), 'loss/entropy': entropy.item(),
                             'loss/clip_frac': float(np.mean(clip_fracs)), 'perf/steps_per_s': step / (time.time() - t0)})
        if update % 10 == 0 or update == n_updates - 1:
            print(f'[ppo seed{cfg.seed}] {step:>8d} steps  {step / (time.time() - t0):6.0f} sps  '
                  f'entropy {entropy.item():.3f}', flush=True)
            torch.save(dict(algo='ppo', state_dict=net.state_dict(), obs_rms=rms.state_dict(), config=asdict(cfg),
                            obs_dim=obs_dim, n_actions=n_act), out / 'model.pt')
    envs.close()
    log.close()
    return out


def load_policy(path):
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    net = ActorCritic(ckpt['obs_dim'], ckpt['n_actions'], tuple(ckpt['config']['hidden']))
    net.load_state_dict(ckpt['state_dict'])
    net.eval()
    rms = RunningMeanStd.from_dict(ckpt['obs_rms'])

    def act(obs, mask=None):
        with torch.no_grad():
            m = None if mask is None else torch.as_tensor(np.asarray(mask, bool))[None]
            return int(masked_logits(net.pi(torch.from_numpy(rms.normalize(obs[None]))), m)[0].argmax())
    return act


def load_policy_dist(path):
    """The policy's full action distribution (masked softmax), for logging behaviour probabilities.

    load_policy() acts greedily; this returns probs(obs, mask) -> float32 array over the actions, so a
    later off-policy update (importance sampling) can use pi_old(a|s) of the logged transitions.
    """
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    net = ActorCritic(ckpt['obs_dim'], ckpt['n_actions'], tuple(ckpt['config']['hidden']))
    net.load_state_dict(ckpt['state_dict'])
    net.eval()
    rms = RunningMeanStd.from_dict(ckpt['obs_rms'])

    def probs(obs, mask=None):
        with torch.no_grad():
            m = None if mask is None else torch.as_tensor(np.asarray(mask, bool))[None]
            logits = masked_logits(net.pi(torch.from_numpy(rms.normalize(np.asarray(obs, np.float32)[None]))), m)
            return torch.softmax(logits, -1)[0].numpy().astype(np.float32)
    return probs


def main():
    ap = argparse.ArgumentParser()
    for k, v in asdict(PPOConfig()).items():
        name = '--' + k.replace('_', '-')
        if isinstance(v, bool):
            ap.add_argument(name, type=lambda s: s.lower() in ('1', 'true', 'yes'), default=v)
        elif isinstance(v, tuple):
            ap.add_argument(name, type=int, nargs='+', default=list(v))
        else:
            ap.add_argument(name, type=type(v), default=v)
    args = vars(ap.parse_args())
    args['hidden'] = tuple(args['hidden'])
    print('saved to', train(PPOConfig(**args)))


if __name__ == '__main__':
    main()
