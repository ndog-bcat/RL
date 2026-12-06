"""Gymnasium environment: escape cats (reo/oz) with the string-loop toy.

Toy  : learned dynamics model (transition_context_v3), stepped every 1/15 s.
Cats : video-tuned rule-based simulators, stepped every 1/30 s.
Agent: chooses one of 13 signed PWM commands every `action_repeat` toy steps.

Observations use only what the ceiling camera + detector can give on the real
rig: toy centre, cat bbox centres (per identity), plus the policy's own command
state. Cat internal state/strategy/gaze are never observed. Detector features
arrive 0 or 1 decisions late (random per episode, unknown real latency); the
policy's own command features are always current.

Reward (all penalties, per decision; rates are per second so they do not depend
on the decision period). Unit: one catch = 1; a minute at PWM 255 = 5 catches.
    - c_evt * new_catches - c_hold * contact_seconds        (P_caught, toy centre in cat bbox)
    - lambda_h * f(|PWM applied|) * dt                       (P_speed, exp in 180..255)
    - lambda_r * applied direction reversals                 (P_reversal, brownout risk)
    - min(c_hold, lambda_s * max(0, T_stop - T_allow)^2) * dt (P_stop)
    - variant B only: asymmetric |cat speed - toy speed|     (P_relative)
    - variant C ("dodge"): same terms as A with VARIANT_C weights - PWM 240/255 much dearer
      (steeper speed curve, 1 min at 255 = 15 catches), reversals 5x cheaper, so 255 is kept
      for escapes and quick direction changes replace circling the loop.
Episodes never terminate; they are truncated after `episode_seconds`.
"""
from collections import deque
from dataclasses import dataclass, replace
from math import radians
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from cat_sim.model import CatSimulator, ToyMotion
from cat_sim.video_profiles import video_config
from scripts.run_cat_toy_sim import ACTIONS, LOOP, LearnedToy

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / 'runs/dynamics/train/transition_context_v3/best_model.pt'
CAT_NAMES = ('reo', 'oz')
CENTER = np.array([1.95, 1.4])
_SEG = [(np.asarray(a), np.asarray(b)) for a, b in zip(LOOP, LOOP[1:] + LOOP[:1])]
_SEG_START = np.cumsum([0.] + [float(np.linalg.norm(b - a)) for a, b in _SEG])
PERIMETER = float(_SEG_START[-1])


def loop_progress(p):
    """Arc-length position (0..PERIMETER) of the closest point on the pivot loop."""
    best, s_best = 1e9, 0.
    for (a, b), s0 in zip(_SEG, _SEG_START):
        d = b - a
        u = float(np.clip((p - a) @ d / (d @ d), 0, 1))
        dist = float(np.linalg.norm(p - (a + u * d)))
        if dist < best:
            best, s_best = dist, s0 + u * float(np.linalg.norm(d))
    return s_best


@dataclass
class RewardWeights:
    # Unit: one catch = 1. A full minute at PWM 255 costs as much as 5 catches.
    catch_event: float = 1.0      # per new catch (1 s refractory, as in the baseline count)
    catch_hold: float = 1.0       # per second of body contact (stops "staying caught")
    speed: float = 5 / 60         # per second at PWM 255
    speed_k: float = 3.0
    reversal: float = 0.1         # per applied direction reversal (brownout risk)
    stop: float = 0.5             # per second, quadratic after T_allow
    stop_allow: float = 1.0       # seconds of free standing still
    stop_speed: float = 0.1       # plane units/s counted as "stopped"
    stop_radius: float = 0.15     # must leave this radius to reset the stop timer
    rel_slow: float = 0.2         # variant B: per second per unit speed, toy slower than cat
    rel_fast: float = 0.05        # variant B: toy faster than cat


VARIANT_C = dict(speed=15 / 60, speed_k=5.0, reversal=0.02)


def bbox_contains(xyxy, point, padding=0.):
    """Contact = toy centre inside the cat's axis-aligned bbox (+padding).

    Same rule the real rig can apply to ceiling-camera detector boxes, so the
    training reward and the real-world catch metric use one definition.
    """
    x1, y1, x2, y2 = xyxy
    return x1 - padding <= point[0] <= x2 + padding and y1 - padding <= point[1] <= y2 + padding


def speed_cost(pwm, k):
    """0 at PWM 0 and 180, 1 at 255, exponential in between."""
    if pwm == 0:
        return 0.
    x = min(1., max(0., (abs(pwm) - 180) / 75))
    return float((np.exp(k * x) - 1) / (np.exp(k) - 1))


class CatToyEnv(gym.Env):
    metadata = {'render_modes': []}
    OBS_DIM = 7 + 7 * len(CAT_NAMES) + 4

    def __init__(self, model_path=DEFAULT_MODEL, *, action_repeat=2, episode_seconds=60.,
                 reward_variant='A', weights=None, domain_randomization=True,
                 frame_stack=3, toy_dt=1 / 15, cats=None, torch_threads=1, latency_choices=(0, 1)):
        torch.set_num_threads(torch_threads)
        self.toy = LearnedToy(model_path)
        # Pivot occlusion removed: on the real rig cats still see the toy at a pivot.
        self.base_configs = {n: replace(video_config(n), occluders=None) for n in CAT_NAMES}
        self.action_repeat, self.toy_dt = int(action_repeat), float(toy_dt)
        self.decision_dt = self.action_repeat * self.toy_dt
        self.max_decisions = int(round(episode_seconds / self.decision_dt))
        self.variant = reward_variant.upper()
        self.w = weights or (RewardWeights(**VARIANT_C) if self.variant == 'C' else RewardWeights())
        self.dr = domain_randomization
        self.fixed_cats = cats
        self.frame_stack = frame_stack
        # Detection latency in decisions (0.133 s each); drawn per episode when randomising.
        self.latency_choices = tuple(int(x) for x in latency_choices)
        self.render_hook = None  # optional f(t, toy_pos, cat_states, pwm, catches) every 1/30 s
        self.action_space = gym.spaces.Discrete(len(ACTIONS))
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (self.OBS_DIM * frame_stack,), np.float32)

    # ------------------------------------------------------------------ reset
    def _cat_config(self, name, rng):
        cfg = self.base_configs[name]
        if not self.dr:
            return cfg
        s = rng.uniform(.6, 1.4)
        return replace(cfg, fov_half_angle=radians(rng.uniform(45, 75)),
                       track_duration_min=cfg.track_duration_min * s,
                       track_duration_max=cfg.track_duration_max * s,
                       track_lunge_rate=cfg.track_lunge_rate * rng.uniform(.6, 1.4))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        member = int(rng.integers(len(self.toy.members))) if self.dr else None
        self.toy.reset(int(rng.integers(len(self.toy.init_blocks))), member)
        if self.fixed_cats is not None:
            names = tuple(self.fixed_cats)
        else:
            names = (('reo',), ('oz',), ('reo', 'oz'))[rng.choice(3, p=[.25, .25, .5])]
        self.cats = {}
        for n in names:
            cfg = self._cat_config(n, rng)
            spots = cfg.observation_spots
            start = spots[int(rng.integers(len(spots)))]
            self.cats[n] = CatSimulator(cfg, seed=int(rng.integers(2**31)), position=start)
        self.pad = rng.uniform(.02, .08) if self.dr else .05
        self.cat_noise, self.toy_noise, self.drop_p = (.03, .01, .05) if self.dr else (0., 0., 0.)
        self.k = 0
        self.prev_req = 0
        self.last_catch = {n: -9. for n in names}
        self.stop_anchor, self.t_stop = None, 0.
        self.stats = dict(catches=0, contact_s=0., abs_pwm=0., fast_s=0., reversals=0, cat_engaged_s=0.,
                          **{f'r_{k}': 0. for k in ('caught', 'speed', 'reversal', 'stop', 'relative')})
        self.last_dir = 0
        p, v = self.toy.plane_state()
        self.toy_obs = np.asarray(p, float)
        self.toy_obs_v = np.zeros(2)
        self.toy_visible = True
        self.cat_obs = {n: None for n in CAT_NAMES}
        self.cat_obs_v = {n: np.zeros(2) for n in CAT_NAMES}
        self.cat_seen = {n: False for n in CAT_NAMES}
        self.contact_now = False
        self.latency = int(rng.choice(self.latency_choices)) if self.dr else 0
        self._observe(first=True)
        det, own = self._split(self._frame())
        self.det_hist = deque([det] * (self.frame_stack + self.latency), maxlen=self.frame_stack + self.latency)
        self.own_hist = deque([own] * self.frame_stack, maxlen=self.frame_stack)
        return self._stacked(), {'cats': names, 'latency': self.latency}

    DET_DIM = 7 + 7 * len(CAT_NAMES)

    def _split(self, frame):
        return frame[:self.DET_DIM], frame[self.DET_DIM:]

    def _stacked(self):
        """Detector features are `latency` decisions old; the policy's own command state is current."""
        det = list(self.det_hist)[:self.frame_stack]
        return np.concatenate([np.concatenate((d, o)) for d, o in zip(det, self.own_hist)])

    # ------------------------------------------------------------- observation
    def _observe(self, first=False):
        """Detector-shaped, noisy observation of toy and cats (ceiling camera)."""
        rng, dt = self.np_random, self.decision_dt
        p, _ = self.toy.plane_state()
        self.toy_visible = not self.contact_now
        if self.toy_visible:
            obs = np.asarray(p, float) + rng.normal(0, self.toy_noise, 2)
            if not first:
                self.toy_obs_v = (obs - self.toy_obs) / dt
            self.toy_obs = obs
        for n in CAT_NAMES:
            cat = self.cats.get(n)
            seen = cat is not None and rng.random() >= self.drop_p
            if seen:
                obs = np.array([cat.x, cat.y]) + rng.normal(0, self.cat_noise, 2)
                prev = self.cat_obs[n]
                self.cat_obs_v[n] = np.zeros(2) if prev is None or first else (obs - prev) / dt
                self.cat_obs[n] = obs
            self.cat_seen[n] = seen

    def _frame(self):
        s = loop_progress(self.toy_obs) / PERIMETER * 2 * np.pi
        f = [*(self.toy_obs - CENTER) / 1.5, *self.toy_obs_v / 2, np.sin(s), np.cos(s), float(self.toy_visible)]
        for n in CAT_NAMES:
            if self.cat_obs[n] is None or not self.cat_seen[n]:
                f += [0.] * 7
                continue
            rel = self.cat_obs[n] - self.toy_obs
            dist = float(np.linalg.norm(rel)) + 1e-6
            closing = -float(rel @ (self.cat_obs_v[n] - self.toy_obs_v)) / dist
            f += [1., *rel / 1.5, *self.cat_obs_v[n] / 2, dist / 1.5, closing / 2]
        toy = self.toy
        coast = 0. if toy.stopped_at is None else max(0., .2 - (toy.t - toy.stopped_at)) / .2
        f += [toy.previous / 255, self.prev_req / 255, coast, min(self.t_stop, 6.) / 3]
        return np.asarray(f, np.float32)

    # -------------------------------------------------------------------- step
    def step(self, action):
        w, req = self.w, int(ACTIONS[int(action)])
        r = dict(caught=0., speed=0., reversal=0., stop=0., relative=0.)
        self.prev_req = req
        sub, cat_dt = 2, self.toy_dt / 2
        contact_any = False
        for _ in range(self.action_repeat):
            p0, v0 = self.toy.plane_state()
            applied = self.toy.step(req, self.toy_dt)
            p1, v1 = self.toy.plane_state()
            p1, v1 = np.asarray(p1, float), np.asarray(v1, float)
            if applied and int(np.sign(applied)) != self.last_dir:
                if self.last_dir != 0:
                    self.stats['reversals'] += 1
                    r['reversal'] += w.reversal
                self.last_dir = int(np.sign(applied))
            self.stats['abs_pwm'] += abs(applied) * self.toy_dt
            self.stats['fast_s'] += (abs(applied) >= 240) * self.toy_dt
            r['speed'] += w.speed * speed_cost(applied, w.speed_k) * self.toy_dt
            for s in range(sub):
                a = s / sub
                pos, vel = p0 + a * (p1 - p0), v0 + a * (v1 - v0)
                tc = self.toy.t - self.toy_dt + (s + 1) * cat_dt
                motion = ToyMotion(float(pos[0]), float(pos[1]), float(vel[0]), float(vel[1]))
                sub_states = {}
                for n, cat in self.cats.items():
                    st = sub_states[n] = cat.step(motion, cat_dt)
                    if st['state'] in ('TRACK', 'APPROACH', 'WAIT_NEAR', 'LUNGE'):
                        self.stats['cat_engaged_s'] += cat_dt / len(self.cats)
                    if bbox_contains(st['bbox_xyxy'], pos, self.pad):
                        contact_any = True
                        r['caught'] += w.catch_hold * cat_dt
                        self.stats['contact_s'] += cat_dt
                        if tc - self.last_catch[n] > 1.:
                            r['caught'] += w.catch_event
                            self.stats['catches'] += 1
                        self.last_catch[n] = tc
                if self.render_hook is not None:
                    self.render_hook(tc, pos, sub_states, applied, self.stats['catches'])
            # Stop timer: counts while the toy stays within stop_radius of where it stopped.
            if self.stop_anchor is None and np.linalg.norm(v1) <= w.stop_speed:
                self.stop_anchor = p1
            if self.stop_anchor is not None:
                if np.linalg.norm(p1 - self.stop_anchor) >= w.stop_radius:
                    self.stop_anchor, self.t_stop = None, 0.
                else:
                    self.t_stop += self.toy_dt
            r['stop'] += min(w.catch_hold, w.stop * max(0., self.t_stop - w.stop_allow) ** 2) * self.toy_dt
            if self.variant == 'B':
                cat = min(self.cats.values(), key=lambda c: np.hypot(c.x - p1[0], c.y - p1[1]))
                diff = float(np.hypot(cat.vx, cat.vy) - np.linalg.norm(v1))
                r['relative'] += (w.rel_slow * diff if diff > 0 else -w.rel_fast * diff) * self.toy_dt
        self.contact_now = contact_any
        self.k += 1
        for key, val in r.items():
            self.stats[f'r_{key}'] -= val
        reward = -sum(r.values())
        self._observe()
        det, own = self._split(self._frame())
        self.det_hist.append(det)
        self.own_hist.append(own)
        truncated = self.k >= self.max_decisions
        info = {}
        if truncated:
            info['episode_stats'] = self.episode_stats()
        return self._stacked(), float(reward), False, truncated, info

    def episode_stats(self):
        minutes = self.k * self.decision_dt / 60
        st = self.stats
        return dict(catches_per_min=st['catches'] / minutes, contact_frac=st['contact_s'] / (minutes * 60),
                    mean_abs_pwm=st['abs_pwm'] / (minutes * 60), fast_frac=st['fast_s'] / (minutes * 60), reversals_per_min=st['reversals'] / minutes,
                    cat_engaged_frac=st['cat_engaged_s'] / (minutes * 60),
                    **{k: v for k, v in st.items() if k.startswith('r_')})
