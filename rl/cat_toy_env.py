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
    - variant D ("budget", docs/rl_design_v2.md): play-oriented. Speed cost from a table that
      jumps at PWM 210, a high-speed budget h (laps driven at PWM >= 210, drains 1 lap / 10 s)
      penalised above 0.5 lap, cheap reversals, 2.5 s of free standing still. Hard limits are
      action masks (CommandGuard): no reversal within 0.7 s of the last one, no PWM >= 210 once
      h reaches 1 lap until it drains to 0.7. Observation gains h and time since last reversal.
      Optional `episode_mix` trains on short chase (cat placed just before a lunge) and idle
      episodes besides the 60 s continuous one; evaluation stays continuous.
    - variant S ("snap", docs/rl_design_v2.md section 17): K's reward, situations and masks plus a
      DODGE-DISTANCE penalty for "dodge short" - d = laps driven, leaking 0.1 lap/s while the toy
      stands still; free up to 0.2 lap, then ((d - 0.2) / 0.3)^2 per second, capped at 1/s (= contact).
      Episodes as in K (approach 4-8 s).
      SN = S without the 0.4 s command hold (requested/applied 0.7 s reversal gaps stay).
Episodes never terminate; they are truncated after `episode_seconds` (or the mode's length).
"""
from collections import deque
from dataclasses import dataclass, replace
from math import atan2, cos, pi, radians, sin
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
    # Variant D: cost of one minute at each |PWM| in catches (0 is free), and the budget weight
    # (per second at h = 1 lap, quadratic from h = 0.5).
    speed_per_min: tuple = ((180, .5), (195, .8), (210, 2.), (225, 2.5), (240, 3.), (255, 3.5))
    budget_w: float = 1.0
    # Variant S: dodge-distance penalty (per second, quadratic above dodge_free laps, capped).
    dodge_w: float = 0.
    dodge_free: float = 0.2       # laps of free travel per dodge (owner's choice)
    dodge_scale: float = 0.3      # laps above dodge_free where the rate reaches dodge_w
    dodge_cap: float = 1.0        # per second (= one second of contact)


VARIANT_C = dict(speed=15 / 60, speed_k=5.0, reversal=0.02)
VARIANT_D = dict(reversal=0.02, stop_allow=2.5)
# Variant F = E with PWM >= 210 twice as dear: E kept ~30% high speed even with no cat in view.
VARIANT_F = dict(VARIANT_D, speed_per_min=((180, .5), (195, .8), (210, 4.), (225, 5.), (240, 6.), (255, 7.)))
# Variant I = catches only. Every other cost is gone; what is left are hard limits with a reason
# outside the simulator: reversal gaps (hardware brownout / motor stutter on the rig) and the
# high-speed budget (owner's observation: > 1 lap at PWM >= 210 and the cat loses interest).
VARIANT_I = dict(reversal=0., stop=0., budget_w=0., speed_per_min=tuple((p, 0.) for p in (180, 195, 210, 225, 240, 255)))
# Variant K = "mostly still, move only when needed" written into the reward (docs/rl_design_v2.md section 16):
# catches + contact + a MOVEMENT cost on every nonzero PWM (dearer when faster); no stop penalty, no
# reversal cost (the 0.7 s masks cover the hardware), no soft budget penalty (the 1-lap lock stays).
# No threat gate in training. Cats only start a pursuit after seeing the toy move (CatConfig.interest_s).
# KL / KH = movement cost x0.5 / x2 (hyperparameter comparison).
MOVE_COST_PER_MIN = ((180, 3.), (195, 4.), (210, 6.), (225, 7.), (240, 8.), (255, 9.))  # catches per minute of driving
K_VARIANTS = {'K': 1., 'KL': .5, 'KH': 2.}
# Variant S = "dodge quick and short" (section 17). SN = S without the 0.4 s command hold: the hold has
# no hardware reason (the firmware only delays an opposite drive), so both are trained and compared.
S_VARIANTS = ('S', 'SN', 'S2')
FAST_LEAK_VARIANTS = {'S2': .15}  # S2 = S with the dodge bucket draining 0.15 laps/s (S: 0.1)
NO_HOLD_VARIANTS = ('I', 'SN')
K_FAMILY = (*K_VARIANTS, *S_VARIANTS)                    # K situations, no stop penalty / stop feature
STRICT_VARIANTS = ('E', 'F', 'G', 'H', 'I', 'J', *K_FAMILY)         # requested-direction gap (+ command hold, not in NO_HOLD)
GUARD_VARIANTS = ('D', 'E', 'F', 'G', 'H', 'I', 'J', *K_FAMILY)     # high-speed budget, masks, guard features
REST_VARIANTS = ('G', 'H', 'I', 'J', *K_FAMILY)                     # G = F + resting / ambushing cats (sim cats otherwise rest <= 2 s)
THREAT_VARIANTS = ('H', 'J')                     # H = G + PWM >= 210 only while a cat is near or closing in
# J = H + no stop penalty while no cat is detected: the stop timer restarts whenever neither cat is
# in view, so standing still costs nothing then (on the rig H kept circling slowly with no cat in view).
STOP_FREE_NO_CAT = ('J',)
ENGAGED = ('TRACK', 'APPROACH', 'WAIT_NEAR', 'LUNGE')


def cat_needs_move(cat, toy_xy):
    """Ground truth "moving is needed" for one simulated cat (evaluation only, never observed).

    The cat is pursuing / about to (engaged states, or a pursuit strategy just chosen), or it is
    resting with the toy inside its ambush range.
    """
    if cat.state in ENGAGED or (cat.state == 'TARGET' and cat.strategy != 'WAIT'):
        return True
    return cat.state == 'REST' and np.hypot(cat.x - toy_xy[0], cat.y - toy_xy[1]) <= cat.lunge_trigger + cat.config.rest_alert_margin


REST_NEAR = .9                          # toy closer than this to a resting cat counts as "near" (ambush risk)
ACTION_ARR = np.asarray(ACTIONS)
STOP_ACTION = int(np.flatnonzero(ACTION_ARR == 0)[0])


def reward_weights(variant):
    v = variant.upper()
    if v == 'C':
        return RewardWeights(**VARIANT_C)
    if v == 'I':
        return RewardWeights(**VARIANT_I)
    if v in K_VARIANTS:
        return RewardWeights(reversal=0., stop=0., budget_w=0.,
                             speed_per_min=tuple((p, c * K_VARIANTS[v]) for p, c in MOVE_COST_PER_MIN))
    if v in S_VARIANTS:
        return RewardWeights(reversal=0., stop=0., budget_w=0., dodge_w=1.,
                             speed_per_min=MOVE_COST_PER_MIN)  # K's movement cost, unchanged
    if v in ('F', 'G', 'H', 'J'):
        return RewardWeights(**VARIANT_F)
    return RewardWeights(**VARIANT_D) if v in GUARD_VARIANTS else RewardWeights()


def guard_config(variant):
    """CommandGuard settings per variant (shared by the simulator and the rig)."""
    v = variant.upper()
    return GuardConfig(strict=v in STRICT_VARIANTS, hold_s=0. if v in NO_HOLD_VARIANTS else GuardConfig.hold_s,
                       dodge=v in S_VARIANTS, dodge_leak=FAST_LEAK_VARIANTS.get(v, GuardConfig.dodge_leak))


def speed_cost_table(pwm, table):
    """Variant D speed cost per second: catches-per-minute table / 60."""
    a = abs(pwm)
    if a == 0:
        return 0.
    for p, c in table:
        if a <= p:
            return c / 60
    return table[-1][1] / 60


@dataclass
class GuardConfig:
    fast_pwm: int = 210           # "high speed": cats only touch the toy now and then
    drain_s: float = 10.          # seconds below fast_pwm to recover one lap of budget
    soft: float = 0.5             # laps: budget penalty starts here
    lock: float = 1.0             # laps: PWM >= fast_pwm masked (more than a lap loses the cat)
    unlock: float = 0.7           # laps: mask lifted again (hysteresis)
    rev_gap: float = 0.7          # s: minimum time between applied reversals (brownout)
    # Variant E ("strict"): rules on the REQUESTED command too. On the rig the policy flipped
    # its requested direction ~144 times/min; the firmware coast absorbed most flips, so the
    # applied-reversal rule never fired, but the motor stuttered in coast ~30% of the time.
    strict: bool = False
    hold_s: float = 0.4           # s: keep a new command this long (only speeding up to >= fast_pwm escapes)
    # Variant S: dodge distance `d` (laps) = a leaky bucket: driving adds the laps moved, standing still
    # (applied PWM 0) drains it at dodge_leak laps/s. A hard reset after a short stop let "run 0.7 s,
    # stop 0.53 s, repeat" cover ~4 laps/min with no penalty; with the leak a 2 s rest restores one free
    # 0.2-lap dodge. Observed only when dodge is on.
    # Metric (all variants): a dodge = the laps driven between two stops of >= still_reset_s.
    dodge: bool = False
    dodge_leak: float = .1        # laps/s drained while standing still
    still_reset_s: float = 0.5


class CommandGuard:
    """Command-history limits shared by the simulator and the real rig (variants D, E).

    Tracks the applied motor command (and in strict mode the requested one), so it is exact on
    both sides. `h` counts the loop distance driven at |PWM| >= fast_pwm in laps and drains
    while slower. Call on_request(pwm) after every decision.
    """

    def __init__(self, cfg=None):
        self.cfg = cfg or GuardConfig()
        self.reset()

    def reset(self, h=0., t_rev=9., last_dir=0, locked=None, request=0, t_hold=9., d=0., t_still=9.):
        self.h, self.t_rev, self.last_dir = float(h), float(t_rev), int(last_dir)
        self.locked = self.h >= self.cfg.lock if locked is None else bool(locked)
        # Requested-command state (strict): current request, last nonzero requested direction,
        # time since the request changed and since the requested direction flipped.
        self.request, self.t_hold = int(request), float(t_hold)
        self.req_dir = int(np.sign(request)) or int(last_dir)
        self.t_req_flip = float(t_rev)
        self.d, self.t_still = float(d), float(t_still)
        self.seg = 0.             # laps of the dodge in progress (metric)
        self.dodges = []          # finished dodge lengths in laps (metric)

    def on_request(self, pwm):
        pwm = int(pwm)
        if pwm != self.request:
            self.t_hold = 0.
        d = int(np.sign(pwm))
        if d and d != self.req_dir:
            if self.req_dir:
                self.t_req_flip = 0.
            self.req_dir = d
        self.request = pwm

    def update(self, applied, moved, dt):
        """applied: PWM driven during dt; moved: toy displacement (plane units). True on a reversal."""
        c, rev = self.cfg, False
        self.t_rev += dt
        self.t_hold += dt
        self.t_req_flip += dt
        if applied:
            d = int(np.sign(applied))
            if self.last_dir and d != self.last_dir:
                rev, self.t_rev = True, 0.
            self.last_dir = d
        if applied:
            self.d += moved / PERIMETER
            self.seg += moved / PERIMETER
            self.t_still = 0.
        else:
            self.t_still += dt
            self.d = max(0., self.d - c.dodge_leak * dt)
            if self.t_still >= c.still_reset_s - 1e-9 and self.seg > 0:
                self.dodges.append(self.seg)
                self.seg = 0.
        if abs(applied) >= c.fast_pwm:
            self.h += moved / PERIMETER
        else:
            self.h = max(0., self.h - dt / c.drain_s)
        if self.h >= c.lock:
            self.locked = True
        elif self.locked and self.h <= c.unlock:
            self.locked = False
        return rev

    def penalty_rate(self):
        c = self.cfg
        return max(0., (self.h - c.soft) / (c.lock - c.soft)) ** 2

    def dodge_rate(self, free, scale, cap):
        """Variant S penalty per second (before dodge_w): 0 up to `free` laps, then quadratic, capped."""
        return min(cap, max(0., (self.d - free) / scale) ** 2)

    def mask(self):
        c, m = self.cfg, np.ones(len(ACTIONS), bool)
        sign, mag = np.sign(ACTION_ARR), np.abs(ACTION_ARR)
        if self.last_dir and self.t_rev < c.rev_gap:
            m[sign == -self.last_dir] = False
        if c.strict:
            if self.req_dir and self.t_req_flip < c.rev_gap:
                m[sign == -self.req_dir] = False  # no flip-flopping requests either
            if self.t_hold < c.hold_s - 1e-9:
                cur = self.request
                escape = (mag >= c.fast_pwm) & (mag > abs(cur)) & ((cur == 0) | (sign == np.sign(cur)))
                m &= (ACTION_ARR == cur) | escape
        if self.locked:
            m[mag >= c.fast_pwm] = False
        if not m.any():
            m[STOP_ACTION] = True
        return m

    def features(self):
        f = [min(self.h, 1.5), min(self.t_rev, 1.)]
        if self.cfg.strict:
            f += [min(self.t_req_flip, 1.), min(self.t_hold, 1.)]
        if self.cfg.dodge:
            f += [min(self.d, 1.5), min(self.t_still, self.cfg.still_reset_s) / self.cfg.still_reset_s]
        return f


@dataclass
class ThreatConfig:
    near: float = 1.2       # plane units: a detected cat this close is a threat
    far: float = 2.0        # ... or this close and closing in at >= `closing`
    closing: float = .3     # plane units / s: the CAT's own approach over `window_s` (toy motion excluded)
    window_s: float = .5
    hold_s: float = 1.      # s: high speed stays allowed this long after the threat ends


class ThreatGate:
    """Variant H: PWM >= fast_pwm only while a cat is near or approaching ("dodge only when it comes").

    On the rig the G policy used 0.5 s bursts of 255 with every cat 1.5-3.3 away and resting
    (71% of its 255 onsets). Fed with the detections the policy sees (sim: latency-delayed frame;
    rig: detector output), so both sides apply the same rule. Unseen cats are no threat.
    """

    def __init__(self, cfg=None):
        self.cfg = cfg or ThreatConfig()
        self.reset()

    def reset(self):
        self.t, self.t_left, self.now = 0., 0., False
        self.hist = {}  # name -> deque of (t, distance)

    def update(self, cats, toy, dt):
        """cats: {name: detected (x, y) or None}; toy: (x, y) as the policy sees it. True while allowed.

        Approach = how much the cat itself moved toward the toy's current position over the window,
        so the toy driving toward a resting cat does not count as the cat coming.
        """
        c = self.cfg
        self.t += dt
        self.now = False
        toy = np.asarray(toy, float)
        for name, xy in cats.items():
            h = self.hist.setdefault(name, deque())
            if xy is None:
                h.clear()
                continue
            xy = np.asarray(xy, float)
            h.append((self.t, xy))
            while len(h) > 1 and self.t - h[1][0] >= c.window_s - 1e-9:
                h.popleft()
            t0, xy0 = h[0]
            d = float(np.linalg.norm(xy - toy))
            closing = (float(np.linalg.norm(xy0 - toy)) - d) / (self.t - t0) if self.t > t0 else 0.
            if d <= c.near or (d <= c.far and closing >= c.closing):
                self.now = True
        self.t_left = c.hold_s if self.now else max(0., self.t_left - dt)
        return self.allowed

    @property
    def allowed(self):
        return self.now or self.t_left > 0

    def restrict(self, mask, current_request=0, fast_pwm=210):
        """Mask PWM >= fast_pwm without a threat; never returns an empty mask."""
        if self.allowed:
            return mask
        m = mask & (np.abs(ACTION_ARR) < fast_pwm)
        if not m.any():  # e.g. command hold on a fast command: slow down in the same direction
            d = int(np.sign(current_request))
            m[STOP_ACTION if not d else int(np.flatnonzero(ACTION_ARR == d * 195)[0])] = True
        return m

    def features(self):
        return [float(self.now), self.t_left / self.cfg.hold_s]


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
                 frame_stack=3, toy_dt=1 / 15, cats=None, torch_threads=1, latency_choices=(0, 1),
                 episode_mix=None, guard=None, threat_gate=None, opener=False, k_situations=None):
        """episode_mix: None (always continuous) or (chase, idle, continuous[, empty]) probabilities.

        reward_variant 'E' = D + strict CommandGuard (requested-direction gap, 0.4 s command hold).
        opener: True (or an rl.opener.OpenerConfig) runs the owner's scripted attraction routine before
        the policy takes over in continuous episodes (not scored; budget reset afterwards).
        threat_gate: None = by variant (H); True/False forces the gate (as a mask only, no features)
        e.g. to test an older policy under it; a ThreatConfig sets the thresholds.
        """
        torch.set_num_threads(torch_threads)
        self.toy = LearnedToy(model_path)
        # Pivot occlusion removed: on the real rig cats still see the toy at a pivot.
        self.base_configs = {n: replace(video_config(n), occluders=None) for n in CAT_NAMES}
        self.action_repeat, self.toy_dt = int(action_repeat), float(toy_dt)
        self.decision_dt = self.action_repeat * self.toy_dt
        self.episode_seconds = float(episode_seconds)
        self.max_decisions = int(round(episode_seconds / self.decision_dt))
        self.variant = reward_variant.upper()
        self.v2 = self.variant in GUARD_VARIANTS
        self.rest_sim = self.variant in REST_VARIANTS
        self.stop_free_no_cat = self.variant in STOP_FREE_NO_CAT
        self.k_variant = self.variant in K_FAMILY
        self.stop_feature = not self.k_variant  # the stop timer only matters with a stop penalty
        # K situations: cats pursue only after seeing the toy move, idle cats rest the whole episode.
        # None = by variant; True lets an older policy be evaluated in K's situations (rl/eval_situations.py).
        self.k_situations = self.k_variant if k_situations is None else bool(k_situations)
        self.w = weights or reward_weights(self.variant)
        self.guard = CommandGuard(guard or guard_config(self.variant))
        self.episode_mix = None if not episode_mix else np.asarray(episode_mix, float) / np.sum(episode_mix)
        self.dr = domain_randomization
        self.fixed_cats = cats
        self.frame_stack = frame_stack
        # Detection latency in decisions (0.133 s each); drawn per episode when randomising.
        self.latency_choices = tuple(int(x) for x in latency_choices)
        self.render_hook = None  # optional f(t, toy_pos, cat_states, pwm, catches) every 1/30 s
        self.action_space = gym.spaces.Discrete(len(ACTIONS))
        if opener:
            from rl.opener import OpenerConfig
            opener = opener if isinstance(opener, OpenerConfig) else OpenerConfig()
        self.opener_cfg = opener or None
        self._scripted = False
        self.threat_features = self.variant in THREAT_VARIANTS
        use_gate = self.threat_features if threat_gate is None or isinstance(threat_gate, ThreatConfig) else bool(threat_gate)
        self.threat = ThreatGate(threat_gate if isinstance(threat_gate, ThreatConfig) else None) if use_gate else None
        self.obs_dim = self.OBS_DIM - (not self.stop_feature) + len(self.guard.features()) * self.v2 + 2 * self.threat_features
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (self.obs_dim * frame_stack,), np.float32)

    # ------------------------------------------------------------------ reset
    def _cat_config(self, name, rng):
        cfg = self.base_configs[name]
        if self.k_situations:
            cfg = replace(cfg, interest_s=float(rng.uniform(1., 4.)) if self.dr else 2.5)  # assumption: randomised
        if not self.dr:
            return cfg
        s = rng.uniform(.6, 1.4)
        extra = {}
        if self.v2:
            # Lunge speed / reaction delay vary per episode; observation spots are photo
            # estimates (calibrated: false), so jitter them instead of letting a policy memorise them.
            a, b, c, d = cfg.bounds
            spots = tuple((float(np.clip(x + rng.uniform(-.25, .25), a + .05, c - .05)),
                           float(np.clip(y + rng.uniform(-.25, .25), b + .05, d - .05))) for x, y in cfg.observation_spots)
            extra = dict(lunge_speed=cfg.lunge_speed * rng.uniform(.85, 1.15),
                         reaction_delay=rng.uniform(.1, .3), observation_spots=spots)
            if self.rest_sim:
                extra['rest_ambush_rate'] = rng.uniform(.3, 2.)  # not measured: randomised
        return replace(cfg, fov_half_angle=radians(rng.uniform(45, 75)),
                       track_duration_min=cfg.track_duration_min * s,
                       track_duration_max=cfg.track_duration_max * s,
                       track_lunge_rate=cfg.track_lunge_rate * rng.uniform(.6, 1.4), **extra)

    def _spot(self, cfg, rng):
        spots = cfg.observation_spots
        if self.v2 and cfg.observation_weights:
            p = np.asarray(cfg.observation_weights, float)
            return spots[int(rng.choice(len(spots), p=p / p.sum()))]
        return spots[int(rng.integers(len(spots)))]

    def _preroll(self, rng):
        """Drive the toy alone with random held PWMs for 0-3 s: random place and motion state."""
        a, left = 0, 0
        for _ in range(int(rng.uniform(0, 3) / self.toy_dt)):
            if left <= 0:
                a, left = int(rng.choice(ACTIONS)), int(rng.integers(4, 16))
            self.toy.step(a, self.toy_dt)
            left -= 1

    def _engage(self, cat, rng):
        """Place `cat` 0-3 s before a lunge: random direction around the toy, already pursuing.

        Distance = this lunge's trigger range + U(0, 3 s) x 0.5 (closing speed). The strategy is
        still drawn from the normal weights (CatSimulator.start_engaged).
        """
        p, v = self.toy.plane_state()
        p, v = np.asarray(p, float), np.asarray(v, float)
        a, b, c, d = cat.config.bounds
        dist = cat.lunge_trigger + rng.uniform(0, 3) * .5
        pos = None
        for attempt in range(40):
            ang = rng.uniform(-pi, pi)
            q = p + dist * np.array([cos(ang), sin(ang)])
            if a + .1 <= q[0] <= c - .1 and b + .1 <= q[1] <= d - .1:
                pos = q
                break
            if attempt % 10 == 9:
                dist *= .8
        if pos is None:
            pos = np.clip(q, [a + .1, b + .1], [c - .1, d - .1])
        heading = atan2(p[1] - pos[1], p[0] - pos[0]) + rng.normal(0, .3)
        speed = rng.uniform(.3, 1.) * cat.config.pursuit_speed
        cat.start_engaged((float(pos[0]), float(pos[1])), heading, speed,
                          ToyMotion(float(p[0]), float(p[1]), float(v[0]), float(v[1])))

    def _toy_command(self):
        """The action value closest to the command the toy is currently under."""
        return int(ACTION_ARR[np.argmin(np.abs(ACTION_ARR - self.toy.previous))])

    def _place_resting(self, cat, rng, min_s=0.):
        """Resting cat: 10-60 s still (at least min_s), at a jittered spot or anywhere on the floor (not on the toy)."""
        if rng.random() < .5:
            p = np.asarray(self.toy.plane_state()[0], float)
            a, b, c, d = cat.config.bounds
            for _ in range(20):
                q = np.array([rng.uniform(a + .3, c - .3), rng.uniform(b + .3, d - .3)])
                if np.linalg.norm(q - p) > .6:
                    cat.x, cat.y = float(q[0]), float(q[1])
                    break
        cat.heading = cat.look = float(rng.uniform(-pi, pi))
        cat.rest(max(rng.uniform(10, 60), min_s))

    def _reset_stats(self):
        self.k = 0
        self.stats = dict(catches=0, contact_s=0., abs_pwm=0., fast_s=0., fast210_s=0., locked_s=0., max_h=0.,
                          rest_s=0., rest_fast_s=0., rest_reversals=0, rest_near_s=0., threat_s=0.,
                          need_s=0., need_move_s=0., noneed_s=0., noneed_still_s=0., noneed_dist=0.,
                          reversals=0, overrides=0, cat_engaged_s=0., cmd_changes=0, speed_changes=0,
                          **{f'r_{k}': 0. for k in ('caught', 'speed', 'reversal', 'stop', 'relative', 'budget', 'dodge')})
        self.guard.dodges = []

    def action_mask(self):
        m = self.guard.mask() if self.v2 else np.ones(len(ACTIONS), bool)
        if self.threat is not None:
            m = self.threat.restrict(m, self.guard.request, self.guard.cfg.fast_pwm)
        return m

    def _threat_step(self, own, dt):
        """Update the gate from the newest frame the policy sees (latency-delayed); append its features."""
        if self.threat is None:
            return own
        det = self.det_hist[self.frame_stack - 1]
        toy = CENTER + det[:2] * 1.5
        cats = {n: (toy + det[7 + 7 * i + 1:7 + 7 * i + 3] * 1.5 if det[7 + 7 * i] > .5 else None)
                for i, n in enumerate(CAT_NAMES)}
        self.threat.update(cats, toy, dt)
        return np.concatenate((own, np.asarray(self.threat.features(), np.float32))) if self.threat_features else own

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        member = int(rng.integers(len(self.toy.members))) if self.dr else None
        self.toy.reset(int(rng.integers(len(self.toy.init_blocks))), member)
        mode = 'continuous'
        if self.episode_mix is not None:
            modes = ('chase', 'idle', 'continuous', 'empty', 'watch')[:len(self.episode_mix)]
            mode = modes[int(rng.choice(len(modes), p=self.episode_mix))]
        self.mode = mode
        seconds = {'chase': rng.uniform(4, 8), 'idle': rng.uniform(10, 30 if self.rest_sim else 20),
                   'empty': rng.uniform(10, 20), 'watch': rng.uniform(10, 30)}.get(mode, self.episode_seconds)
        strict = self.guard.cfg.strict
        if mode != 'continuous':
            self._preroll(rng)
            if mode == 'watch':
                # Watching cats meet a toy at rest: coast to a stop before the cats appear.
                for _ in range(int(1.5 / self.toy_dt)):
                    self.toy.step(0, self.toy_dt)
            # Short episodes start mid-play: random budget / reversal timer, so the policy does not
            # learn that a lunge always meets a full budget.
            h, t_rev = rng.uniform(0, 1), rng.uniform(0, 2)
            self.guard.reset(h, t_rev, self.toy.last_dir,
                             locked=h > self.guard.cfg.unlock and rng.random() < .3,
                             request=self._toy_command() if strict else 0,
                             t_hold=rng.uniform(0, 1) if strict else 9.,
                             # S: the toy may already be part-way into a dodge (preroll / watch coast).
                             d=rng.uniform(0, .2) if self.guard.cfg.dodge and mode != 'watch' else 0.,
                             t_still=9. if mode == 'watch' else 0.)
        else:
            self.guard.reset(0., 9., self.toy.last_dir if self.v2 else 0,  # legacy variants start undirected
                             request=self._toy_command() if strict else 0)
        if mode == 'empty':
            names = ()  # cats away / asleep off camera: nothing is detected
        elif self.fixed_cats is not None:
            names = tuple(self.fixed_cats)
        else:
            names = (('reo',), ('oz',), ('reo', 'oz'))[rng.choice(3, p=[.25, .25, .5])]
        attacker = names[int(rng.integers(len(names)))] if mode == 'chase' else None
        self.cats = {}
        for n in names:
            cfg = self._cat_config(n, rng)
            self.cats[n] = CatSimulator(cfg, seed=int(rng.integers(2**31)), position=self._spot(cfg, rng))
            if n == attacker:
                self._engage(self.cats[n], rng)
            elif mode == 'watch':
                pass  # awake, observing from its spot (with the interest rule it waits for motion)
            elif self.rest_sim and rng.random() < (1. if mode == 'idle' else .5):
                # K: an idle episode is a clean "resting" situation, so nobody wakes up before it ends.
                self._place_resting(self.cats[n], rng, seconds + 5 if (self.k_situations and mode == 'idle') else 0.)
        self.pad = rng.uniform(.02, .08) if self.dr else .05
        self.cat_noise, self.toy_noise, self.drop_p = (.03, .01, .05) if self.dr else (0., 0., 0.)
        self._reset_stats()
        self.prev_req = self.guard.request if strict else 0
        self.last_catch = {n: -9. for n in names}
        self.stop_anchor, self.t_stop = None, 0.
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
        if self.threat is not None:
            self.threat.reset()
        own = self._threat_step(own, 0.)
        self.own_hist = deque([own] * self.frame_stack, maxlen=self.frame_stack)
        obs = self._stacked()
        if mode == 'chase':
            # Warm-up (0.27 s, not scored): hold the current command so the velocity features and
            # the detection-latency queue hold real motion before the first decision.
            self.max_decisions = 10 ** 9
            hold = int(np.argmin(np.abs(ACTION_ARR - self.toy.previous)))
            for _ in range(2):
                obs, *_ = self.step(hold)
            self._reset_stats()
        if mode == 'continuous' and self.opener_cfg is not None:
            obs = self._run_opener()
        self.max_decisions = int(round(seconds / self.decision_dt))
        return obs, {'cats': names, 'latency': self.latency, 'mode': mode, 'action_mask': self.action_mask()}

    def _run_opener(self):
        """Scripted attraction routine (rl/opener.py), cats running; then hand over with a fresh budget."""
        from rl.opener import Opener
        op = Opener(self.opener_cfg)
        self.max_decisions, self._scripted = 10 ** 9, True
        obs = None
        try:
            while not op.done:
                pwm = op.step(np.asarray(self.toy.plane_state()[0], float), self.decision_dt)
                obs, *_ = self.step(int(np.flatnonzero(ACTION_ARR == pwm)[0]))
        finally:
            self._scripted = False
        self.guard.h, self.guard.locked = 0., False  # the opener does not spend the high-speed budget
        self.guard.d = self.guard.seg = 0.  # nor the dodge distance (variant S)
        self.opener_s = self.k * self.decision_dt
        self._reset_stats()
        return obs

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
        f += [toy.previous / 255, self.prev_req / 255, coast]
        if self.stop_feature:
            f.append(min(self.t_stop, 6.) / 3)
        if self.v2:
            f += self.guard.features()
        return np.asarray(f, np.float32)

    # -------------------------------------------------------------------- step
    def step(self, action):
        w, action = self.w, int(action)
        if self.v2 and not self._scripted and not self.action_mask()[action]:
            # Hard limit also for policies that ignore the mask (baselines); masked policies never hit it.
            action = STOP_ACTION
            self.stats['overrides'] += 1
        req = int(ACTIONS[action])
        if req != self.guard.request:
            self.stats['cmd_changes'] += 1
            if req and self.guard.request and np.sign(req) == np.sign(self.guard.request):
                self.stats['speed_changes'] += 1  # same direction, different PWM
        self.guard.on_request(req)
        r = dict(caught=0., speed=0., reversal=0., stop=0., relative=0., budget=0., dodge=0.)
        self.prev_req = req
        sub, cat_dt = 2, self.toy_dt / 2
        contact_any = False
        for _ in range(self.action_repeat):
            p0, v0 = self.toy.plane_state()
            applied = self.toy.step(req, self.toy_dt)
            p1, v1 = self.toy.plane_state()
            p1, v1 = np.asarray(p1, float), np.asarray(v1, float)
            reversed_now = self.guard.update(applied, float(np.linalg.norm(p1 - np.asarray(p0, float))), self.toy_dt)
            if reversed_now:
                self.stats['reversals'] += 1
                r['reversal'] += w.reversal
            self.stats['abs_pwm'] += abs(applied) * self.toy_dt
            self.stats['fast_s'] += (abs(applied) >= 240) * self.toy_dt
            self.stats['fast210_s'] += (abs(applied) >= 210) * self.toy_dt
            self.stats['locked_s'] += self.guard.locked * self.toy_dt
            self.stats['max_h'] = max(self.stats['max_h'], self.guard.h)
            if self.v2:
                r['speed'] += speed_cost_table(applied, w.speed_per_min) * self.toy_dt
                r['budget'] += w.budget_w * self.guard.penalty_rate() * self.toy_dt
                if w.dodge_w:
                    r['dodge'] += w.dodge_w * self.guard.dodge_rate(w.dodge_free, w.dodge_scale, w.dodge_cap) * self.toy_dt
            else:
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
            # Resting-cat metrics (all cats in REST): the policy should wait, not flee or brush past them.
            if self.cats and all(c.state == 'REST' for c in self.cats.values()):
                self.stats['rest_s'] += self.toy_dt
                self.stats['rest_fast_s'] += (abs(applied) >= 210) * self.toy_dt
                self.stats['rest_reversals'] += int(reversed_now)
            # Ground-truth situation (evaluation only): is moving needed right now?
            moved = float(np.linalg.norm(p1 - np.asarray(p0, float)))
            if any(cat_needs_move(c, p1) for c in self.cats.values()):
                self.stats['need_s'] += self.toy_dt
                self.stats['need_move_s'] += (applied != 0) * self.toy_dt
            else:
                self.stats['noneed_s'] += self.toy_dt
                self.stats['noneed_still_s'] += (applied == 0) * self.toy_dt
                self.stats['noneed_dist'] += moved
            if any(c.state == 'REST' and np.hypot(c.x - p1[0], c.y - p1[1]) < REST_NEAR for c in self.cats.values()):
                self.stats['rest_near_s'] += self.toy_dt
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
        if self.stop_free_no_cat and not any(self.cat_seen.values()):
            self.stop_anchor, self.t_stop = None, 0.  # same rule as ObservationBuilder(stop_free_no_cat=True)
        det, own = self._split(self._frame())
        self.det_hist.append(det)
        if self.threat is not None:
            self.stats['threat_s'] += self.threat.allowed * self.decision_dt
        self.own_hist.append(self._threat_step(own, self.decision_dt))
        truncated = self.k >= self.max_decisions
        info = {'action_mask': self.action_mask()}
        if truncated:
            info['episode_stats'] = self.episode_stats()
        return self._stacked(), float(reward), False, truncated, info

    MODE_CODE = {'continuous': 0, 'chase': 1, 'idle': 2, 'empty': 3, 'watch': 4}

    def episode_stats(self):
        minutes = self.k * self.decision_dt / 60
        st, sec = self.stats, minutes * 60
        dodges = self.guard.dodges + ([self.guard.seg] if self.guard.seg > 0 else [])  # unfinished one counts too
        return dict(catches_per_min=st['catches'] / minutes, contact_frac=st['contact_s'] / sec,
                    mean_abs_pwm=st['abs_pwm'] / sec, fast_frac=st['fast_s'] / sec, reversals_per_min=st['reversals'] / minutes,
                    cat_engaged_frac=st['cat_engaged_s'] / sec,
                    fast210_frac=st['fast210_s'] / sec, locked_frac=st['locked_s'] / sec, max_budget=st['max_h'],
                    overrides_per_min=st['overrides'] / minutes, episode_mode=self.MODE_CODE[self.mode],
                    rest_frac=st['rest_s'] / sec,
                    rest_fast_frac=st['rest_fast_s'] / st['rest_s'] if st['rest_s'] else float('nan'),
                    rest_reversals_per_min=st['rest_reversals'] / (st['rest_s'] / 60) if st['rest_s'] else float('nan'),
                    rest_near_frac=st['rest_near_s'] / sec, threat_frac=st['threat_s'] / sec,
                    need_frac=st['need_s'] / sec,
                    still_noneed_frac=st['noneed_still_s'] / st['noneed_s'] if st['noneed_s'] else float('nan'),
                    noneed_dist_per_min=st['noneed_dist'] / (st['noneed_s'] / 60) if st['noneed_s'] else float('nan'),
                    move_need_frac=st['need_move_s'] / st['need_s'] if st['need_s'] else float('nan'),
                    cmd_changes_per_min=st['cmd_changes'] / minutes, speed_changes_per_min=st['speed_changes'] / minutes,
                    dodge_laps_mean=float(np.mean(dodges)) if dodges else float('nan'),
                    dodge_laps_max=float(np.max(dodges)) if dodges else float('nan'),
                    dodges_per_min=len(dodges) / minutes,
                    **{k: v for k, v in st.items() if k.startswith('r_')})
