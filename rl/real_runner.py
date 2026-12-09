"""Run a simulation-trained policy on the real rig and log transitions (DRAFT, not yet run on hardware).

Loop (every 2/15 s, same as training):
  camera frame -> YOLO (reo/oz/toy boxes) -> pivot homography to the floor plane
  -> ObservationBuilder (identical features to CatToyEnv) -> policy -> signed PWM -> ESP32

Safe first steps:
  1) Detection/state only, no motor, from a recorded video:
       python -m rl.real_runner --run runs/rl/ppo/main/seed0 --dry-run --source path/to/video.mp4
  2) Live camera, still no motor:   ... --dry-run
  3) Live with motor (press F to start, Q/Esc to stop):   python -m rl.real_runner --run runs/rl/ppo/main/seed0

Outputs in runs/rl/real/<timestamp>/: decisions.csv (one row per decision, incl.
capture->command latency), transitions.npz (obs, action, reward, next_obs,
done=0 in the DQN replay format), config.json, raw.avi, motor logs.
Reward uses the training rule: toy centre inside the cat's plane bbox (+0.05).
"""
import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from rl.cat_toy_env import (CAT_NAMES, GUARD_VARIANTS, STOP_ACTION, STRICT_VARIANTS, THREAT_VARIANTS, STOP_FREE_NO_CAT, K_FAMILY, CommandGuard, GuardConfig, ThreatGate, bbox_contains, guard_config, reward_weights, speed_cost,
                            speed_cost_table)
from rl.common import ROOT
from dynamics.raw_pwm import WAITING_STATES
from rl.evaluate import load_run_policy
from rl.observation import ObservationBuilder
from scripts.run_cat_toy_sim import ACTIONS, PLANE

PAD = .05


def plane_homography(pivots_px):
    """ArUco pivot id i (camera px) -> plane point PLANE[i] (same mapping as the simulator)."""
    src = np.float32([pivots_px[i] for i in range(4)])
    dst = np.float32([PLANE[i] for i in range(4)])
    return cv2.getPerspectiveTransform(src, dst)


def to_plane(H, pts):
    return cv2.perspectiveTransform(np.float32(pts).reshape(-1, 1, 2), H).reshape(-1, 2)


def plane_box(H, xyxy):
    """Axis-aligned plane bbox enclosing the projected pixel bbox corners."""
    x1, y1, x2, y2 = xyxy
    p = to_plane(H, [(x1, y1), (x2, y1), (x2, y2), (x1, y2)])
    return (*p.min(0), *p.max(0))


def pick_cats(objects):
    """Highest-confidence box per cat identity."""
    best = {}
    for o in objects:
        if o['class'] in CAT_NAMES and (o['class'] not in best or o['confidence'] > best[o['class']]['confidence']):
            best[o['class']] = o
    return best


class RewardTracker:
    """Training reward terms evaluated at decision instants (7.5 Hz instead of 30 Hz)."""

    def __init__(self, variant='A'):
        self.v2 = variant.upper() in GUARD_VARIANTS
        self.w = reward_weights(variant)
        self.last_catch = {n: -9. for n in CAT_NAMES}
        self.last_dir = 0

    def step(self, t, dt, toy_xy, cat_boxes, applied, t_stop, budget_rate=0., guard=None):
        w, r = self.w, dict(caught=0., speed=0., reversal=0., stop=0., budget=0., dodge=0.)
        contact = {}
        for n, box in cat_boxes.items():
            contact[n] = toy_xy is not None and bbox_contains(box, toy_xy, PAD)
            if contact[n]:
                r['caught'] += w.catch_hold * dt
                if t - self.last_catch[n] > 1.:
                    r['caught'] += w.catch_event
                self.last_catch[n] = t
        if self.v2:
            r['speed'] = speed_cost_table(applied, w.speed_per_min) * dt
            r['budget'] = w.budget_w * budget_rate * dt
            if w.dodge_w and guard is not None:  # variant S: laps since the toy last stood still
                r['dodge'] = w.dodge_w * guard.dodge_rate(w.dodge_free, w.dodge_scale, w.dodge_cap) * dt
        else:
            r['speed'] = w.speed * speed_cost(applied, w.speed_k) * dt
        if applied and int(np.sign(applied)) != self.last_dir:
            if self.last_dir:
                r['reversal'] = w.reversal
            self.last_dir = int(np.sign(applied))
        r['stop'] = min(w.catch_hold, w.stop * max(0., t_stop - w.stop_allow) ** 2) * dt
        return -sum(r.values()), r, contact


class RebootResumer:
    """Automatic resume after an ESP32 reboot, as in the recorder (dynamics/record_actions.py).

    On REBOOT_HOLD wait `delay_s`, then ask the worker to adopt the new boot ID; it re-verifies
    output zero before driving, and the next decision sends a fresh request. delay_s=None keeps
    the manual policy (R key). Attribute names match what OperatorAlerts reads.
    """

    def __init__(self, delay_s, log):
        self.reboot_resume_delay_s, self.log = delay_s, log
        self.reboot_resume_at = self.generation = self.requested_generation = None
        self.cooldown_until, self.retry_hold = None, False
        self.reboots = self.resumes = 0

    def tick(self, now, status, motor):
        if (self.reboot_resume_delay_s is None or status.get('state') != 'REBOOT_HOLD'
                or status.get('user_aborted') or motor.end.is_set()):
            self.reboot_resume_at = None
            return
        gen = status['recovery_id']
        if gen == self.requested_generation:
            return  # resume requested; a failed verification re-enters a hold with a new recovery_id
        if self.reboot_resume_at is None or self.generation != gen:
            self.generation, self.reboot_resume_at = gen, now + self.reboot_resume_delay_s
            self.reboots += 1
            self.log.write(dict(event='automatic_reboot_resume_scheduled', t=now, at=self.reboot_resume_at, recovery_id=gen))
            print(f'ESP32 reboot detected: automatic resume in {self.reboot_resume_delay_s:.0f} s', flush=True)
            return
        if now < self.reboot_resume_at:
            return
        self.reboot_resume_at = None
        if motor.resume_after_reboot(gen):
            self.requested_generation = gen
            self.resumes += 1
            self.log.write(dict(event='automatic_reboot_resume', t=now, recovery_id=gen, count=self.resumes))


def main():
    from dynamics.camera import CameraWorker
    from dynamics.config import DEFAULT_WEIGHTS, clock
    from dynamics.detector import ToyDetector, select_toy
    from dynamics.pivot import PivotDetector

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', required=True, help='trained run directory (model.pt + config.json)')
    ap.add_argument('--seconds', type=float, default=60.)
    ap.add_argument('--dry-run', action='store_true', help='never send motor commands')
    ap.add_argument('--source', type=Path, help='video file instead of the live camera (implies --dry-run)')
    ap.add_argument('--camera', type=int, default=0)
    ap.add_argument('--ip', default=None)
    ap.add_argument('--usbver', metavar='PORT', default=None,
                    help='drive the ESP32 over the USB serial cable (firmware env usbver), e.g. COM7, instead of Wi-Fi')
    ap.add_argument('--usb-baud', type=int, default=None, help='usbver serial baud rate (default: dynamics.usbver.DEFAULT_BAUD)')
    ap.add_argument('--weights', type=Path, default=DEFAULT_WEIGHTS)
    ap.add_argument('--pivot-config', type=Path, help='JSON with manual_pivots and/or offsets (4x2 px)')
    ap.add_argument('--autostart', action='store_true', help='dry run only: start as soon as pivots are found')
    ap.add_argument('--reboot-resume-delay', type=float, default=0.,
                    help='seconds after a verified ESP32 reboot before resuming without R. The recorder uses 5 s '
                         'so a hand that pressed EN can leave the toy; on the rig the board restarts by itself, so '
                         'resume at once (stop is still verified first). Use 5 when pressing EN by hand.')
    ap.add_argument('--manual-reboot-resume', action='store_true', help='an ESP32 reboot waits for R')
    ap.add_argument('--en-alert-after', type=float, default=30.,
                    help='seconds of lost communication before the EN alert (firmware self-recovery takes up to ~25 s)')
    ap.add_argument('--threat-gate', action='store_true',
                    help='apply the variant H threat gate (PWM >= 210 only with a cat near/approaching) to any policy')
    ap.add_argument('--opener', action='store_true',
                    help="run the owner's attraction routine first (+0.5, -1, +0.5, -1, +1 laps, stops between)")
    ap.add_argument('--opener-pwm', type=int, default=210, help='opener PWM (an action value; >= 200 by default 210)')
    ap.add_argument('--sample-actions', action='store_true',
                    help='sample policy actions from its distribution instead of the greedy argmax '
                         '(stochastic behaviour policy, for off-policy data collection)')
    ap.add_argument('--periodic-s', type=float, default=None,
                    help='every this many seconds: scripted routine (forward 1 lap, reverse half a lap), then the policy again')
    ap.add_argument('--periodic-pwm', type=int, default=225, help='routine PWM (an action value)')
    ap.add_argument('--absent-s', type=float, default=2.,
                    help='with --opener: no cat detected this long -> stop and wait (detector dropouts are shorter)')
    ap.add_argument('--rewait-s', type=float, default=15.,
                    help='with --opener: still no cat after waiting this long -> run the opener again')
    ap.add_argument('--no-voice', action='store_true', help='beep only; no spoken alerts')
    ap.add_argument('--silent', action='store_true', help='no alert sounds (banner and console only)')
    args = ap.parse_args()
    dry = args.dry_run or args.source is not None

    out = ROOT / 'runs/rl/real' / datetime.now().strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True)
    make_policy, repeat, variant = load_run_policy(args.run)
    # Behaviour probabilities for later off-policy learning (PPO runs only; DQN has no policy distribution).
    run_cfg = json.loads((Path(args.run) / 'config.json').read_text(encoding='utf-8'))
    policy_dist = None
    if run_cfg.get('algo') == 'ppo':
        from rl.ppo import load_policy_dist
        policy_dist = load_policy_dist(Path(args.run) / 'model.pt')
    sample_rng = np.random.default_rng()
    policy = make_policy(0)
    decision_dt = repeat / 15
    pcfg = json.loads(args.pivot_config.read_text(encoding='utf-8')) if args.pivot_config else {}
    pivots = PivotDetector(pcfg.get('manual_pivots'), pcfg.get('offsets'))
    detector = ToyDetector(args.weights)
    camera = CameraWorker(out, camera=args.camera, source=args.source)
    motor = resumer = alerts = runner_log = None
    banner = None
    if not dry:
        from control.esp32_client import ESP32_IP
        from dynamics.alerts import OperatorAlerts, SoundPlayer
        from dynamics.logging import CSVLog, JSONLog
        from dynamics.raw_pwm import RAW_CONTROL_FIELDS, RawPWMMotorWorker
        if args.usbver:
            from functools import partial
            from dynamics.usbver import DEFAULT_BAUD, UsbverClient
            motor = RawPWMMotorWorker(JSONLog(out / 'commands.jsonl'), CSVLog(out / 'controls.csv', RAW_CONTROL_FIELDS),
                                      ip=args.usbver,
                                      client_factory=partial(UsbverClient, baud=args.usb_baud or DEFAULT_BAUD))
            print(f'ESP32 link: USB serial {args.usbver} (usbver)', flush=True)
        else:
            motor = RawPWMMotorWorker(JSONLog(out / 'commands.jsonl'), CSVLog(out / 'controls.csv', RAW_CONTROL_FIELDS),
                                      ip=args.ip or ESP32_IP)
        runner_log = JSONLog(out / 'runner_events.jsonl')
        resumer = RebootResumer(None if args.manual_reboot_resume else args.reboot_resume_delay, runner_log)
        alerts = OperatorAlerts(None if args.silent else SoundPlayer(voice=not args.no_voice),
                                en_after_s=args.en_alert_after, log=runner_log)

    fields = ['k', 't', 'dt', 'capture_lag_s', 'infer_s', 'toy_seen', 'toy_x', 'toy_y',
              *[f'{n}_{c}' for n in CAT_NAMES for c in ('seen', 'x', 'y', 'contact')],
              'action', 'requested_pwm', 'applied_pwm', 'coast_frac', 't_stop', 'reward',
              'r_caught', 'r_speed', 'r_reversal', 'r_stop', 'r_budget', 'r_dodge', 'dodge_d', 'budget_h', 'masked_override', 'motor_state',
              'threat_now', 'fast_allowed', 'opener_segment', 'control', 'frame_t']
    log_f = (out / 'decisions.csv').open('w', newline='', encoding='utf-8')
    log = csv.DictWriter(log_f, fieldnames=fields)
    log.writeheader()
    # Variant H: high speed only while a detected cat is near or approaching (same ThreatGate as training).
    threat_features = variant.upper() in THREAT_VARIANTS

    def fresh_state():
        """Everything the policy remembers: frame history, reward trackers, guard (budget h, dodge d, timers),
        threat gate. Built at the start and again when the motor link comes back (a fresh start)."""
        b = ObservationBuilder(stop_free_no_cat=variant.upper() in STOP_FREE_NO_CAT,
                               stop_feature=variant.upper() not in K_FAMILY)
        r = RewardTracker(variant)  # same reward as training
        # Variant D: same hard limits as training (reversal gap, high-speed budget), from the applied command.
        g = CommandGuard(guard_config(variant)) if variant.upper() in GUARD_VARIANTS else None
        th = ThreatGate() if (threat_features or args.threat_gate) and g is not None else None
        return b, r, g, th

    builder, rewards, guard, threat = fresh_state()
    guard_toy = None
    if args.opener:
        from rl.opener import Opener, OpenerConfig
        opener = Opener(OpenerConfig(pwm=args.opener_pwm))
    else:
        opener = None
    routine, next_routine = None, None
    if args.periodic_s:
        from rl.opener import Opener, OpenerConfig
        routine = Opener(OpenerConfig(segments=((1, 1.), (-1, .5)), pwm=args.periodic_pwm))
        routine.done, next_routine = True, args.periodic_s
    # The routine waits while the toy is moving (a policy dodge in progress): starting it then
    # interrupts the dodge and often reverses at full power right away, which has reset the ESP32.
    ROUTINE_STILL_S = 1.
    last_move_t, routine_deferred_at = -1e9, None
    # With --opener: no cat in view -> stop; still none after rewait_s -> opener again; a cat -> policy.
    last_cat_t, wait_since = None, None
    trans = dict(obs=[], act=[], rew=[], next_obs=[], pi_probs=[], mask=[], behavior_prob=[], control=[], override=[],
                 segment_end=[])
    was_paused, pauses = False, 0
    CONTROL_CODE = {'policy': 0, 'routine': 1, 'opener': 2, 'wait': 3}
    title = 'RL policy | F: start  R: resume hold  Q/Esc: stop'
    H = None
    started, t_start, t_last, next_decision = False, None, None, 0.
    prev_obs = prev_act = prev_info = None
    prev_request, last_toy, k = 0, None, 0
    markers, last_pivot_check = [], 0.
    error = ''
    try:
        camera.start()
        if motor:
            motor.start()
        cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
        while True:
            now = clock()
            packet = camera.get()
            if camera.error:
                raise RuntimeError(camera.error)
            status = motor.snapshot() if motor else {}
            if motor:
                motor.heartbeat(packet[1] if packet else 0.)
                if status.get('fault'):
                    raise RuntimeError(status['fault'])
                if started:
                    resumer.tick(now, status, motor)
                    banner = alerts.update(now, status, resumer)
            if packet is None:
                time.sleep(.005)
                continue
            frame = packet[2]
            # Full-resolution ArUco is slow: run it until the pivots are fixed, then once a second (drift check).
            if H is None or now - last_pivot_check > 1.:
                ready, markers = pivots.update(frame)
                last_pivot_check = now
                if pivots.moved:
                    raise RuntimeError('Pivot markers moved; restart to re-calibrate the plane')
                if ready and H is None:
                    H = plane_homography(pivots.fixed)
                    detector.predict(frame)  # warm-up: the first CUDA inference takes seconds
            key = cv2.waitKey(1) & 255
            if key in (27, ord('q')) or (out / 'STOP').exists():
                break
            if key == ord('r') and motor and started:
                # Manual resume: adopt a new boot after REBOOT_HOLD, otherwise re-verify the held device.
                if status.get('state') == 'REBOOT_HOLD':
                    motor.resume_after_reboot(status.get('recovery_id'))
                else:
                    motor.resume()
                runner_log.write(dict(event='user_resume', t=now, state=status.get('state')))
            if (key in (ord('f'), 13, 10) or (args.autostart and dry)) and H is not None and not started:
                started, t_start = True, now
                next_decision = now
                if motor:
                    motor.arm()
            if started and now >= next_decision:
                next_decision += decision_dt
                t_inf = clock()
                _, objects = detector.predict(frame)
                infer_s = clock() - t_inf
                toy = select_toy(objects, markers)
                toy_xy = to_plane(H, [toy['center']])[0] if toy else None
                if toy_xy is not None:
                    last_toy = toy_xy
                cats = pick_cats(objects)
                cats_xy = {n: to_plane(H, [o['center']])[0] for n, o in cats.items()}
                boxes = {n: plane_box(H, o['xyxy']) for n, o in cats.items()}
                if motor and status.get('state') in WAITING_STATES:
                    # Link down / reboot or control hold: the motor cannot be driven, so the policy neither acts
                    # nor records transitions; when the link is back everything restarts as at the start.
                    t_last = now
                    if not was_paused:
                        was_paused, pauses = True, pauses + 1
                        if trans['segment_end']:
                            trans['segment_end'][-1] = 1
                        prev_obs = prev_act = prev_info = None
                        if runner_log is not None:
                            runner_log.write(dict(event='pause', t=now - t_start, state=status.get('state')))
                    row = dict(k=k, t=round(now - t_start, 4), capture_lag_s=round(now - packet[1], 4), infer_s=round(infer_s, 4),
                               toy_seen=int(toy_xy is not None), toy_x=None if toy_xy is None else round(float(toy_xy[0]), 4),
                               toy_y=None if toy_xy is None else round(float(toy_xy[1]), 4), action=STOP_ACTION,
                               requested_pwm=0, applied_pwm=int(status.get('applied_action', 0)),
                               motor_state=status.get('state', ''), control='paused', frame_t=round(packet[1], 4))
                    for n in CAT_NAMES:
                        xy = cats_xy.get(n)
                        row.update({f'{n}_seen': int(xy is not None), f'{n}_x': None if xy is None else round(float(xy[0]), 4),
                                    f'{n}_y': None if xy is None else round(float(xy[1]), 4)})
                    log.writerow(row)
                    k += 1
                    continue
                if was_paused:
                    was_paused = False
                    builder, rewards, guard, threat = fresh_state()
                    guard_toy, prev_request, t_last = None, 0, None
                    t_run = now - t_start
                    if routine is not None:  # the periodic routine restarts its clock too
                        routine.done, next_routine = True, t_run + args.periodic_s
                        routine_deferred_at = None
                    if opener is not None:  # and the opener runs again, as at the start
                        opener.reset()
                        wait_since, last_cat_t = None, None
                    if runner_log is not None:
                        runner_log.write(dict(event='fresh_start', t=t_run, pauses=pauses))
                applied = int(status.get('applied_action', 0)) if motor else prev_request
                coast = (status.get('remaining_s', 0.) / .2) if motor and status.get('state') == 'REVERSING' else 0.
                dt = decision_dt if t_last is None else now - t_last
                t_last = now
                if builder.frames is None and toy_xy is None:
                    continue  # wait until the toy is seen once
                if guard is not None:
                    moved = 0. if toy_xy is None or guard_toy is None else float(np.linalg.norm(toy_xy - guard_toy))
                    if toy_xy is not None:
                        guard_toy = toy_xy
                    guard.update(applied, moved, dt)
                extra = list(guard.features()) if guard is not None else []
                if threat is not None:
                    threat.update({n: cats_xy.get(n) for n in CAT_NAMES}, last_toy, dt)
                    if threat_features:
                        extra += threat.features()
                obs = builder.update(dt, toy_xy, cats_xy, applied, prev_request, coast, extra)
                reward, parts, contact = rewards.step(now - t_start, dt, last_toy, boxes, applied, builder.t_stop,
                                                      guard.penalty_rate() if guard is not None else 0., guard)
                if prev_obs is not None:
                    trans['obs'].append(prev_obs); trans['act'].append(prev_act)
                    trans['rew'].append(reward); trans['next_obs'].append(obs)
                    for key, v in prev_info.items():
                        trans[key].append(v)
                    trans['segment_end'].append(0)
                mask = guard.mask() if guard is not None else None
                if threat is not None:
                    mask = threat.restrict(mask, guard.request, guard.cfg.fast_pwm)
                opener_seg, control = None, 'policy'
                policy_mask = mask  # the policy's own mask, before a scripted controller clears it
                t_run = now - t_start
                if cats_xy or last_cat_t is None:
                    last_cat_t = t_run  # a cat in view (or the run just started)
                if opener is not None and opener.done:
                    if t_run - last_cat_t >= args.absent_s:
                        if wait_since is None:
                            wait_since = t_run
                            if runner_log is not None:
                                runner_log.write(dict(event='no_cat_wait', t=t_run))
                        if t_run - wait_since >= args.rewait_s:
                            opener.reset()
                            wait_since, last_cat_t = None, t_run
                            if runner_log is not None:
                                runner_log.write(dict(event='opener_repeat', t=t_run))
                    else:
                        wait_since = None
                if applied != 0 or np.linalg.norm(builder.toy_v) > builder.stop_speed:
                    last_move_t = t_run
                if routine is not None and routine.done and t_run >= next_routine:
                    if t_run - last_move_t < ROUTINE_STILL_S:
                        if routine_deferred_at is None:
                            routine_deferred_at = t_run
                            if runner_log is not None:
                                runner_log.write(dict(event='routine_deferred', t=t_run, applied=applied))
                    else:
                        routine.reset()
                        next_routine = t_run + args.periodic_s
                        if runner_log is not None:
                            runner_log.write(dict(event='routine_start', t=t_run, deferred_s=None if routine_deferred_at is None
                                                  else round(t_run - routine_deferred_at, 2)))
                        routine_deferred_at = None
                if routine is not None and not routine.done:
                    control = 'routine'
                    opener_seg = routine.segment
                    action = int(np.flatnonzero(np.asarray(ACTIONS) == routine.step(toy_xy, dt))[0])
                    mask = None
                    if routine.done and guard is not None:
                        guard.h, guard.locked = 0., False  # the routine spends no high-speed budget
                        guard.d = guard.seg = 0.  # ... nor the policy's dodge distance (S): it is not the policy's dodge
                elif opener is not None and opener.done and wait_since is not None:
                    control = 'wait'
                    action = STOP_ACTION  # no cat: stand still (always legal)
                    mask = None
                elif opener is not None and not opener.done:
                    control = 'opener'
                    # Scripted attraction routine; the policy only watches (its frame history fills up).
                    opener_seg = opener.segment
                    action = int(np.flatnonzero(np.asarray(ACTIONS) == opener.step(toy_xy, dt))[0])
                    mask = None
                    if opener.done:
                        if guard is not None:
                            guard.h, guard.locked = 0., False  # as in training: the opener spends no budget
                            guard.d = guard.seg = 0.  # nor dodge distance
                        if runner_log is not None:
                            runner_log.write(dict(event="opener_done", t=now - t_start))
                else:
                    action = policy(obs, mask)
                probs = policy_dist(obs, policy_mask) if policy_dist is not None else None
                behavior_prob = 1.  # greedy policy and scripted controllers are deterministic
                if control == 'policy' and args.sample_actions and probs is not None:
                    action = int(sample_rng.choice(len(probs), p=probs / probs.sum()))
                    behavior_prob = float(probs[action])
                override = mask is not None and not mask[action]
                if override:
                    action = STOP_ACTION  # never send a masked command to the motor
                pwm = int(ACTIONS[action])
                if guard is not None:
                    guard.on_request(pwm)
                if motor:
                    motor.request_action(pwm)
                row = dict(k=k, t=round(now - t_start, 4), dt=round(dt, 4), capture_lag_s=round(now - packet[1], 4),
                           infer_s=round(infer_s, 4),
                           toy_seen=int(toy_xy is not None), toy_x=None if last_toy is None else round(float(last_toy[0]), 4),
                           toy_y=None if last_toy is None else round(float(last_toy[1]), 4),
                           action=action, requested_pwm=pwm, applied_pwm=applied, coast_frac=round(coast, 3),
                           t_stop=round(builder.t_stop, 3), reward=round(reward, 5),
                           budget_h=None if guard is None else round(guard.h, 3), dodge_d=None if guard is None else round(guard.d, 3), masked_override=int(override),
                           motor_state='DRY_RUN' if dry else status.get('state', ''),
                           threat_now=None if threat is None else int(threat.now),
                           fast_allowed=None if threat is None else int(threat.allowed),
                           opener_segment=opener_seg, control=control, frame_t=round(packet[1], 4),  # camera time of the frame decided on
                           **{f'r_{key}': round(v, 5) for key, v in parts.items()})
                for n in CAT_NAMES:
                    xy = cats_xy.get(n)
                    row.update({f'{n}_seen': int(xy is not None), f'{n}_x': None if xy is None else round(float(xy[0]), 4),
                                f'{n}_y': None if xy is None else round(float(xy[1]), 4), f'{n}_contact': int(contact.get(n, False))})
                log.writerow(row)
                prev_obs, prev_act, prev_request, k = obs, action, pwm, k + 1
                prev_info = dict(pi_probs=probs if probs is not None else np.full(len(ACTIONS), np.nan, np.float32),
                                 mask=np.ones(len(ACTIONS), bool) if policy_mask is None else np.asarray(policy_mask, bool),
                                 behavior_prob=behavior_prob, control=CONTROL_CODE[control], override=int(override))
                if now - t_start >= args.seconds:
                    break
            view = cv2.resize(frame, (960, 540))
            msg = ('PIVOTS NOT READY' if H is None else 'F/ENTER: START' if not started
                   else f't={now - t_start:4.1f}s  PWM {prev_request:+d}  {"DRY RUN" if dry else status.get("state", "")}')
            cv2.putText(view, msg, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 255, 255), 2)
            if banner:
                cv2.putText(view, banner, (15, 65), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 255), 2)
            cv2.imshow(title, view)
    except KeyboardInterrupt:
        pass
    except Exception as exc:  # stop the motor first, then report
        error = str(exc)
        print('STOP:', error, flush=True)
    finally:
        if motor:
            motor.request_action(0)
            motor.abort()
            motor.join(5)
        camera.end.set()
        if camera.ident:
            camera.join(10)
        log_f.close()
        cv2.destroyAllWindows()
        if trans['obs']:
            np.savez_compressed(out / 'transitions.npz', obs=np.array(trans['obs'], np.float32),
                                act=np.array(trans['act'], np.int64), rew=np.array(trans['rew'], np.float32),
                                next_obs=np.array(trans['next_obs'], np.float32),
                                done=np.zeros(len(trans['obs']), np.float32),
                                # 1 = last transition before a motor-link pause (or the end of the run): the next
                                # transition starts a fresh history, so do not bootstrap across it (truncation, not done).
                                segment_end=np.r_[trans['segment_end'][:-1], 1].astype(np.int8),
                                # Off-policy extras: pi_probs = the policy's masked distribution at the decision
                                # (pi_old for importance sampling; NaN for DQN runs), mask = its action mask,
                                # behavior_prob = probability of the logged action under what actually chose it
                                # (1 for the greedy policy and scripted control; pi_probs[act] with --sample-actions),
                                # control = 0 policy / 1 routine / 2 opener / 3 wait, override = masked action replaced by stop.
                                pi_probs=np.array(trans['pi_probs'], np.float32), mask=np.array(trans['mask'], bool),
                                behavior_prob=np.array(trans['behavior_prob'], np.float32),
                                control=np.array(trans['control'], np.int8), override=np.array(trans['override'], np.int8),
                                sample_actions=np.array(bool(args.sample_actions)))
        (out / 'config.json').write_text(json.dumps(dict(
            run=str(args.run), reward_variant=variant, dry_run=dry, source=str(args.source) if args.source else None, seconds=args.seconds,
            threat_gate=threat is not None, opener=args.opener, opener_pwm=args.opener_pwm if args.opener else None,
            periodic_s=args.periodic_s, periodic_pwm=args.periodic_pwm if args.periodic_s else None,
            absent_s=args.absent_s if args.opener else None, rewait_s=args.rewait_s if args.opener else None,
            decision_dt=decision_dt, weights=str(args.weights), pivots_px=None if pivots.fixed is None else pivots.fixed.tolist(),
            homography=None if H is None else H.tolist(), decisions=k, transitions=len(trans['obs']), error=error,
            esp_link=None if dry else ('usb:' + args.usbver if args.usbver else 'wifi'),
            esp_reboots=resumer.reboots if resumer else 0, automatic_reboot_resumes=resumer.resumes if resumer else 0),
            indent=2), encoding='utf-8')
        print('saved', out, '| decisions', k, '| transitions', len(trans['obs']), flush=True)


if __name__ == '__main__':
    main()
