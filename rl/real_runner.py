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

from rl.cat_toy_env import CAT_NAMES, VARIANT_C, RewardWeights, bbox_contains, speed_cost
from rl.common import ROOT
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

    def __init__(self, w=None):
        self.w = w or RewardWeights()
        self.last_catch = {n: -9. for n in CAT_NAMES}
        self.last_dir = 0

    def step(self, t, dt, toy_xy, cat_boxes, applied, t_stop):
        w, r = self.w, dict(caught=0., speed=0., reversal=0., stop=0.)
        contact = {}
        for n, box in cat_boxes.items():
            contact[n] = toy_xy is not None and bbox_contains(box, toy_xy, PAD)
            if contact[n]:
                r['caught'] += w.catch_hold * dt
                if t - self.last_catch[n] > 1.:
                    r['caught'] += w.catch_event
                self.last_catch[n] = t
        r['speed'] = w.speed * speed_cost(applied, w.speed_k) * dt
        if applied and int(np.sign(applied)) != self.last_dir:
            if self.last_dir:
                r['reversal'] = w.reversal
            self.last_dir = int(np.sign(applied))
        r['stop'] = min(w.catch_hold, w.stop * max(0., t_stop - w.stop_allow) ** 2) * dt
        return -sum(r.values()), r, contact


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
    ap.add_argument('--weights', type=Path, default=DEFAULT_WEIGHTS)
    ap.add_argument('--pivot-config', type=Path, help='JSON with manual_pivots and/or offsets (4x2 px)')
    ap.add_argument('--autostart', action='store_true', help='dry run only: start as soon as pivots are found')
    args = ap.parse_args()
    dry = args.dry_run or args.source is not None

    out = ROOT / 'runs/rl/real' / datetime.now().strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True)
    make_policy, repeat, variant = load_run_policy(args.run)
    policy = make_policy(0)
    decision_dt = repeat / 15
    pcfg = json.loads(args.pivot_config.read_text(encoding='utf-8')) if args.pivot_config else {}
    pivots = PivotDetector(pcfg.get('manual_pivots'), pcfg.get('offsets'))
    detector = ToyDetector(args.weights)
    camera = CameraWorker(out, camera=args.camera, source=args.source)
    motor = None
    if not dry:
        from control.esp32_client import ESP32_IP
        from dynamics.logging import CSVLog, JSONLog
        from dynamics.raw_pwm import RAW_CONTROL_FIELDS, RawPWMMotorWorker
        motor = RawPWMMotorWorker(JSONLog(out / 'commands.jsonl'), CSVLog(out / 'controls.csv', RAW_CONTROL_FIELDS),
                                  ip=args.ip or ESP32_IP)

    fields = ['k', 't', 'dt', 'capture_lag_s', 'infer_s', 'toy_seen', 'toy_x', 'toy_y',
              *[f'{n}_{c}' for n in CAT_NAMES for c in ('seen', 'x', 'y', 'contact')],
              'action', 'requested_pwm', 'applied_pwm', 'coast_frac', 't_stop', 'reward',
              'r_caught', 'r_speed', 'r_reversal', 'r_stop']
    log_f = (out / 'decisions.csv').open('w', newline='', encoding='utf-8')
    log = csv.DictWriter(log_f, fieldnames=fields)
    log.writeheader()
    builder = ObservationBuilder()
    rewards = RewardTracker(RewardWeights(**VARIANT_C) if variant.upper() == 'C' else None)  # same reward as training
    trans = dict(obs=[], act=[], rew=[], next_obs=[])
    title = 'RL policy | F: start  Q/Esc: stop'
    H = None
    started, t_start, t_last, next_decision = False, None, None, 0.
    prev_obs = prev_act = None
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
                applied = int(status.get('applied_action', 0)) if motor else prev_request
                coast = (status.get('remaining_s', 0.) / .2) if motor and status.get('state') == 'REVERSING' else 0.
                dt = decision_dt if t_last is None else now - t_last
                t_last = now
                if builder.frames is None and toy_xy is None:
                    continue  # wait until the toy is seen once
                obs = builder.update(dt, toy_xy, cats_xy, applied, prev_request, coast)
                reward, parts, contact = rewards.step(now - t_start, dt, last_toy, boxes, applied, builder.t_stop)
                if prev_obs is not None:
                    trans['obs'].append(prev_obs); trans['act'].append(prev_act)
                    trans['rew'].append(reward); trans['next_obs'].append(obs)
                action = policy(obs)
                pwm = int(ACTIONS[action])
                if motor:
                    motor.request_action(pwm)
                row = dict(k=k, t=round(now - t_start, 4), dt=round(dt, 4), capture_lag_s=round(now - packet[1], 4),
                           infer_s=round(infer_s, 4),
                           toy_seen=int(toy_xy is not None), toy_x=None if last_toy is None else round(float(last_toy[0]), 4),
                           toy_y=None if last_toy is None else round(float(last_toy[1]), 4),
                           action=action, requested_pwm=pwm, applied_pwm=applied, coast_frac=round(coast, 3),
                           t_stop=round(builder.t_stop, 3), reward=round(reward, 5),
                           **{f'r_{key}': round(v, 5) for key, v in parts.items()})
                for n in CAT_NAMES:
                    xy = cats_xy.get(n)
                    row.update({f'{n}_seen': int(xy is not None), f'{n}_x': None if xy is None else round(float(xy[0]), 4),
                                f'{n}_y': None if xy is None else round(float(xy[1]), 4), f'{n}_contact': int(contact.get(n, False))})
                log.writerow(row)
                prev_obs, prev_act, prev_request, k = obs, action, pwm, k + 1
                if now - t_start >= args.seconds:
                    break
            view = cv2.resize(frame, (960, 540))
            msg = ('PIVOTS NOT READY' if H is None else 'F/ENTER: START' if not started
                   else f't={now - t_start:4.1f}s  PWM {prev_request:+d}  {"DRY RUN" if dry else status.get("state", "")}')
            cv2.putText(view, msg, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 255, 255), 2)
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
                                done=np.zeros(len(trans['obs']), np.float32))
        (out / 'config.json').write_text(json.dumps(dict(
            run=str(args.run), reward_variant=variant, dry_run=dry, source=str(args.source) if args.source else None, seconds=args.seconds,
            decision_dt=decision_dt, weights=str(args.weights), pivots_px=None if pivots.fixed is None else pivots.fixed.tolist(),
            homography=None if H is None else H.tolist(), decisions=k, transitions=len(trans['obs']), error=error),
            indent=2), encoding='utf-8')
        print('saved', out, '| decisions', k, '| transitions', len(trans['obs']), flush=True)


if __name__ == '__main__':
    main()
