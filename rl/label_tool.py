"""Expert relabelling of real-rig runs (DAgger-style data for imitation learning).

Replays a run's camera video (raw.avi) and lets the operator set, at every decision instant, the
command the toy SHOULD have had. The state is real (real cats, the policy's own logged observation);
only the action label comes from the operator. Labels are sticky: the current command is written to
every decision the playback passes while recording, until another key changes it.

    python -m rl.label_tool runs/rl/real/20261207_193247
    python -m rl.label_tool runs/rl/clips/*            (several in a row: q = next, Esc = stop)

Keys
  <- / ->  or a / d   direction (keeps the speed; from stop starts at 180)
  1..6                speed 180 195 210 225 240 255 (keeps the direction; + if none yet)
  0  or s             stop
  x                   unlabelled (clears decisions while recording)
  r                   recording on / off (off = review without overwriting; any label key turns it on)
  space               pause / play
  , / .               one decision back / forward (forward also labels while recording)
  b / n               3 s back / 5 s forward (no labelling)
  [ / ]               playback speed down / up (0.25x .. 1x)
  l                   jump to 2 s before the next lunge (clips from rl/make_clips.py; red ticks)
  w                   save            q   save, next run      Esc   save and stop

Output in the run directory: labels.csv (all decisions) and labels.npz (labelled ones only:
obs, act = action index, pwm, k, edited). Existing labels are loaded on start.

Draft labels (rl/prelabel.py -> prelabels.csv): if the run has no labels.csv yet, the drafts become
the starting labels and the tool opens in review mode (recording off): play at 1x and press a label
key only where the draft is wrong; that switches recording on (overwrite from here), and `r` hands
back to the draft. Decisions whose label differs from the draft are marked `edited` (white strip
above the timeline).
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from rl.cat_toy_env import loop_progress
from rl.toy_predict import point_at, rollout, unwrap
from scripts.run_cat_toy_sim import ACTIONS

ACTION_ARR = np.asarray(ACTIONS)
SPEEDS = (180, 195, 210, 225, 240, 255)
LEFT, RIGHT = (2424832, 65361), (2555904, 65363)  # waitKeyEx arrow codes (Windows, X11)
DISPLAY_W = 1280
CAT_COLORS = {'reo': (60, 200, 60), 'oz': (40, 160, 230)}


def _f(x):
    return float(x) if x not in ('', None, 'nan') else np.nan


class Run:
    def __init__(self, run_dir):
        self.dir = Path(run_dir)
        self.rows = list(csv.DictReader((self.dir / 'decisions.csv').open(encoding='utf-8')))
        self.n = len(self.rows)
        cfg = json.loads((self.dir / 'config.json').read_text(encoding='utf-8'))
        self.video = Path(cfg['video']) if cfg.get('video') else self.dir / 'raw.avi'  # clips use the source video
        self.H_inv = None if cfg.get('homography') is None else np.linalg.inv(np.asarray(cfg['homography'], float))
        # Width the homography was made at (clips: 1920x1080 even for 4K / 1440p source videos).
        self.image_w = (cfg.get('image_size') or [None])[0]
        self.px_scale = 1.
        frames = list(csv.DictReader((self.dir / 'frames.csv').open(encoding='utf-8')))
        self.frame_t = np.array([float(r['t_capture']) for r in frames])
        self.frame_idx = np.array([int(r['video_index']) for r in frames])
        self.decision_frame = self._align()
        tr = np.load(self.dir / 'transitions.npz')
        obs = np.asarray(tr['obs'])
        # Decision k observed obs[k]; the last decision's observation is the last next_obs.
        self.obs = np.concatenate([obs, tr['next_obs'][-1:]]) if len(obs) == self.n - 1 else obs[:self.n]
        if len(self.obs) != self.n:
            raise ValueError(f'{self.n} decisions but {len(self.obs)} observations in transitions.npz')
        self.model_pwm = np.array([int(r['requested_pwm']) for r in self.rows])
        self.applied = np.array([int(r['applied_pwm'] or 0) for r in self.rows])
        xy = np.array([[_f(r['toy_x']), _f(r['toy_y'])] for r in self.rows])
        self.toy_xy = xy
        self.arc = np.array([loop_progress(p) if np.isfinite(p).all() else np.nan for p in xy])
        self.control = [r.get('control') or 'policy' for r in self.rows]
        self.t = np.array([float(r['t']) for r in self.rows])
        self.lunge = [r.get('lunge') or '' for r in self.rows]  # cat name at a lunge onset (clips)

    def _align(self):
        """Video frame each decision looked at."""
        if 'frame_t' in self.rows[0] and self.rows[0]['frame_t']:
            ft = np.array([_f(r['frame_t']) for r in self.rows])
        else:
            # Older runs: decision 0 is t_start; its first motor request follows within the inference time.
            t0 = None
            cmd = self.dir / 'commands.jsonl'
            if cmd.exists():
                for line in cmd.open(encoding='utf-8'):
                    e = json.loads(line)
                    if e.get('event') == 'action_request':
                        t0 = e['t_request'] - _f(self.rows[0]['infer_s'])
                        break
            if t0 is None:
                raise ValueError('cannot align decisions to video (no frame_t column and no motor requests)')
            ft = np.array([t0 + _f(r['t']) - _f(r['capture_lag_s']) for r in self.rows])
        j = np.clip(np.searchsorted(self.frame_t, ft), 1, len(self.frame_t) - 1)
        j -= (ft - self.frame_t[j - 1]) < (self.frame_t[j] - ft)
        return self.frame_idx[j]

    def predict(self, k, pwm, horizon=1., dt=1 / 30):
        """Arc positions over `horizon` s if `pwm` is held from decision k (None if the toy is unknown)."""
        j = max(0, k - 2)
        if not (np.isfinite(self.arc[k]) and np.isfinite(self.arc[j])) or k == j:
            return None
        v0 = unwrap(self.arc[k] - self.arc[j]) / max(1e-3, self.t[k] - self.t[j])
        last = int(np.sign(next((a for a in self.applied[k::-1] if a), 0)))
        return rollout(self.arc[k], v0, [pwm] * int(round(horizon / dt)), dt, last)

    def plane_to_px(self, xy):
        p = self.H_inv @ np.array([xy[0], xy[1], 1.])
        return p[:2] / p[2] * self.px_scale


class Labeler:
    def __init__(self, run):
        self.run = run
        self.labels = [None] * run.n  # PWM per decision or None
        self.pre = self.load_pre()
        if not self.load() and self.pre is not None:
            self.labels = list(self.pre)  # start from the rule-based draft
        self.direction, self.speed, self.current = 1, 0, None
        # With a draft: review first, recording starts with the first label key.
        self.recording, self.paused, self.rate = self.pre is None, True, .5
        self.k = 0  # next decision to pass

    # --------------------------------------------------------------- storage
    def load(self):
        p = self.run.dir / 'labels.csv'
        if not p.exists():
            return False
        for r in csv.DictReader(p.open(encoding='utf-8')):
            k = int(r['k'])
            if r['label_pwm'] != '' and k < self.run.n:
                self.labels[k] = int(r['label_pwm'])
        return True

    def load_pre(self):
        p = self.run.dir / 'prelabels.csv'
        if not p.exists():
            return None
        pre = [None] * self.run.n
        for r in csv.DictReader(p.open(encoding='utf-8')):
            k = int(r['k'])
            if r['prelabel_pwm'] != '' and k < self.run.n:
                pre[k] = int(r['prelabel_pwm'])
        return pre

    def edited(self, k):
        return self.pre is not None and self.labels[k] != self.pre[k]

    def shown(self, k):
        """Label displayed at decision k: the key being recorded, else the stored one."""
        return self.current if self.recording else self.labels[k]

    def save(self):
        run = self.run
        with (run.dir / 'labels.csv').open('w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['k', 't', 'control', 'model_pwm', 'label_pwm', 'prelabel_pwm'])
            for k in range(run.n):
                pre = None if self.pre is None else self.pre[k]
                w.writerow([k, run.t[k], run.control[k], run.model_pwm[k], '' if self.labels[k] is None else self.labels[k],
                            '' if pre is None else pre])
        ks = np.array([k for k in range(run.n) if self.labels[k] is not None], int)
        pwm = np.array([self.labels[k] for k in ks], int)
        act = np.array([int(np.flatnonzero(ACTION_ARR == p)[0]) for p in pwm], int)
        np.savez(run.dir / 'labels.npz', obs=run.obs[ks] if len(ks) else np.zeros((0, run.obs.shape[1]), np.float32),
                 act=act, pwm=pwm, k=ks, edited=np.array([self.edited(k) for k in ks], bool))
        n_edit = sum(self.edited(k) for k in range(run.n))
        print(f'saved {len(ks)} labelled decisions of {run.n} ({n_edit} differ from the draft) -> {run.dir / "labels.csv"}')

    # ------------------------------------------------------------------ keys
    def key(self, code):
        ch = chr(code) if 0 <= code < 128 else ''
        if code in LEFT or ch == 'a':
            self.direction = -1
            self.speed = self.speed or 1
        elif code in RIGHT or ch == 'd':
            self.direction = 1
            self.speed = self.speed or 1
        elif ch and ch in '123456':
            self.speed = int(ch)
        elif ch in ('0', 's'):
            self.speed = 0
        elif ch == 'x':
            self.current = None
            self.recording = True
            return True
        else:
            return False
        self.current = 0 if self.speed == 0 else self.direction * SPEEDS[self.speed - 1]
        self.recording = True
        return True

    def pass_decisions(self, frame_index):
        """Label every decision whose frame is <= frame_index (playback moving forward)."""
        run = self.run
        while self.k < run.n and run.decision_frame[self.k] <= frame_index:
            if self.recording and run.control[self.k] == 'policy':
                self.labels[self.k] = self.current
            self.k += 1

    # --------------------------------------------------------------- drawing
    def draw(self, frame, vi):
        run = self.run
        k = max(0, self.k - 1)
        row = run.rows[k]
        img = frame.copy()
        u = img.shape[1] / DISPLAY_W  # draw in display-sized strokes
        run.px_scale = img.shape[1] / run.image_w if run.image_w else 1.
        if run.H_inv is not None:
            if row['toy_x'] not in ('', None):
                # Detected this decision: magenta; not detected (last known position held): thin gray.
                seen = row.get('toy_seen', '1') == '1'
                cv2.circle(img, tuple(int(v) for v in run.plane_to_px((_f(row['toy_x']), _f(row['toy_y'])))), int(16 * u),
                           (255, 0, 255) if seen else (150, 150, 150), int((3 if seen else 1) * u))
            # Predicted toy path for 1 s: the current label (bright) and the model's command (dim).
            for pwm, col, w in ((run.model_pwm[k], (140, 140, 140), 2), (self.shown(k), (255, 255, 0), 4)):
                if pwm is None:
                    continue
                path = run.predict(k, pwm)
                if path is None:
                    continue
                pts = np.array([run.plane_to_px(point_at(a)) for a in path[::3]], np.int32)
                cv2.polylines(img, [pts], False, col, int(w * u))
                for q in (.25, .5, .75, 1.):  # time ticks; the 1 s end point is larger
                    p = run.plane_to_px(point_at(path[int(q * len(path)) - 1]))
                    cv2.circle(img, (int(p[0]), int(p[1])), int((4 if q < 1 else 8) * u), col, -1)
            for n, col in CAT_COLORS.items():
                if row.get(f'{n}_seen') == '1':
                    p = run.plane_to_px((_f(row[f'{n}_x']), _f(row[f'{n}_y'])))
                    cv2.circle(img, tuple(int(v) for v in p), int(8 * u), col, -1)
                    cv2.putText(img, n, (int(p[0] + 12 * u), int(p[1])), 0, .8 * u, col, int(2 * u))
        s = DISPLAY_W / img.shape[1]
        img = cv2.resize(img, (DISPLAY_W, int(img.shape[0] * s)))
        h = img.shape[0]
        panel = np.full((150, DISPLAY_W, 3), 24, np.uint8)
        cur = self.shown(k)
        lab = 'unlabelled' if cur is None else f'{cur:+d}'
        col = (150, 150, 150) if cur is None else (80, 220, 80) if cur == 0 else (60, 200, 255) if abs(cur) < 210 else (60, 60, 255)
        cv2.putText(panel, f'LABEL {lab}', (16, 52), 0, 1.4, col, 3)
        mode = 'REC' if self.recording else ('review draft' if self.pre is not None else 'review')
        state = mode + (' | PAUSED' if self.paused else f' | {self.rate:.2f}x')
        cv2.putText(panel, state, (430, 40), 0, .8, (0, 0, 255) if self.recording else (200, 200, 200), 2)
        cv2.putText(panel, f't={run.t[k]:6.1f}s  decision {k}/{run.n}  model {run.model_pwm[k]:+d}  ({run.control[k]})',
                    (430, 75), 0, .6, (220, 220, 220), 1)
        done = sum(l is not None for l in self.labels)
        n_edit = sum(self.edited(i) for i in range(run.n))
        cv2.putText(panel, f'labelled {done}/{run.n}  edited {n_edit}   keys: arrows/a,d dir  1-6 speed  0 stop  x clear  r rec  space play  ,. step  b/n jump  [] speed  w save  q quit',
                    (16, 105), 0, .45, (170, 170, 170), 1)
        # timeline: one column per decision
        bar = np.full((24, run.n, 3), 60, np.uint8)
        for i, l in enumerate(self.labels):
            if run.control[i] != 'policy':
                bar[:, i] = (90, 60, 30)
            elif l is not None:
                bar[:, i] = (80, 200, 80) if l == 0 else (60, 200, 255) if abs(l) < 210 else (60, 60, 255)
        if self.pre is not None:
            for i in range(run.n):
                if self.edited(i):
                    bar[:5, i] = (255, 255, 255)
        bar = cv2.resize(bar, (DISPLAY_W - 32, 24), interpolation=cv2.INTER_NEAREST)
        panel[118:142, 16:DISPLAY_W - 16] = bar
        for i, who in enumerate(run.lunge):
            if who:
                xl = 16 + int((DISPLAY_W - 32) * i / max(1, run.n - 1))
                cv2.line(panel, (xl, 110), (xl, 146), (0, 0, 255), 3)
        if any(run.lunge[max(0, k - 2):k + 3]):
            cv2.putText(panel, 'LUNGE', (1120, 40), 0, 1., (0, 0, 255), 3)
        x = 16 + int((DISPLAY_W - 32) * k / max(1, run.n - 1))
        cv2.line(panel, (x, 114), (x, 146), (255, 255, 255), 2)
        return np.vstack([img, panel])


def label(run_dir, rate):
    """Label one run. Returns False if the operator pressed Esc (stop the whole list)."""
    run = Run(run_dir)
    lab = Labeler(run)
    lab.rate = rate
    cap = cv2.VideoCapture(str(run.video))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    first, last = int(run.decision_frame[0]), int(run.decision_frame[-1])
    vi = first
    cap.set(cv2.CAP_PROP_POS_FRAMES, vi)
    ok, frame = cap.read()
    title = f'label {run.dir.name}'
    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    lab.k = 0
    go_on = True

    def seek(target):
        nonlocal vi, frame, ok
        vi = int(np.clip(target, first, min(last, n_frames - 1)))  # stay inside this run / clip
        cap.set(cv2.CAP_PROP_POS_FRAMES, vi)
        ok, frame = cap.read()
        lab.k = int(np.searchsorted(run.decision_frame, vi, side='right'))

    fps_dt = np.median(np.diff(run.frame_t)) if len(run.frame_t) > 1 else 1 / 30
    try:
        while ok:
            cv2.imshow(title, lab.draw(frame, vi))
            wait = 0 if lab.paused else max(1, int(fps_dt / lab.rate * 1000))
            code = cv2.waitKeyEx(wait)
            if code != -1:
                ch = chr(code) if 0 <= code < 128 else ''
                if lab.key(code):
                    pass  # label command changed
                elif ch == 'q':
                    break
                elif code == 27:  # Esc
                    go_on = False
                    break
                elif ch == ' ':
                    lab.paused = not lab.paused
                elif ch == 'r':
                    # Off: hand back to the stored labels. On: only once a label key has been chosen.
                    lab.recording = not lab.recording and lab.current is not None
                elif ch == 'w':
                    lab.save()
                elif ch == '[':
                    lab.rate = max(.25, lab.rate / 2)
                elif ch == ']':
                    lab.rate = min(1., lab.rate * 2)
                elif ch == 'b':
                    seek(vi - int(3 / fps_dt))
                    continue
                elif ch == 'n':
                    seek(vi + int(5 / fps_dt))
                    continue
                elif ch == 'l':
                    nxt = [i for i, who in enumerate(run.lunge) if who and i > lab.k + 15]
                    if nxt:
                        seek(run.decision_frame[max(0, nxt[0] - 15)])  # 15 decisions = 2 s before
                    continue
                elif ch == ',':
                    k = max(0, lab.k - 2)
                    seek(run.decision_frame[k])
                    continue
                elif ch == '.':
                    if lab.k < run.n:
                        target = int(run.decision_frame[lab.k])
                        while ok and vi < target:
                            ok, frame = cap.read()
                            vi += 1
                        lab.pass_decisions(vi)
                    continue
            if not lab.paused:
                if vi >= last:
                    lab.paused = True  # end of this run / clip
                    continue
                ok2, f2 = cap.read()
                if not ok2:
                    lab.paused = True
                    continue
                frame, vi = f2, vi + 1
                lab.pass_decisions(vi)
    finally:
        lab.save()
        cap.release()
        cv2.destroyAllWindows()
    return go_on


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dirs', type=Path, nargs='+', help='one or more runs / clips; q = next, Esc = stop')
    ap.add_argument('--rate', type=float, default=.5, help='playback speed (0.25..1)')
    args = ap.parse_args()
    for i, d in enumerate(args.run_dirs):
        print(f'[{i + 1}/{len(args.run_dirs)}] {d}')
        if not label(d, args.rate):
            break


if __name__ == '__main__':
    main()
