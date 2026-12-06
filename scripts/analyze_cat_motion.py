"""Measure the user's behavior criteria from tracks_raw.csv (no strategy-choice fitting).

Criteria (from the user's own descriptions):
- Continuous pursuit: target kept; slow toy -> path followed with frequent small
  corrections, fast toy -> long straight legs between correction points. Toy speed
  is compared with the cat's NORMAL pursuit speed (lunges excluded).
- Lunge: a separate short burst at the toy that often carries past the point.
- After lunge: pass through / stop / re-track.
- Pursuit end: stop in place or move to an observation spot.
Lost-target CAUSE is never decided here; only co-occurring toy events are logged
(pivot passage, toy turn, toy faster than cat), together with the same events
during pursuit that did NOT end it.
"""
import csv
import json
from collections import defaultdict
from math import atan2, cos, hypot, pi
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/cat_motion_analysis'
FPS = 30.0
GAP_FILL = 6          # frames (0.2s) of linear fill; longer gaps stay missing
HALF = 3              # local linear fit half-window (7 frames)
PIVOT_PLANE = [(.7, .5), (3.2, .5), (3.2, 2.3), (.7, 2.3)]
MAX_SPEED = 6.0
FLOOR = (.25, .15, 3.45, 2.5)  # rough floor area; outside = sofa/tower/edge (parallax)

# Thresholds are analysis choices, reported in summary.json.
TH = dict(lunge_peak=1.6, lunge_rise=1.0, lunge_rise_window=.5, lunge_onset_dist=1.0, lunge_aim_deg=70,
          track_speed=.35, track_dist=1.8, track_align=.3, track_min_s=.6,
          rdp_eps=.06, stop_speed=.2, stop_hold=.5, rest_speed=.15, rest_hold=.8,
          pivot_r=.3, toy_turn_deg=60, retrack_window=1.0)


def wrap(a):
    return (a + pi) % (2 * pi) - pi


def fill(a):
    a = a.copy()
    n = len(a)
    ok = np.isfinite(a)
    i = 0
    while i < n:
        if not ok[i]:
            j = i
            while j < n and not ok[j]:
                j += 1
            if 0 < i and j < n and j - i <= GAP_FILL:
                a[i:j] = np.interp(np.arange(i, j), [i - 1, j], [a[i - 1], a[j]])
            i = j
        else:
            i += 1
    return a


def local_fit(x):
    """Local linear fit -> (smoothed position, velocity per s); NaN if any gap."""
    n = len(x)
    pos = np.full(n, np.nan)
    vel = np.full(n, np.nan)
    tt = np.arange(-HALF, HALF + 1) / FPS
    for i in range(HALF, n - HALF):
        w = x[i - HALF:i + HALF + 1]
        if np.isfinite(w).all():
            vel[i] = (tt * (w - w.mean())).sum() / (tt @ tt)
            pos[i] = w.mean()
    return pos, vel


def hampel(arr, half=3, tol=.2):
    """Drop single-frame box jumps (detector glitches / identity swaps)."""
    arr = arr.copy()
    n = len(arr)
    bad = np.zeros(n, bool)
    for i in range(n):
        w = arr[max(0, i - half):i + half + 1]
        w = w[np.isfinite(w[:, 0])]
        if len(w) >= 3 and np.isfinite(arr[i, 0]) and np.linalg.norm(arr[i] - np.median(w, 0)) > tol:
            bad[i] = True
    arr[bad] = np.nan
    return arr


def project(H, px, py):
    pts = np.stack([px, py], 1).reshape(-1, 1, 2).astype(np.float32)
    out = np.full((len(px), 2), np.nan)
    ok = np.isfinite(px) & np.isfinite(py)
    if ok.any():
        out[ok] = cv2.perspectiveTransform(pts[ok], H).reshape(-1, 2)
    return out


def rdp(points, eps):
    if len(points) < 3:
        return [0, len(points) - 1]
    a, b = points[0], points[-1]
    ab = b - a
    L = np.linalg.norm(ab)
    d = (np.abs(ab[0] * (points[:, 1] - a[1]) - ab[1] * (points[:, 0] - a[0])) / L) if L > 1e-9 else np.linalg.norm(points - a, axis=1)
    k = int(np.argmax(d))
    if d[k] > eps:
        left = rdp(points[:k + 1], eps)
        right = rdp(points[k:], eps)
        return left[:-1] + [i + k for i in right]
    return [0, len(points) - 1]


def runs(mask, min_len=1):
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            if j - i >= min_len:
                out.append((i, j))
            i = j
        else:
            i += 1
    return out


def load():
    homs = json.loads((OUT / 'homographies.json').read_text())['homographies']
    # Overlapping review windows -> merge per (video, cat) into contiguous episodes
    # so one physical event is counted once.
    by_cat = defaultdict(dict)
    with (OUT / 'tracks_raw.csv').open(encoding='utf-8') as f:
        for r in csv.DictReader(f):
            by_cat[(int(r['video']), r['cat'])][int(r['frame'])] = r
    rows = {}
    for (video, cat), frames in by_cat.items():
        idx = sorted(frames)
        start = 0
        for k in range(1, len(idx) + 1):
            if k == len(idx) or idx[k] != idx[k - 1] + 1:
                ep = [frames[i] for i in idx[start:k]]
                rows[f"v{video}_{ep[0]['t'].split('.')[0]}s_{cat}"] = ep
                start = k
    data = {}
    for iv, rs in rows.items():
        g = lambda k: np.array([float(r[k]) if r[k] != '' else np.nan for r in rs])
        t = g('t')
        keys = [r['pivot_key'] for r in rs]
        cat = np.full((len(rs), 2), np.nan)
        toy = np.full((len(rs), 2), np.nan)
        for key in set(keys):
            m = np.array([k == key for k in keys])
            H = np.array(homs[key])
            cat[m] = project(H, g('cat_px')[m], g('cat_py')[m])
            toy[m] = project(H, g('toy_px')[m], g('toy_py')[m])
        d = dict(t=t, cat_name=rs[0]['cat'], video=int(rs[0]['video']), raw_cat=cat, raw_toy=toy,
                 cat_det=np.isfinite(g('cat_px')).mean(), toy_det=np.isfinite(g('toy_px')).mean())
        for name, arr in (('cat', cat), ('toy', toy)):
            arr = hampel(arr)
            fx, fy = fill(arr[:, 0]), fill(arr[:, 1])
            px, vx = local_fit(fx)
            py, vy = local_fit(fy)
            d[name] = np.stack([px, py], 1)
            d[name + '_v'] = np.stack([vx, vy], 1)
            sp = np.hypot(vx, vy)
            # >6 units/s is not a cat on the floor plane: furniture jumps (parallax)
            # or multi-frame box swaps. Drop instead of reporting as a lunge.
            bad = sp > MAX_SPEED
            d[name][bad] = np.nan
            d[name + '_v'][bad] = np.nan
            d[name + '_speed'] = np.where(bad, np.nan, sp)
        c = d['cat']
        d['on_floor'] = (c[:, 0] > FLOOR[0]) & (c[:, 0] < FLOOR[2]) & (c[:, 1] > FLOOR[1]) & (c[:, 1] < FLOOR[3])
        data[iv] = d
    return data


def toy_events(d, i, lookback):
    """Co-occurring toy events in frames [i-lookback, i]."""
    lo = max(0, i - lookback)
    toy, tv = d['toy'][lo:i + 1], d['toy_v'][lo:i + 1]
    ok = np.isfinite(toy[:, 0])
    ev = dict(toy_missing_frac=round(1 - ok.mean(), 2))
    if ok.sum() < 3:
        return ev
    dist_pivot = min(np.min(np.hypot(*(toy[ok] - p).T)) for p in PIVOT_PLANE)
    ev['near_pivot'] = bool(dist_pivot < TH['pivot_r'])
    heads = np.arctan2(tv[ok, 1], tv[ok, 0])
    sp = np.hypot(tv[ok, 0], tv[ok, 1])
    moving = sp > .3
    if moving.sum() >= 2:
        h = heads[moving]
        ev['toy_turn_deg'] = round(float(np.degrees(abs(wrap(h[-1] - h[0])))), 0)
        ev['toy_turn'] = bool(ev['toy_turn_deg'] > TH['toy_turn_deg'])
    ev['toy_speed'] = round(float(np.nanmedian(sp)), 2)
    return ev


def find_lunges(d):
    s, n = d['cat_speed'], len(d['t'])
    w = int(TH['lunge_rise_window'] * FPS)
    out = []
    i = w
    while i < n - 1:
        if np.isfinite(s[i]) and s[i] >= TH['lunge_peak'] and s[i] >= np.nanmax(s[max(0, i - 3):i + 4]):
            seg = s[i - w:i + 1]
            if np.isfinite(seg).sum() > w // 2:
                j0 = i - w + int(np.nanargmin(seg))
                rise = s[i] - s[j0]
                if rise >= TH['lunge_rise']:
                    # onset: last frame before peak below 20% of the rise
                    on = j0
                    for k in range(j0, i):
                        if s[k] <= s[j0] + .2 * rise:
                            on = k
                    # end: speed below half peak, or heading turned > 45 deg
                    h0 = atan2(d['cat_v'][i, 1], d['cat_v'][i, 0])
                    end = i
                    while end < n - 1 and np.isfinite(s[end + 1]) and s[end + 1] > .5 * s[i] and \
                            abs(wrap(atan2(d['cat_v'][end + 1, 1], d['cat_v'][end + 1, 0]) - h0)) < pi / 4:
                        end += 1
                    out.append((on, i, end))
                    i = end + 1
                    continue
        i += 1
    return out


def measure_lunge(d, on, pk, end):
    t, c, cv_, toy = d['t'], d['cat'], d['cat_v'], d['toy']
    r = dict(t_onset=round(t[on], 2), t_peak=round(t[pk], 2), t_end=round(t[end], 2),
             duration=round(t[end] - t[on], 2), onset_speed=round(d['cat_speed'][on], 2),
             peak_speed=round(d['cat_speed'][pk], 2),
             lunge_distance=round(float(np.nansum(d['cat_speed'][on:end + 1]) / FPS), 2),
             on_floor_at_onset=bool(d['on_floor'][on]))
    launch = cv_[pk] / max(np.linalg.norm(cv_[pk]), 1e-9)
    if np.isfinite(toy[on, 0]):
        rel = toy[on] - c[on]
        r['toy_dist_onset'] = round(float(np.linalg.norm(rel)), 2)
        r['aim_err_deg'] = round(float(np.degrees(abs(wrap(atan2(rel[1], rel[0]) - atan2(launch[1], launch[0]))))), 0)
        # how far past the toy's onset position the cat travelled along launch direction
        r['past_toy_onset_pos'] = round(float((c[end] - toy[on]) @ launch), 2)
        r['toy_speed_onset'] = round(float(d['toy_speed'][on]), 2) if np.isfinite(d['toy_speed'][on]) else ''
    dd = np.hypot(*(toy[on:end + 1] - c[on:end + 1]).T)
    if np.isfinite(dd).any():
        r['closest_to_toy'] = round(float(np.nanmin(dd)), 2)
    # after the lunge: coast distance/time to stop, and outcome
    n = len(t)
    k = end
    while k < n - 1 and not (np.isfinite(d['cat_speed'][k]) and d['cat_speed'][k] < TH['stop_speed']):
        k += 1
    stopped = np.isfinite(d['cat_speed'][k]) and d['cat_speed'][k] < TH['stop_speed']
    if stopped:
        r['coast_time'] = round(t[k] - t[end], 2)
        r['coast_distance'] = round(float(np.nansum(d['cat_speed'][end:k + 1]) / FPS), 2)
    outcome = 'unknown'
    hold = int(.3 * FPS)  # visually checked: a brief turn toward the toy is not re-tracking

    def toward(m):
        if not np.isfinite(toy[m, 0]) or not np.isfinite(cv_[m, 0]):
            return False
        rel = toy[m] - c[m]
        sp = np.linalg.norm(cv_[m])
        return sp > .5 and (cv_[m] @ rel) / (sp * max(np.linalg.norm(rel), 1e-9)) > .7 and \
            abs(wrap(atan2(cv_[m, 1], cv_[m, 0]) - atan2(launch[1], launch[0]))) > pi / 6
    for m in range(end, min(n - hold, end + int(TH['retrack_window'] * FPS))):
        if all(toward(k) for k in range(m, m + hold)):
            outcome = 'retrack'
            r['retrack_after'] = round(t[m] - t[end], 2)
            break
    if outcome == 'unknown':
        outcome = 'stop' if stopped and k - end <= TH['retrack_window'] * FPS else 'pass_through'
    r['outcome'] = outcome
    r.update(toy_events(d, end, int(.6 * FPS)))
    return r


def tracking_segments(d, lunge_mask):
    c, cv_, toy, s = d['cat'], d['cat_v'], d['toy'], d['cat_speed']
    rel = toy - c
    dist = np.hypot(rel[:, 0], rel[:, 1])
    align = (cv_ * rel).sum(1) / np.maximum(s * dist, 1e-9)
    m = (s > TH['track_speed']) & (dist < TH['track_dist']) & (align > TH['track_align']) & ~lunge_mask
    m &= np.isfinite(s) & np.isfinite(dist)
    # bridge tiny holes (direction wobble) of <=5 frames
    holes = runs(~m)
    for a, b in holes:
        if 0 < a and b < len(m) and b - a <= 5 and not lunge_mask[a:b].any() and np.isfinite(s[a:b]).all():
            m[a:b] = True
    return [(a, b) for a, b in runs(m, int(TH['track_min_s'] * FPS))]


def measure_track(d, a, b):
    t, c, toy = d['t'], d['cat'][a:b], d['toy']
    cat_len = float(np.nansum(d['cat_speed'][a:b]) / FPS)
    toy_len = float(np.nansum(d['toy_speed'][a:b]) / FPS)
    keep = rdp(c, TH['rdp_eps'])
    legs = np.diff(keep)
    leg_len = [float(np.linalg.norm(c[j] - c[i])) for i, j in zip(keep[:-1], keep[1:])]
    # distance from each cat point to the toy's path over the previous 1.5s
    lag = int(1.5 * FPS)
    off = []
    for i in range(a, b):
        past = toy[max(0, i - lag):i + 1]
        past = past[np.isfinite(past[:, 0])]
        if len(past):
            off.append(float(np.min(np.hypot(*(past - d['cat'][i]).T))))
    return dict(t_start=round(t[a], 2), t_end=round(t[b - 1], 2), duration=round(t[b - 1] - t[a], 2),
                cat_speed_median=round(float(np.nanmedian(d['cat_speed'][a:b])), 2),
                toy_speed_median=round(float(np.nanmedian(d['toy_speed'][a:b])), 2),
                path_ratio_cat_over_toy=round(cat_len / toy_len, 2) if toy_len > .05 else '',
                offset_from_toy_path_median=round(float(np.median(off)), 2) if off else '',
                correction_count=len(keep) - 2,
                leg_time_median=round(float(np.median(legs)) / FPS, 2),
                leg_len_median=round(float(np.median(leg_len)), 2),
                dist_to_toy_median=round(float(np.nanmedian(np.hypot(*(toy[a:b] - d['cat'][a:b]).T))), 2),
                on_floor_frac=round(float(d['on_floor'][a:b].mean()), 2))


def after_end(d, i):
    """Where the cat next rests (speed<rest for rest_hold) after frame i."""
    s, n = d['cat_speed'], len(d['t'])
    hold = int(TH['rest_hold'] * FPS)
    for k in range(i, n - hold):
        w = s[k:k + hold]
        if np.isfinite(w).all() and (w < TH['rest_speed']).all():
            p = d['cat'][k]
            return dict(rest_t=round(d['t'][k] - d['t'][i], 2), rest_x=round(p[0], 2), rest_y=round(p[1], 2),
                        rest_travel=round(float(np.linalg.norm(p - d['cat'][i])), 2), rest_on_floor=bool(d['on_floor'][k]))
    return dict(rest_t='', rest_x='', rest_y='', rest_travel='', rest_on_floor='')


def end_kind(d, b):
    """Is a pursuit segment end a real end? stop / turn_away, else 'gap'."""
    s, n = d['cat_speed'], len(d['t'])
    hold, win = int(TH['stop_hold'] * FPS), int(1.0 * FPS)
    for k in range(b, min(n - hold, b + win)):
        w = s[k:k + hold]
        if np.isfinite(w).all() and (w < TH['stop_speed']).all():
            return 'stop'
    seg = slice(b, min(n, b + hold))
    rel = d['toy'][seg] - d['cat'][seg]
    v = d['cat_v'][seg]
    sp = np.hypot(v[:, 0], v[:, 1])
    al = (v * rel).sum(1) / np.maximum(sp * np.hypot(rel[:, 0], rel[:, 1]), 1e-9)
    if np.isfinite(al).sum() >= hold // 2 and np.nanmean(al) < -.2 and np.nanmean(sp) > TH['track_speed']:
        return 'turn_away_uncertain'  # visually: often swings with a turning toy and keeps chasing
    return 'gap'


def toy_event_frames(d):
    """Frames where the toy enters a pivot zone / turns sharply (0.5s refractory)."""
    toy, tv = d['toy'], d['toy_v']
    n, ref = len(d['t']), int(.5 * FPS)
    near = np.zeros(n, bool)
    for p in PIVOT_PLANE:
        near |= np.hypot(toy[:, 0] - p[0], toy[:, 1] - p[1]) < TH['pivot_r']
    piv, last = [], -ref
    for i in range(1, n):
        if near[i] and not near[i - 1] and i - last >= ref:
            piv.append(i)
            last = i
    turns, last, lag = [], -ref, int(.3 * FPS)
    sp = np.hypot(tv[:, 0], tv[:, 1])
    h = np.arctan2(tv[:, 1], tv[:, 0])
    for i in range(lag, n):
        if sp[i] > .3 and sp[i - lag] > .3 and abs(wrap(h[i] - h[i - lag])) > np.radians(TH['toy_turn_deg']) and i - last >= ref:
            turns.append(i)
            last = i
    return piv, turns


def nearest_spot(x, y, spots):
    if x == '':
        return '', ''
    best = min(spots.items(), key=lambda kv: hypot(kv[1]['position'][0] - x, kv[1]['position'][1] - y))
    return best[0], round(hypot(best[1]['position'][0] - x, best[1]['position'][1] - y), 2)


def q(vals, p):
    v = [x for x in vals if x != '' and x is not None and np.isfinite(x)]
    return round(float(np.percentile(v, p)), 2) if v else None


def stats(vals):
    v = [x for x in vals if x != '' and x is not None and np.isfinite(x)]
    return dict(n=len(v), p10=q(v, 10), median=q(v, 50), p90=q(v, 90)) if v else dict(n=0)


def write_csv(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    data = load()
    spots = json.loads((ROOT / 'cat_sim/observation_spots.json').read_text(encoding='utf-8'))['spots']
    lunges, tracks, ends, coverage, bursts = [], [], [], [], []
    for iv, d in data.items():
        coverage.append(dict(interval=iv, cat=d['cat_name'], frames=len(d['t']),
                             cat_det=round(d['cat_det'], 2), toy_det=round(d['toy_det'], 2)))
        L = []
        mask = np.zeros(len(d['t']), bool)
        for on, pk, end in find_lunges(d):
            r = dict(interval=iv, cat=d['cat_name'], **measure_lunge(d, on, pk, end))
            # Visually checked rule: a lunge is a burst launched AT a nearby toy.
            # Long-range bursts toward the toy are pursuit (cutting) accelerations;
            # bursts away from the toy are unrelated play/jumps.
            dist, aim = r.get('toy_dist_onset'), r.get('aim_err_deg')
            if dist is None or dist > TH['lunge_onset_dist'] or aim > TH['lunge_aim_deg']:
                r['kind'] = 'pursuit_burst' if dist is not None and aim <= TH['lunge_aim_deg'] else 'unrelated_or_unknown'
                bursts.append(r)
                continue
            r['kind'] = 'lunge'
            L.append((on, pk, end))
            mask[on:min(len(mask), end + int(.3 * FPS))] = True
            r.update(after_end(d, end))
            r['rest_spot'], r['rest_spot_dist'] = nearest_spot(r['rest_x'], r['rest_y'], spots)
            lunges.append(r)
        for a, b in tracking_segments(d, mask):
            r = dict(interval=iv, cat=d['cat_name'], **measure_track(d, a, b))
            followed_by_lunge = any(a <= on <= b + int(.3 * FPS) for on, _, _ in L)
            r['ended_by'] = 'lunge' if followed_by_lunge else ('window_end' if b >= len(d['t']) - 40 else end_kind(d, b))
            # toy events during the segment that did NOT end it (control for causes)
            mid = [toy_events(d, i, int(.5 * FPS)) for i in range(a + 15, b - 15, 15)]
            r['pivot_passes_during'] = sum(1 for e in mid if e.get('near_pivot'))
            r['toy_turns_during'] = sum(1 for e in mid if e.get('toy_turn'))
            tracks.append(r)
            if r['ended_by'] == 'stop':
                e = dict(interval=iv, cat=d['cat_name'], t_end=r['t_end'], **toy_events(d, b - 1, int(.7 * FPS)))
                e['toy_faster_than_cat'] = r['toy_speed_median'] > r['cat_speed_median']
                e.update(after_end(d, b - 1))
                e['rest_spot'], e['rest_spot_dist'] = nearest_spot(e['rest_x'], e['rest_y'], spots)
                ends.append(e)
    # Hazard: of toy pivot entries / sharp turns DURING pursuit, how many were
    # followed by a real pursuit end within 1s (vs pursuit continuing)?
    hazard = {c: dict(pivot_entries=0, pivot_then_end=0, toy_turns=0, turn_then_end=0) for c in ('reo', 'oz')}
    for iv, d in data.items():
        segs = [(r['t_start'], r['t_end'], r['ended_by']) for r in tracks if r['interval'] == iv]
        piv, turns = toy_event_frames(d)
        for frames, k_all, k_end in ((piv, 'pivot_entries', 'pivot_then_end'), (turns, 'toy_turns', 'turn_then_end')):
            for i in frames:
                t = d['t'][i]
                for a, b, kind in segs:
                    if a <= t <= b:
                        if b - t > 1.0 and kind == 'window_end':
                            pass
                        hazard[d['cat_name']][k_all] += 1
                        if kind == 'stop' and b - t <= 1.0:
                            hazard[d['cat_name']][k_end] += 1
    # toy speed relative to the cat's NORMAL pursuit speed (lunges excluded)
    normal = {}
    for cat in ('reo', 'oz'):
        sp = [r['cat_speed_median'] for r in tracks if r['cat'] == cat]
        normal[cat] = q(sp, 50)
    for r in tracks:
        r['toy_over_normal_pursuit'] = round(r['toy_speed_median'] / normal[r['cat']], 2) if normal.get(r['cat']) else ''
    write_csv(OUT / 'lunges.csv', lunges)
    write_csv(OUT / 'tracking_segments.csv', tracks)
    write_csv(OUT / 'pursuit_ends.csv', ends)
    write_csv(OUT / 'coverage.csv', coverage)
    write_csv(OUT / 'non_lunge_bursts.csv', bursts)

    summary = dict(units='simulator plane units (pivot rectangle 2.5 x 1.8), seconds', thresholds=TH, hazard_during_pursuit=hazard,
                   normal_pursuit_speed=normal, cats={})
    for cat in ('reo', 'oz'):
        Lc = [r for r in lunges if r['cat'] == cat]
        Tc = [r for r in tracks if r['cat'] == cat]
        Ec = [r for r in ends if r['cat'] == cat]
        bins = {}
        for name, lo, hi in (('toy_slower(<0.7)', 0, .7), ('similar(0.7-1.2)', .7, 1.2), ('toy_faster(>1.2)', 1.2, 99)):
            sel = [r for r in Tc if r['toy_over_normal_pursuit'] != '' and lo <= r['toy_over_normal_pursuit'] < hi]
            bins[name] = dict(segments=len(sel), leg_time=stats([r['leg_time_median'] for r in sel]),
                              leg_len=stats([r['leg_len_median'] for r in sel]),
                              path_ratio=stats([r['path_ratio_cat_over_toy'] for r in sel]),
                              offset_from_toy_path=stats([r['offset_from_toy_path_median'] for r in sel]))
        outcomes = defaultdict(int)
        for r in Lc:
            outcomes[r['outcome']] += 1
        summary['cats'][cat] = dict(
            tracking=dict(segments=len(Tc), ended_by=dict(sorted({k: sum(1 for r in Tc if r['ended_by'] == k) for k in {r['ended_by'] for r in Tc}}.items())), cat_speed=stats([r['cat_speed_median'] for r in Tc]),
                          by_relative_toy_speed=bins),
            lunge=dict(count=len(Lc), onset_speed=stats([r['onset_speed'] for r in Lc]),
                       peak_speed=stats([r['peak_speed'] for r in Lc]), duration=stats([r['duration'] for r in Lc]),
                       distance=stats([r['lunge_distance'] for r in Lc]),
                       toy_dist_onset=stats([r.get('toy_dist_onset', '') for r in Lc]),
                       aim_err_deg=stats([r.get('aim_err_deg', '') for r in Lc]),
                       past_toy_onset_pos=stats([r.get('past_toy_onset_pos', '') for r in Lc]),
                       coast_time=stats([r.get('coast_time', '') for r in Lc]),
                       coast_distance=stats([r.get('coast_distance', '') for r in Lc]),
                       outcomes=dict(outcomes)),
            pursuit_end=dict(count=len(Ec),
                             near_pivot=sum(1 for e in Ec if e.get('near_pivot')),
                             toy_turn=sum(1 for e in Ec if e.get('toy_turn')),
                             toy_faster=sum(1 for e in Ec if e.get('toy_faster_than_cat')),
                             rest_spots=dict(sorted(defaultdict(int, {k: sum(1 for e in Ec if e['rest_spot'] == k) for k in {e['rest_spot'] for e in Ec}}).items())),
                             rest_t=stats([e['rest_t'] for e in Ec])),
            control_events_during_continued_pursuit=dict(
                pivot_checks=sum(r['pivot_passes_during'] for r in Tc),
                toy_turn_checks=sum(r['toy_turns_during'] for r in Tc)))
    (OUT / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
