"""Snapshot one recording as a held-out validation set, masking camera freezes and interference.

Interference (2026-12-06 21:36 recording: a second toy was waved and the cat was in the room):
  - two or more toy detections in a frame,
  - the single toy detection more than --off-path-px from the toy path seen in --path-session
    (a wrong object taken for the toy),
  - optionally (--cat-px > 0) a cat box (reo/oz) within --cat-px of the toy. Off by default: the
    operator kept the cat off the toy, and remaining cat presence is acceptable noise.
Each flagged frame is masked together with --pad-s seconds on both sides, so model histories never
include or straddle an interference. Camera freezes: exact repeat runs >=3 frames plus 5 frames.

    python -m scripts.prepare_validation_session 20261206_213618_736975
"""
import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from dynamics.config import ROOT
from dynamics.transition_data import load_transition_session

RAW = ROOT/'datasets/dynamics/raw'
REQUIRED = ['metadata.json', 'commands.jsonl', 'schedule.jsonl', 'observations.csv', 'tracks_actions.csv']
CATS = ('reo', 'oz')


def detections(session):
    with (RAW/session/'detections.jsonl').open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def path_distance_map(session, cell=4):
    points = [[o for o in d['objects'] if o['class'] == 'toy'] for d in detections(session)]
    points = np.array([t[0]['center'] for t in points if len(t) == 1])
    mask = np.full((int(points[:, 1].max()) // cell + 64, int(points[:, 0].max()) // cell + 64), 255, np.uint8)
    for x, y in (points / cell).astype(int):
        mask[y, x] = 0
    return cv2.distanceTransform(mask, cv2.DIST_L2, 5) * cell, cell


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('session')
    parser.add_argument('--path-session', default='20261206_181531_108749')
    parser.add_argument('--off-path-px', type=float, default=30.)
    parser.add_argument('--cat-px', type=float, default=0., help='0 disables the cat filter')
    parser.add_argument('--pad-s', type=float, default=1.)
    args = parser.parse_args()
    source = RAW/args.session
    output = ROOT/'datasets/dynamics/train_sets'/f'validation_{args.session}'
    if output.exists():
        raise ValueError(f'Output exists: {output}')
    quality = json.loads((ROOT/f'runs/dynamics/recording_quality_{args.session[:15]}/report.json').read_text())
    if quality['decoded_frames'] != quality['expected_frames'] or quality['decode_failures']:
        raise ValueError('Recording frame count/decode mismatch')
    with (source/'frames.csv').open(newline='') as f:
        times = {int(r['frame_id']): float(r['t_capture']) for r in csv.DictReader(f)}
    distance, cell = path_distance_map(args.path_session)
    flagged = {}
    for d in detections(args.session):
        toys = [o for o in d['objects'] if o['class'] == 'toy']
        reasons = []
        if len(toys) >= 2:
            reasons.append('multiple_toys')
        if len(toys) == 1:
            x, y = toys[0]['center']
            yi, xi = int(y // cell), int(x // cell)
            inside = 0 <= yi < distance.shape[0] and 0 <= xi < distance.shape[1]
            if not inside or distance[yi, xi] > args.off_path_px:
                reasons.append('off_path')
            for cat in (o for o in d['objects'] if args.cat_px > 0 and o['class'] in CATS):
                x0, y0, x1, y1 = cat['xyxy']
                if np.hypot(max(x0 - x, 0, x - x1), max(y0 - y, 0, y - y1)) < args.cat_px:
                    reasons.append('cat_near_toy')
                    break
        if reasons:
            flagged[d['frame_id']] = reasons
    stamps = np.array(sorted(times.items()))
    excluded = set()
    for frame in flagged:
        t = times[frame]
        excluded.update(int(f) for f, s in stamps if t - args.pad_s <= s <= t + args.pad_s)
    freezes = set()
    for start, end, count in quality['exact_repeat_runs']:
        if count >= 3:
            freezes.update(range(int(start), int(end) + 6))
    output.mkdir(parents=True)
    dest = output/args.session
    dest.mkdir()
    provenance = []
    for name in REQUIRED:
        shutil.copy2(source/name, dest/name)
        provenance.append(dict(file=name, sha256=hashlib.sha256((source/name).read_bytes()).hexdigest()))
    (dest/'camera_exclusions.json').write_text(json.dumps(dict(frame_ids=sorted(excluded | freezes)), indent=2))
    _, report = load_transition_session(dest)
    counts = {}
    for reasons in flagged.values():
        for reason in reasons:
            counts[reason] = counts.get(reason, 0) + 1
    summary = dict(session=args.session, purpose='held-out validation', flagged_frames=len(flagged),
                   flag_counts=counts, interference_excluded_frames=len(excluded), freeze_frames=len(freezes),
                   total_frames=len(times), thresholds=vars(args), report=report, provenance=provenance)
    (output/'preparation.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != 'provenance'}, indent=1))
    print('Saved:', output)


if __name__ == '__main__':
    main()
