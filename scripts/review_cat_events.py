"""Contact strips for visually checking candidate events (review aid only).

usage: python -m scripts.review_cat_events OUT.jpg video:cat:t0:t1 [...]
Each strip: 8 frames evenly spaced in [t0,t1], cropped around the cat's raw
detections; green = cat box, magenta dot = toy.
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'runs/cat_motion_analysis/tracks_raw.csv'


def main():
    out, specs = sys.argv[1], sys.argv[2:]
    det = {}
    with RAW.open(encoding='utf-8') as f:
        for r in csv.DictReader(f):
            det[(int(r['video']), r['cat'], int(r['frame']))] = r
    strips = []
    for spec in specs:
        v, cat, t0, t1 = spec.split(':')
        v, t0, t1 = int(v), float(t0), float(t1)
        cap = cv2.VideoCapture(str(ROOT / 'clean_videos' / f'clean_video_{v}.mp4'))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = [round((t0 + (t1 - t0) * k / 7) * fps) for k in range(8)]
        pts = [det.get((v, cat, i)) for i in range(frames[0], frames[-1] + 1)]
        xs = [float(r['cat_px']) for r in pts if r and r['cat_px']] + [float(r['toy_px']) for r in pts if r and r['toy_px']]
        ys = [float(r['cat_py']) for r in pts if r and r['cat_py']] + [float(r['toy_py']) for r in pts if r and r['toy_py']]
        cx, cy = (np.median(xs), np.median(ys)) if xs else (960, 540)
        half = int(min(540, max(260, (max(xs) - min(xs)) / 2 + 120 if xs else 260, (max(ys) - min(ys)) / 2 + 120 if ys else 260)))
        x0, y0 = int(np.clip(cx - half, 0, 1920 - 2 * half)), int(np.clip(cy - half, 0, 1080 - 2 * half))
        tiles = []
        for i in frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, fr = cap.read()
            if not ok:
                fr = np.zeros((1080, 1920, 3), np.uint8)
            fr = cv2.resize(fr, (1920, 1080), interpolation=cv2.INTER_AREA)
            r = det.get((v, cat, i))
            if r and r['cat_x1']:
                cv2.rectangle(fr, (int(float(r['cat_x1'])), int(float(r['cat_y1']))),
                              (int(float(r['cat_x2'])), int(float(r['cat_y2']))), (0, 220, 0), 3)
            if r and r['toy_px']:
                cv2.circle(fr, (int(float(r['toy_px'])), int(float(r['toy_py']))), 14, (255, 0, 255), 4)
            tile = cv2.resize(fr[y0:y0 + 2 * half, x0:x0 + 2 * half], (240, 240))
            cv2.putText(tile, f'{i / fps:.2f}', (4, 20), 0, .6, (0, 0, 255), 2)
            tiles.append(tile)
        strip = np.hstack(tiles)
        cv2.putText(strip, spec, (4, 236), 0, .55, (255, 255, 0), 2)
        strips.append(strip)
    cv2.imwrite(out, np.vstack(strips))


if __name__ == '__main__':
    main()
