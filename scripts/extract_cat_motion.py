"""Extract per-frame cat + toy tracks for the user's 42 behavior intervals.

Source: clean_videos 1-8 only (user decision: toy-focused extra recordings are
excluded). Every frame, resized to 1920x1080, detector = cat_pose_huge (bbox
only, keypoints ignored). Image points are mapped to the simulator floor plane
with the hand-located pivot homography (pivots -> (.7,.5),(3.2,.5),(3.2,2.3),(.7,2.3)).
Raw detections only; smoothing/segmentation lives in analyze_cat_motion.py.
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/cat_motion_analysis'
PLANE = np.float32([(.7, .5), (3.2, .5), (3.2, 2.3), (.7, 2.3)])
# Hand-located pivot centers at 1920x1080, order TL,TR,BR,BL.
PIVOTS = {
    '1early': [(493, 199), (1075, 20), (1122, 714), (437, 560)],
    '1late': [(496, 190), (1070, 17), (1117, 720), (531, 651)],
    '3': [(487, 195), (1075, 24), (1130, 726), (544, 656)],
    '4': [(472, 204), (1057, 15), (1130, 713), (541, 670)],
    '6': [(458, 243), (1052, 27), (1128, 723), (532, 676)],
}
PRE_S, POST_S = 3.0, 5.0


def pivot_key(video, t):
    if video == 1:
        return '1early' if t < 95 else '1late'  # BL pivot relocated between 90s and 105s
    if video in (3, 4):
        return str(video)
    return '6'  # videos 2,5,6,7,8: visually checked against video 6 pivots


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    intervals = json.loads((ROOT / 'runs/cat_behavior_review/manifest.json').read_text(encoding='utf-8'))
    only = set(sys.argv[1:])
    model = YOLO(str(ROOT / 'runs/pose/cat_pose_huge/weights/best.pt'))
    homs = {k: cv2.getPerspectiveTransform(np.float32(v), PLANE) for k, v in PIVOTS.items()}
    fields = ['interval', 'video', 'cat', 'frame', 't', 'pivot_key',
              'cat_conf', 'cat_x1', 'cat_y1', 'cat_x2', 'cat_y2', 'cat_px', 'cat_py',
              'toy_conf', 'toy_px', 'toy_py', 'toy_n', 'other_px', 'other_py']
    out_path = OUT / 'tracks_raw.csv'
    mode = 'a' if only and out_path.exists() else 'w'
    with out_path.open(mode, newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if mode == 'w':
            writer.writeheader()
        for iv in intervals:
            if only and iv['id'] not in only:
                continue
            cap = cv2.VideoCapture(str(ROOT / 'clean_videos' / f"clean_video_{iv['video']}.mp4"))
            fps = cap.get(cv2.CAP_PROP_FPS)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            first = max(0, round((iv['start_s'] - PRE_S) * fps))
            last = min(total - 1, round((iv['end_s'] + POST_S) * fps))
            cap.set(cv2.CAP_PROP_POS_FRAMES, first)
            prev_toy = prev_cat = None
            other = 'oz' if iv['cat'] == 'reo' else 'reo'
            for idx in range(first, last + 1):
                ok, frame = cap.read()
                if not ok:
                    break
                if frame.shape[1] != 1920:
                    frame = cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_AREA)
                r = model.predict(frame, imgsz=1280, conf=.25, device=0, verbose=False)[0]
                names = [r.names[int(c)] for c in r.boxes.cls]
                xyxy = r.boxes.xyxy.cpu().numpy()
                conf = r.boxes.conf.cpu().numpy()
                t = idx / fps
                row = dict(interval=iv['id'], video=iv['video'], cat=iv['cat'], frame=idx,
                           t=round(t, 4), pivot_key=pivot_key(iv['video'], t))

                def pick(name, prev):
                    ids = [i for i, n in enumerate(names) if n == name]
                    if not ids:
                        return None, 0
                    if prev is not None and len(ids) > 1:
                        centers = [(xyxy[i, :2] + xyxy[i, 2:]) / 2 for i in ids]
                        ids.sort(key=lambda i: np.linalg.norm((xyxy[i, :2] + xyxy[i, 2:]) / 2 - prev) - 200 * conf[i])
                    else:
                        ids.sort(key=lambda i: -conf[i])
                    return ids[0], len(ids)

                ci, _ = pick(iv['cat'], prev_cat)
                if ci is not None:
                    c = (xyxy[ci, :2] + xyxy[ci, 2:]) / 2
                    prev_cat = c
                    row.update(cat_conf=round(float(conf[ci]), 3),
                               **{k: round(float(v), 1) for k, v in zip(('cat_x1', 'cat_y1', 'cat_x2', 'cat_y2'), xyxy[ci])},
                               cat_px=round(float(c[0]), 1), cat_py=round(float(c[1]), 1))
                ti, tn = pick('toy', prev_toy)
                if ti is not None:
                    c = (xyxy[ti, :2] + xyxy[ti, 2:]) / 2
                    prev_toy = c
                    row.update(toy_conf=round(float(conf[ti]), 3), toy_px=round(float(c[0]), 1),
                               toy_py=round(float(c[1]), 1), toy_n=tn)
                oi, _ = pick(other, None)
                if oi is not None:
                    c = (xyxy[oi, :2] + xyxy[oi, 2:]) / 2
                    row.update(other_px=round(float(c[0]), 1), other_py=round(float(c[1]), 1))
                writer.writerow(row)
            cap.release()
            f.flush()
            print(iv['id'], last - first + 1, 'frames', flush=True)
    (OUT / 'homographies.json').write_text(json.dumps(
        dict(image_size=[1920, 1080], plane_points=PLANE.tolist(), pivots=PIVOTS,
             homographies={k: v.tolist() for k, v in homs.items()},
             note='Hand-located pivots; plane units are simulator units, not metres.'),
        indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
