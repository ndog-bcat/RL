"""Calibrate a planar rectangle from four ArUco marker centers; inspect floor coordinates."""
import argparse
from collections import deque
import json
from pathlib import Path
import time

import cv2
import numpy as np

from check_aruco import detectors, detect, open_camera


class FloorMap:
    def __init__(self, width=1.0, height=1.0):
        if not np.isfinite([width, height]).all() or min(width, height) <= 0:
            raise ValueError("Floor dimensions must be positive and finite")
        self.width, self.height = width, height
        self.history = deque(maxlen=15)
        self.matrix = None
        self.reference = None
        self.order = None

    def reset(self):
        self.history.clear()
        self.matrix = self.reference = self.order = None

    def update(self, found):
        selected = {i: [x for x in found if x['id'] == i] for i in range(4)}
        if any(len(selected[i]) != 1 for i in range(4)):
            self.history.clear()
            return False, "Need exactly one of each ID 0,1,2,3"
        points = np.float32([selected[i][0]['center_px'] for i in range(4)])
        if self.matrix is not None:
            drift = np.linalg.norm(points - self.reference, axis=1).max()
            if drift > 8:
                return False, "Camera/markers moved - press C to recalibrate"
            return True, "Floor coordinates ready"
        self.history.append(points)
        if len(self.history) < self.history.maxlen:
            return False, f"Hold markers still: {len(self.history)}/15"
        samples = np.array(self.history)
        stable = np.median(samples, axis=0).astype(np.float32)
        if np.linalg.norm(samples - stable, axis=2).max() > 4:
            return False, "Hold camera and markers still"
        # Clockwise screen order, with the screen's top-left as origin.
        angles = np.arctan2(stable[:, 1] - stable[:, 1].mean(),
                            stable[:, 0] - stable[:, 0].mean())
        order = np.argsort(angles)
        order = np.roll(order, -int(np.argmin(stable[order].sum(axis=1))))
        source = stable[order]
        if not cv2.isContourConvex(source) or abs(cv2.contourArea(source)) < 5000:
            return False, "Spread four markers around a rectangle"
        target = np.float32([[0, 0], [self.width, 0],
                             [self.width, self.height], [0, self.height]])
        self.matrix = cv2.getPerspectiveTransform(source, target)
        self.reference, self.order = stable, order
        return True, "Floor coordinates ready"

    def transform(self, points):
        if self.matrix is None:
            raise ValueError("Floor is not calibrated")
        return cv2.perspectiveTransform(np.float32(points).reshape(1, -1, 2), self.matrix)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--width-cm', type=float)
    parser.add_argument('--height-cm', type=float)
    parser.add_argument('--seconds', type=float, default=0)
    parser.add_argument('--headless', action='store_true')
    args = parser.parse_args()
    if (args.width_cm is None) != (args.height_cm is None):
        parser.error('Supply both --width-cm and --height-cm')
    floor = FloorMap(1 if args.width_cm is None else args.width_cm,
                     1 if args.height_cm is None else args.height_cm)
    units = 'cm' if args.width_cm is not None else 'relative'
    candidates = detectors('DICT_4X4_50')
    cap, frame = open_camera(args.camera, 0, 0, 'msmf')
    output = Path(__file__).resolve().parents[1] / 'runs/floor'
    output.mkdir(parents=True, exist_ok=True)
    title = 'Floor coordinates - C: recalibrate | Q/Esc: quit'
    mouse = [None]
    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_MOUSEMOVE or event == cv2.EVENT_LBUTTONDOWN:
            mouse[0] = (x, y)
    started, last_save = time.monotonic(), 0
    frames = 0
    last_message = None
    try:
        if not args.headless:
            cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
            cv2.setMouseCallback(title, on_mouse)
        while True:
            raw = frame.copy()
            found = detect(frame, candidates)
            valid, message = floor.update(found)
            if message != last_message:
                print(message, flush=True)
                last_message = message
            display = cv2.resize(frame, (1280, 720))
            top = np.zeros((600, 600, 3), np.uint8)
            mapped_mouse = None
            if valid:
                pixel_map = np.diag([599/floor.width, 599/floor.height, 1]) @ floor.matrix
                top = cv2.warpPerspective(raw, pixel_map, (600, 600))
                for step in range(0, 600, 60):
                    cv2.line(top, (step, 0), (step, 599), (100, 160, 100), 1)
                    cv2.line(top, (0, step), (599, step), (100, 160, 100), 1)
                for label, marker_id, point in zip(('TL', 'TR', 'BR', 'BL'), floor.order,
                                                  floor.reference[floor.order]):
                    xy = floor.transform([point])[0]
                    pos = (int(point[0]*1280/frame.shape[1]), int(point[1]*720/frame.shape[0]))
                    cv2.putText(display, f'{label} ID{marker_id} ({xy[0]:.2f},{xy[1]:.2f})',
                                pos, cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 255), 1)
                if mouse[0] is not None:
                    x, y = mouse[0]
                    mapped_mouse = floor.transform([[x*frame.shape[1]/1280, y*frame.shape[0]/720]])[0]
                    cv2.drawMarker(display, (x, y), (255, 255, 0))
                    inside = 0 <= mapped_mouse[0] <= floor.width and 0 <= mapped_mouse[1] <= floor.height
                    text = f'Cursor: X={mapped_mouse[0]:.3f} Y={mapped_mouse[1]:.3f} {units}'
                    if not inside:
                        text += ' (outside rectangle)'
                    cv2.putText(display, text, (15, 85), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 0), 2)
            cv2.putText(display, message, (15, 25), cv2.FONT_HERSHEY_SIMPLEX, .65,
                        (0, 255, 0) if valid else (0, 180, 255), 2)
            cv2.putText(display, f'Units: {units} | C: reset | centers must form a floor rectangle',
                        (15, 52), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 220, 255), 1)
            frames += 1
            now = time.monotonic()
            if now-last_save >= 1:
                state = {'valid': valid, 'message': message, 'units': units,
                         'width': floor.width, 'height': floor.height,
                         'fps': frames/max(now-started, .001),
                         'resolution': [frame.shape[1], frame.shape[0]],
                         'corner_ids_TL_TR_BR_BL': None if floor.order is None else floor.order.tolist(),
                         'marker_centers_px_by_id': None if floor.reference is None else floor.reference.tolist(),
                         'image_to_floor': None if floor.matrix is None else floor.matrix.tolist()}
                (output/'status.json').write_text(json.dumps(state, indent=2), encoding='utf-8')
                cv2.imwrite(str(output/'latest.jpg'), display)
                cv2.imwrite(str(output/'top_view.jpg'), top)
                last_save = now
            if not args.headless:
                cv2.imshow(title, display)
                cv2.imshow('Floor top view (normalized rectangle)', top)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord('q')) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == ord('c'):
                    floor.reset()
            if args.seconds and now-started >= args.seconds:
                break
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError('Camera stopped returning frames')
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
