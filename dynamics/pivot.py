from collections import deque

import cv2
import numpy as np


class PivotDetector:
    def __init__(self, manual=None, offsets=None, samples=15):
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.adaptiveThreshWinSizeMax = 63
        self.detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), params)
        self.history = deque(maxlen=max(90,samples))
        self.minimum_frames=samples
        self.minimum_hits=5
        self.offsets = np.zeros((4, 2)) if offsets is None else np.asarray(offsets, float)
        if self.offsets.shape != (4, 2) or not np.isfinite(self.offsets).all():
            raise ValueError('Offsets must be four finite [x,y] pairs in camera pixels')
        self.fixed = None if manual is None else np.asarray(manual, float)
        if self.fixed is not None and (self.fixed.shape != (4, 2) or not np.isfinite(self.fixed).all()):
            raise ValueError('Manual pivots must be four finite [x,y] pairs')
        self.manual = manual is not None
        self.moved = False
        self.drift_counts = {i:0 for i in range(4)}

    def update(self, frame):
        corners, ids, _ = self.detector.detectMarkers(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        detected, raw = {}, []
        counts = {}
        if ids is not None:
            for marker_corners, marker_id in zip(corners, ids.flatten()):
                i = int(marker_id)
                if i not in range(4):
                    continue
                counts[i] = counts.get(i, 0)+1
                points = marker_corners.reshape(4, 2)
                detected[i] = points.mean(axis=0)+self.offsets[i]
                raw.append({'id':i, 'corners_px':points.tolist(), 'center_px':points.mean(axis=0).tolist()})
        unique={i:p for i,p in detected.items() if counts[i]==1}
        if self.fixed is None:
            # Stationary references can be established across different frames.
            # Do not demand 15 simultaneous perfect decodes of all four markers.
            self.history.append(unique)
            if len(self.history)>=self.minimum_frames:
                candidates=[]
                for i in range(4):
                    hits=np.array([frame[i] for frame in self.history if i in frame])
                    if len(hits)<self.minimum_hits:
                        break
                    median=np.median(hits,axis=0)
                    if np.max(np.linalg.norm(hits-median,axis=1))>=4:
                        break
                    candidates.append(median)
                if len(candidates)==4:
                    self.fixed=np.array(candidates)
        elif not self.manual:
            # A single blurred corner estimate during motor motion is not drift.
            # Require five consecutive observations of the same displaced marker.
            for i in range(4):
                displaced=i in unique and np.linalg.norm(unique[i]-self.fixed[i])>10
                self.drift_counts[i]=self.drift_counts[i]+1 if displaced else 0
            if any(count>=5 for count in self.drift_counts.values()):
                self.moved = True
        return self.fixed is not None and not self.moved, raw
