from pathlib import Path

import numpy as np
import cv2


def select_toy(objects, markers=(), roi=None, confidence=0.):
    """Reject YOLO toy boxes centered inside a decoded ArUco marker."""
    toys=[]
    for item in objects:
        if item['class']!='toy':
            continue
        item['excluded_as_confidence']=item['confidence'] < confidence
        point=tuple(float(v) for v in item['center'])
        item['excluded_as_marker']=any(cv2.pointPolygonTest(
            np.asarray(m['corners_px'],np.float32),point,False)>=0 for m in markers)
        item['excluded_as_roi']=bool(roi is not None and not (roi[0]<=point[0]<=roi[2] and roi[1]<=point[1]<=roi[3]))
        if not item['excluded_as_marker'] and not item['excluded_as_roi'] and not item['excluded_as_confidence']:
            toys.append(item)
    return toys[0] if len(toys)==1 else None


class ToyDetector:
    def __init__(self, weights, confidence=.35, imgsz=1280, device='0', opencv_threads=8):
        from ultralytics import YOLO
        if not Path(weights).is_file():
            raise FileNotFoundError(f'YOLO weights missing: {weights}')
        self.model = YOLO(str(weights))
        self.confidence, self.imgsz, self.device = confidence, imgsz, device
        if 'toy' not in self.model.names.values():
            raise ValueError(f'Model has no toy class: {self.model.names}')
        self.names = self.model.names
        # Ultralytics disables OpenCV threading at import. Restore a bounded pool
        # for full-resolution ArUco and recording, which run beside CUDA inference.
        cv2.setNumThreads(opencv_threads)

    def predict(self, frame):
        result = self.model.predict(frame, imgsz=self.imgsz, conf=self.confidence,
                                    device=self.device, verbose=False)[0]
        objects = []
        for i, box in enumerate(result.boxes):
            xyxy = box.xyxy[0].detach().cpu().numpy()
            name = self.names[int(box.cls.item())]
            item = {'class':name, 'confidence':float(box.conf.item()),
                    'xyxy':xyxy.tolist(), 'center':((xyxy[:2]+xyxy[2:])/2).tolist()}
            if result.keypoints is not None:
                item['keypoints'] = result.keypoints.data[i].detach().cpu().tolist()
            objects.append(item)
        # Ambiguous detections are retained but excluded from training/arming.
        toy = select_toy(objects)
        return toy, objects
