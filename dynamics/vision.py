import threading
import time

import numpy as np

from .detector import ToyDetector,select_toy
from .logging import CSVLog, JSONLog
from .pivot import PivotDetector
from .state import VelocityEstimator
from .config import clock


OBS_FIELDS = ['episode_id','frame_id','t_capture','t_infer_done','latency_s','skipped_frames',
              'toy_x','toy_y','toy_vx','toy_vy','toy_confidence','toy_detected','velocity_valid',
              'pivots_valid','pivots_moved','observation_valid'] + [f'pivot_{i}_{a}' for i in range(4) for a in ('x','y')]


class VisionWorker(threading.Thread):
    def __init__(self, camera, directory, weights, *, confidence=.35,imgsz=1280,device='0',
                 manual_pivots=None,offsets=None,max_gap=.20,roi=None):
        super().__init__(daemon=True)
        self.camera,self.directory,self.weights = camera,directory,weights
        self.confidence,self.imgsz,self.device = confidence,imgsz,device
        self.pivots = PivotDetector(manual_pivots,offsets)
        self.velocity = VelocityEstimator(max_gap=max_gap)
        self.end,self.ready = threading.Event(),threading.Event()
        self.lock = threading.Lock()
        self.latest = None
        self.error = ''
        self.names = None
        self.roi=roi

    def get(self):
        with self.lock:
            return self.latest

    def run(self):
        observations = CSVLog(self.directory/'observations.csv',OBS_FIELDS)
        details = JSONLog(self.directory/'detections.jsonl')
        last = -1
        try:
            detector = ToyDetector(self.weights,self.confidence,self.imgsz,self.device)
            self.names = detector.names
            self.ready.set()
            while not self.end.is_set():
                packet = self.camera.get()
                if packet is None or packet[0]==last:
                    self.end.wait(.005)
                    continue
                frame_id,timestamp,frame = packet
                skipped = max(0,frame_id-last-1)
                last = frame_id
                pivot_valid,markers = self.pivots.update(frame)
                toy,objects = detector.predict(frame)
                toy = select_toy(objects,markers,self.roi)
                point = None if toy is None else toy['center']
                velocity = self.velocity.update(timestamp,point)
                done = clock()
                valid = toy is not None and velocity is not None and pivot_valid and done-timestamp < .75
                row = {'episode_id':0,'frame_id':frame_id,'t_capture':timestamp,'t_infer_done':done,
                       'latency_s':done-timestamp,'skipped_frames':skipped,
                       'toy_x':point[0] if point is not None else None,
                       'toy_y':point[1] if point is not None else None,
                       'toy_vx':float(velocity[0]) if velocity is not None else None,
                       'toy_vy':float(velocity[1]) if velocity is not None else None,
                       'toy_confidence':toy['confidence'] if toy else None,
                       'toy_detected':toy is not None,'velocity_valid':velocity is not None,
                       'pivots_valid':pivot_valid,'pivots_moved':self.pivots.moved,
                       'observation_valid':valid}
                for i in range(4):
                    for axis,a in enumerate(('x','y')):
                        row[f'pivot_{i}_{a}'] = float(self.pivots.fixed[i,axis]) if self.pivots.fixed is not None else None
                observations.write(row)
                details.write({'frame_id':frame_id,'t_capture':timestamp,'t_infer_done':done,
                               'objects':objects,'markers':markers})
                with self.lock:
                    self.latest = (row,frame,objects,markers)
        except Exception as exc:
            self.error = str(exc)
        finally:
            self.ready.set()
            observations.close()
            details.close()
