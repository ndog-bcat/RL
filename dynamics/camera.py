import threading
import time

import cv2

from .logging import CSVLog
from .config import clock


class CameraWorker(threading.Thread):
    """Latest-frame mailbox; raw recording precedes any detector annotations."""
    def __init__(self, directory, camera=0, source=None, width=0, height=0, fps=30, video=True):
        super().__init__(daemon=True)
        self.directory,self.camera,self.source = directory,camera,source
        self.width,self.height,self.fps,self.video = width,height,fps,video
        self.lock = threading.Lock()
        self.end,self.ready = threading.Event(),threading.Event()
        self.latest = None
        self.error = ''
        self.resolution = None

    def get(self):
        with self.lock:
            return self.latest

    def run(self):
        cap = writer = log = None
        try:
            cap = cv2.VideoCapture(str(self.source)) if self.source else cv2.VideoCapture(self.camera,cv2.CAP_MSMF)
            if not cap.isOpened():
                raise RuntimeError('Cannot open camera/video input')
            if not self.source:
                if self.width and self.height:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH,self.width)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,self.height)
                # Preserve Camo's negotiated output. Setting FPS here can reset a
                # virtual camera's format or produce its unavailable placeholder.
            source_fps = cap.get(cv2.CAP_PROP_FPS)
            if not source_fps or source_fps > 240:
                source_fps = self.fps
            log = CSVLog(self.directory/'frames.csv',
                         ['frame_id','t_capture','t_read_start','t_read_done','source_pts_s','video_index'])
            index = 0
            origin = clock()
            while not self.end.is_set():
                before = clock()
                ok, frame = cap.read()
                after = clock()
                if not ok or frame is None:
                    raise RuntimeError('Input ended or camera read failed')
                if self.resolution is None:
                    h,w = frame.shape[:2]
                    self.resolution = [w,h]
                    if self.video:
                        writer = cv2.VideoWriter(str(self.directory/'raw.avi'),
                                                cv2.VideoWriter_fourcc(*'MJPG'),self.fps,(w,h))
                        if not writer.isOpened():
                            raise RuntimeError('Cannot create raw MJPEG recording')
                    self.ready.set()
                if [frame.shape[1],frame.shape[0]] != self.resolution:
                    raise RuntimeError('Input resolution changed; restart episode')
                pts = index/source_fps if self.source else None
                timestamp = origin+pts if self.source else after
                if self.source:
                    self.end.wait(max(0,timestamp-clock()))
                if writer:
                    writer.write(frame)
                log.write({'frame_id':index,'t_capture':timestamp,'t_read_start':before,
                           't_read_done':after,'source_pts_s':pts,
                           'video_index':index if self.video else None})
                with self.lock:
                    self.latest = (index,timestamp,frame)
                index += 1
        except Exception as exc:
            self.error = str(exc)
        finally:
            self.ready.set()
            if cap:
                cap.release()
            if writer:
                writer.release()
            if log:
                log.close()
