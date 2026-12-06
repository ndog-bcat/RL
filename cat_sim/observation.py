"""Detector-shaped observations, separate from simulator body/contact geometry."""
import numpy as np

from .bbox import detector_bbox


class PixelObserver:
    def __init__(self, frame_size, plane_to_pixel):
        self.frame_size = tuple(frame_size)
        self.matrix = np.asarray(plane_to_pixel, dtype=float)
        if self.matrix.shape != (3, 3) or not np.isfinite(self.matrix).all():
            raise ValueError('Supply a finite 3x3 plane-to-camera homography')
        if len(self.frame_size) != 2 or min(self.frame_size) <= 0:
            raise ValueError('Expected positive (width,height)')

    def project(self, point):
        p = self.matrix @ np.array((*point, 1.))
        if abs(p[2]) < 1e-12:
            raise ValueError('Point projects to infinity')
        return (p[:2] / p[2]).tolist()

    def cat_object(self, state, identity):
        points = np.array([self.project(p) for p in state['body_corners']])
        low, high = points.min(axis=0), points.max(axis=0)
        center = (low + high) / 2
        half = (high - low) / 2
        w, h = self.frame_size
        low = np.clip(center-half, (0, 0), (w, h))
        high = np.clip(center+half, (0, 0), (w, h))
        if np.any(high <= low):
            return None
        box = detector_bbox([*low, *high], frame_size=self.frame_size)
        return dict(**{'class': identity}, confidence=1.,
                    xyxy=list(box['bbox_xyxy']),
                    center=list(box['bbox_cxcywh'][:2]))


def body_contains(state, point, padding=0.):
    """Geometric contact proxy only; not a fitted paw/catch-success model."""
    if padding < 0:
        raise ValueError('padding must be nonnegative')
    corners = np.asarray(state['body_corners'])
    center = corners.mean(axis=0)
    delta = np.asarray(point) - center
    for edge in (corners[1]-corners[0], corners[3]-corners[0]):
        length = np.linalg.norm(edge)
        if abs(delta @ (edge/length)) > length/2 + padding:
            return False
    return True
