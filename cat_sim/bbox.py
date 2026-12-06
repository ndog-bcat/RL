"""Use the first-class YOLO box output without touching any keypoints."""
from math import isfinite


def detector_bbox(xyxy, *, frame_size=None):
    """Convert a detector's XYXY to center/width/height in the SAME units.

    Pass result.boxes.xyxy[i].tolist() or ToyDetector object['xyxy'].
    Optional frame_size=(width,height) adds YOLO-style normalized CXCYWH.
    This does not infer body direction, floor geometry, gaze, or physical size.
    """
    x1,y1,x2,y2 = (float(v) for v in xyxy)
    if not all(isfinite(v) for v in (x1,y1,x2,y2)) or x2<=x1 or y2<=y1:
        raise ValueError('Expected finite nonempty XYXY box')
    cx,cy,w,h = (x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1
    result = dict(bbox_xyxy=(x1,y1,x2,y2),bbox_cxcywh=(cx,cy,w,h))
    if frame_size is not None:
        fw,fh = frame_size
        if not all(isfinite(v) and v>0 for v in (fw,fh)):
            raise ValueError('Expected positive finite frame width/height')
        result['bbox_cxcywh_normalized'] = (cx/fw,cy/fh,w/fw,h/fh)
    return result
