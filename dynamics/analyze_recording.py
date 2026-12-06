"""Sequential offline YOLO/ArUco analysis using original capture times and HTTP ACKs."""
import argparse
import bisect
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from .config import DEFAULT_WEIGHTS
from .detector import ToyDetector, select_toy
from .logging import CSVLog, JSONLog
from .pivot import PivotDetector
from .state import VelocityEstimator
from .vision import OBS_FIELDS


def communication_uncertainty(events):
    """Intervals end only on a validated status response, never on a motor ACK."""
    recovered = {e['t_start']: e['t_end'] for e in events
                 if e.get('event') == 'communication_recovered'}
    return [(e['t_start'], recovered.get(e['t_start'], float('inf')))
            for e in events if e.get('event') == 'communication_uncertain']


def measurement_windows(schedule_events):
    """Only complete, non-abandoned attempts count as measurements (IDs never reused)."""
    discarded = {e['request_id'] for e in schedule_events
                 if e.get('event') in ('interval_interrupted', 'interval_aborted')}
    starts = {e['request_id']: e['t_ack'] for e in schedule_events
              if e.get('event') == 'interval_started'}
    return [(starts[e['request_id']], e['t']) for e in schedule_events
            if e.get('event') == 'interval_end' and e.get('valid', True)
            and e['request_id'] in starts and e['request_id'] not in discarded]


def invalid_command_after(events, episode_recovery=False):
    # Schema 1/2 recordings preserve their original permanent failure cutoff.
    # Schema 3 logs every held/recovering failure as an explicit uncertainty span.
    faults = [e.get('t_ack', e.get('t', float('inf'))) for e in events
              if e.get('event') in ('fault', 'final_stop_unconfirmed') or
              (not episode_recovery and e.get('event') == 'http'
               and not e.get('success') and not e.get('retryable'))]
    return min(faults, default=float('inf'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episode',type=Path)
    parser.add_argument('--weights',type=Path,default=DEFAULT_WEIGHTS)
    parser.add_argument('--imgsz',type=int,default=1920)
    parser.add_argument('--confidence',type=float,default=.15)
    parser.add_argument('--toy-confidence',type=float,default=None,
                        help='Minimum toy confidence; other classes keep --confidence')
    parser.add_argument('--device',default='0')
    parser.add_argument('--roi',type=float,nargs=4)
    parser.add_argument('--camera-delay',type=float,default=0.)
    args=parser.parse_args()
    if args.toy_confidence is not None and not 0 <= args.toy_confidence <= 1:
        parser.error('--toy-confidence must be between 0 and 1')
    toy_confidence=args.confidence if args.toy_confidence is None else args.toy_confidence
    if toy_confidence < args.confidence:
        parser.error('--toy-confidence cannot be lower than --confidence')
    root=args.episode
    metadata=json.loads((root/'metadata.json').read_text(encoding='utf-8'))
    signed_pwm=metadata.get('action_encoding')=='signed_pwm'
    require_pivots=metadata.get('require_pivots',True)
    if not metadata.get('ended_at') or not metadata.get('workers_stopped'):
        parser.error('Close recording before offline analysis')
    with (root/'frames.csv').open(encoding='utf-8') as file:
        frames=list(csv.DictReader(file))
    if len(frames)<2:
        parser.error('Need at least two recorded video frames')
    events=[json.loads(s) for s in (root/'commands.jsonl').read_text(encoding='utf-8').splitlines() if s]
    commands=sorted([e for e in events if e.get('event')=='http' and e.get('success')
                     and e.get('endpoint') in ('/motor','/stop')],key=lambda e:e['t_ack'])
    acks=[e['t_ack'] for e in commands]
    requests=sorted([e for e in events if e.get('event')=='action_request'],key=lambda e:e['t_request'])
    request_times=[e['t_request'] for e in requests]
    episode_recovery=metadata.get('schema',0)>=3
    invalid_after=invalid_command_after(events,episode_recovery)
    uncertain_intervals=communication_uncertainty(events)
    schedule_path=root/'schedule.jsonl'
    schedule_events=[json.loads(s) for s in schedule_path.read_text(encoding='utf-8').splitlines() if s] if schedule_path.exists() else []
    valid_windows=measurement_windows(schedule_events)
    detector=ToyDetector(args.weights,args.confidence,args.imgsz,args.device)
    pivots=PivotDetector()
    velocity=VelocityEstimator()
    output=CSVLog(root/'observations.csv',OBS_FIELDS)
    tracks=CSVLog(root/'tracks_actions.csv',OBS_FIELDS+['requested_action','acked_action','pwm_a','pwm_b','command_known','command_in_flight','communication_uncertain','measurement_valid'])
    details=JSONLog(root/'detections.jsonl')
    cap=cv2.VideoCapture(str(root/'raw.avi'))
    if not cap.isOpened():
        raise RuntimeError('Cannot open recorded video')
    playback_fps=(len(frames)-1)/(float(frames[-1]['t_capture'])-float(frames[0]['t_capture']))
    writer=cv2.VideoWriter(str(root/'tracked.avi'),cv2.VideoWriter_fourcc(*'MJPG'),
                           playback_fps,(1280,720))
    if not writer.isOpened():
        raise RuntimeError('Cannot create tracked video')
    counts={'frames':0,'toy_detected':0,'valid_observations':0,'command_unknown':0}
    speeds=defaultdict(list)
    try:
        for i,entry in enumerate(frames):
            ok,frame=cap.read()
            if not ok:
                raise RuntimeError(f'Video truncated at frame {i}; timestamp rows={len(frames)}')
            if int(entry['video_index'])!=i:
                raise ValueError('Video frame index and capture log disagree')
            t=float(entry['t_capture'])
            aligned=t-args.camera_delay
            pivot_valid,markers=pivots.update(frame)
            _,objects=detector.predict(frame)
            toy=select_toy(objects,markers,args.roi,confidence=toy_confidence)
            point=toy['center'] if toy else None
            v=velocity.update(t,point)
            valid=toy is not None and v is not None and (pivot_valid or not require_pivots)
            row={'episode_id':0,'frame_id':int(entry['frame_id']),'t_capture':t,
                 't_infer_done':'','latency_s':'','skipped_frames':0,
                 'toy_x':point[0] if point is not None else None,'toy_y':point[1] if point is not None else None,
                 'toy_vx':float(v[0]) if v is not None else None,'toy_vy':float(v[1]) if v is not None else None,
                 'toy_confidence':toy['confidence'] if toy else None,'toy_detected':toy is not None,
                 'velocity_valid':v is not None,'pivots_valid':pivot_valid,'pivots_moved':pivots.moved,
                 'observation_valid':valid}
            for k in range(4):
                for axis,name in enumerate(('x','y')):
                    row[f'pivot_{k}_{name}']=float(pivots.fixed[k,axis]) if pivots.fixed is not None else None
            j=bisect.bisect_right(acks,aligned)-1
            command=commands[j] if j>=0 else None
            uncertain=any(start<=aligned<end for start,end in uncertain_intervals)
            known=command is not None and aligned<invalid_after and not uncertain
            measurement_valid=not episode_recovery or any(start<=aligned<end for start,end in valid_windows)
            # HTTP request/ACK intervals are timing uncertainty, not exact physical switch times.
            inflight=any(e['t_send']<=aligned<e['t_ack'] for e in commands[max(0,j):j+3])
            action=((command['direction']*command['pwm'] if signed_pwm else command['direction'])
                    if known and command['pwm'] else 0 if known else None)
            q=bisect.bisect_right(request_times,aligned)-1
            requested=requests[q]['action'] if q>=0 else 0
            output.write(row)
            tracks.write(dict(row,requested_action=requested,acked_action=action,
                              pwm_a=command['pwm_a'] if known else None,pwm_b=command['pwm_b'] if known else None,
                              command_known=known,command_in_flight=inflight,communication_uncertain=uncertain,
                              measurement_valid=measurement_valid))
            details.write({'frame_id':row['frame_id'],'t_capture':t,'objects':objects,'markers':markers})
            counts['frames']+=1
            counts['toy_detected']+=int(toy is not None)
            counts['valid_observations']+=int(valid)
            counts['command_unknown']+=int(not known)
            if valid and known and not inflight and measurement_valid:
                speeds[action].append(float(np.linalg.norm(v)))
            view=cv2.resize(frame,(1280,720))
            sx,sy=1280/frame.shape[1],720/frame.shape[0]
            if point is not None:
                center=(int(point[0]*sx),int(point[1]*sy))
                cv2.circle(view,center,9,(0,255,255),2)
                if v is not None:
                    cv2.arrowedLine(view,center,(int(center[0]+v[0]*sx*.2),int(center[1]+v[1]*sy*.2)),(0,255,255),2)
            cv2.putText(view,f'frame {i} | t={t-float(frames[0]["t_capture"]):.3f}s | requested={requested} ACK={action}',
                        (15,30),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,255),2)
            cv2.putText(view,f'Tracking valid={valid} | HTTP in flight={inflight}',(15,60),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,255),2)
            writer.write(view)
            if i%100==0:
                print(f'Analyzed {i}/{len(frames)} frames',flush=True)
        extra,_=cap.read()
        if extra:
            raise RuntimeError('Video has frames without timestamps')
    finally:
        cap.release()
        writer.release()
        output.close()
        tracks.close()
        details.close()
    report={'counts':counts,'camera_delay_offset_s':args.camera_delay,
            'confidence':args.confidence,'toy_confidence':toy_confidence,'roi':args.roi,
            'action_encoding':'signed_pwm' if signed_pwm else 'discrete_direction',
            'require_pivots':require_pivots,
            'measurement_filter':'Completed non-abandoned request IDs from schedule.jsonl' if episode_recovery else 'Legacy recording behavior',
            'speed_px_s_by_acked_action':{str(a):{'samples':len(values),'median':float(np.median(values)) if values else None,
                'p10':float(np.quantile(values,.1)) if values else None,'p90':float(np.quantile(values,.9)) if values else None}
                for a,values in speeds.items()},
            'timing':'Original frames.csv capture times; motor application bracketed by HTTP send/ACK. Camera pipeline delay unmeasured.',
            'playback':'Annotated AVI uses average recorded FPS; exact per-frame timing remains in capture timestamps.',
            'annotated_video_fps':playback_fps,
            'interpolation':'None. Missing or ambiguous detections remain invalid.'}
    (root/'offline_analysis.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    metadata.update(offline_analysis_complete=True,offline_weights=str(args.weights),offline_roi=args.roi,
                    offline_confidence=args.confidence,offline_toy_confidence=toy_confidence,
                    coordinate_system='native camera pixels',pivots_fixed=pivots.fixed.tolist() if pivots.fixed is not None else None)
    (root/'metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()
