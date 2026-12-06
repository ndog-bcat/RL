"""Camera-assisted startup/holding thresholds and PWM speed curve; no movement at launch."""
import argparse
from collections import deque
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import time

import cv2
import numpy as np

from control.esp32_client import ESP32_IP
from .camera import CameraWorker
from .config import DEFAULT_WEIGHTS,ROOT,clock
from .logging import JSONLog
from .pwm_calibrator import PWMCalibrator
from .vision import VisionWorker


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hardware',action='store_true',help='Enable trials only after T/S/H/G')
    parser.add_argument('--ip',default=ESP32_IP)
    parser.add_argument('--camera',type=int,default=0)
    parser.add_argument('--weights',type=Path,default=DEFAULT_WEIGHTS)
    parser.add_argument('--device',default='0')
    parser.add_argument('--imgsz',type=int,default=1280)
    parser.add_argument('--confidence',type=float,default=.5)
    parser.add_argument('--roi',type=float,nargs=4,metavar=('X1','Y1','X2','Y2'))
    parser.add_argument('--start-pwm',type=int,default=100)
    parser.add_argument('--max-pwm',type=int,default=255)
    parser.add_argument('--step',type=int,default=10)
    parser.add_argument('--trial-seconds',type=float,default=2.)
    parser.add_argument('--rest-seconds',type=float,default=2.)
    parser.add_argument('--ignore-first',type=float,default=.25)
    parser.add_argument('--distance-px',type=float,default=20.)
    parser.add_argument('--speed-px-s',type=float,default=20.)
    parser.add_argument('--reversal-delays',type=float,nargs='+',default=[2.,1.,.5,.25,.1,0.],
                        help='Stop-ACK wait seconds to measure, longest first; R starts explicitly')
    parser.add_argument('--confirmations',type=int,default=3)
    parser.add_argument('--no-video',action='store_true')
    parser.add_argument('--source',type=Path)
    parser.add_argument('--seconds',type=float,default=0)
    parser.add_argument('--headless',action='store_true')
    parser.add_argument('--power-note',default='7.4V battery; wiring/voltage must be verified by operator')
    args=parser.parse_args()
    if args.hardware and (args.source or args.headless):
        parser.error('Hardware trials require live interactive camera')
    if args.headless and args.seconds<=0:
        parser.error('--headless requires --seconds')
    if args.roi and (args.roi[0]>=args.roi[2] or args.roi[1]>=args.roi[3]):
        parser.error('ROI must be x1 y1 x2 y2')
    if args.distance_px<=0 or args.speed_px_s<=0:
        parser.error('Motion thresholds must be positive')
    directory=ROOT/'runs/dynamics/pwm_calibration'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    directory.mkdir(parents=True)
    events=JSONLog(directory/'commands.jsonl')
    trials=JSONLog(directory/'trials.jsonl')
    camera=CameraWorker(directory,camera=args.camera,source=args.source,video=not args.no_video)
    vision=VisionWorker(camera,directory,args.weights,confidence=args.confidence,
                        imgsz=args.imgsz,device=args.device,roi=args.roi)
    worker=PWMCalibrator(vision,directory,events,trials,ip=args.ip,start=args.start_pwm,
                         ceiling=args.max_pwm,coarse_step=args.step,trial_seconds=args.trial_seconds,
                         rest_seconds=args.rest_seconds,ignore_first=args.ignore_first,
                         min_distance=args.distance_px,min_speed=args.speed_px_s,
                         confirmations=args.confirmations,hardware=args.hardware,reversal_delays=args.reversal_delays)
    metadata={'mode':'camera_raw_pwm_calibration','hardware':args.hardware,'args':vars(args).copy(),
              'clock':'QPC/perf_counter_ns','started_at':datetime.now().isoformat(),
              'units':'camera px and px/s','no_fixed_startup_pwm':True,
              'motion_is_not_encoder_feedback':True,'electrical_safe_limit_measured':False}
    metadata['args']={k:str(v) if isinstance(v,Path) else v for k,v in metadata['args'].items()}
    (directory/'metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    title='Camera PWM calibration - B baseline / T trial / S scan / SPACE stop / Q quit'
    selected=args.start_pwm
    pending=deque()
    buttons=[((20,770,165,812),'B: BASELINE','b'),((180,770,325,812),'T: ONE TEST','t'),
             ((340,770,500,812),'S: BINARY','s'),((515,770,660,812),'SPACE: STOP',' '),
             ((675,770,790,812),'J: DIR -','j'),((805,770,920,812),'L: DIR +','l')]
    def on_mouse(event,x,y,flags,param):
        if event==cv2.EVENT_LBUTTONDOWN:
            for (x1,y1,x2,y2),label,key in buttons:
                if x1<=x<=x2 and y1<=y<=y2:
                    pending.append(key)
    started=last_save=clock()
    last_issue=''
    try:
        if not args.headless:
            cv2.namedWindow(title,cv2.WINDOW_AUTOSIZE)
            cv2.setMouseCallback(title,on_mouse)
        worker.heartbeat()
        camera.start()
        vision.start()
        worker.start()
        print('Calibration:',directory,flush=True)
        print('B baseline; S binary 100..255; R reversal delays; P apply both-direction results. No automatic tests.',flush=True)
        while True:
            now=clock()
            worker.heartbeat()
            status=worker.snapshot()
            packet=vision.get()
            issue=camera.error or vision.error
            if issue and issue!=last_issue:
                worker.request('stop')
                last_issue=issue
            canvas=np.full((850,1320,3),(25,23,20),np.uint8)
            def text(label,x,y,size=.58,color=(220,225,230)):
                cv2.putText(canvas,str(label),(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)
            text('CAMERA PWM CALIBRATION',20,32,.85,(100,230,220))
            text('RAW PWM / BATTERY-LOAD SPECIFIC' if args.hardware else 'PREVIEW - MOTOR DISABLED',20,60,.6,(0,200,255))
            if packet:
                row,raw,objects,markers=packet
                view=cv2.resize(raw,(900,506))
                sx,sy=900/raw.shape[1],506/raw.shape[0]
                for item in objects:
                    if item['class']!='toy':
                        continue
                    x1,y1,x2,y2=item['xyxy']
                    excluded=item.get('excluded_as_marker') or item.get('excluded_as_roi')
                    color=(100,100,100) if excluded else (0,210,255)
                    cv2.rectangle(view,(int(x1*sx),int(y1*sy)),(int(x2*sx),int(y2*sy)),color,1)
                if args.roi:
                    x1,y1,x2,y2=args.roi
                    cv2.rectangle(view,(int(x1*sx),int(y1*sy)),(int(x2*sx),int(y2*sy)),(255,160,80),1)
                for marker in markers:
                    points=(np.array(marker['corners_px'])*[sx,sy]).astype(np.int32)
                    cv2.polylines(view,[points],True,(0,200,0),1)
                canvas[80:586,:900]=view
                text(f"Toy detected: {row['toy_detected']} | observation age: {now-row['t_capture']:.3f}s",20,610,.55)
            else:
                text('Loading camera and YOLO...',30,300,.8)
            state=status.get('stage','CONNECTING')
            thresholds=status.get('thresholds')
            lines=[f'Stage: {state}',f"Direction: {status.get('direction',1):+d}",
                   f'Selected PWM: {selected}/{args.max_pwm}',f"Applied PWM: {status.get('applied_pwm',0)}",
                   f"Phase left: {status.get('phase_remaining_s',0):.2f}s",
                   f"Rest left: {status.get('rest_remaining_s',0):.2f}s",f"Tests queued: {status.get('jobs_left',0)}",
                   f"Bootstrap: {status.get('bootstrap_pwm')}"]
            if thresholds:
                lines += [f"Displacement > {thresholds['displacement_px']:.1f}px",
                          f"Speed > {thresholds['speed_px_s']:.1f}px/s",'Sustained >=0.30s']
            else:
                lines += ['B: stationary noise baseline']
            for i,line in enumerate(lines):
                text(line,930,95+29*i,.54)
            summary=status.get('summary',{}).get('directions',{})
            for i,direction in enumerate((1,-1)):
                result=summary.get(str(direction),{})
                y=455+i*110
                text(f'Direction {direction:+d}',930,y,.55,(100,230,220))
                text(f"Start min: {result.get('minimum_confirmed_start_pwm')}",930,y+27,.52)
                text(f"Hold min: {result.get('minimum_confirmed_hold_pwm')}",930,y+52,.52)
                text(f"Confirmed moving max: {result.get('highest_confirmed_moving_pwm')}",930,y+77,.46)
            last=status.get('last_result')
            if last:
                verdict='INVALID' if not last['valid'] else ('MOVING' if last['meaningful_motion'] else 'NO SIGNIFICANT MOTION')
                text(f"Last: PWM {last['pwm']} {verdict}",20,642,.58,(0,200,255))
            trial_rows=list(worker.trials)
            speeds=[r.get('median_speed_px_s') or 0 for r in trial_rows if r.get('valid')]
            scale=max(speeds+[1.])
            cv2.line(canvas,(30,735),(890,735),(90,90,90),1)
            for result in trial_rows:
                if result.get('valid') and result.get('median_speed_px_s') is not None:
                    point=(30+int(result['pwm']/255*860),735-int(result['median_speed_px_s']/scale*40))
                    color=(100,230,100) if result['direction']==1 else (255,160,80)
                    cv2.circle(canvas,point,3,color,-1)
            text('PWM 0 .. 255 vs measured speed | green + / blue -',25,758,.46)
            text(status.get('message','Connecting...')[:122],20,670,.51,(0,200,255))
            if issue:
                text(issue[:90],20,700,.5,(0,80,255))
            for (x1,y1,x2,y2),label,key in buttons:
                cv2.rectangle(canvas,(x1,y1),(x2,y2),(55,60,65),-1)
                text(label,x1+8,y1+27,.46)
            text('S: BINARY | R: REVERSAL | P: APPLY | A/D: PWM -/+1 | Z/X: -/+5 | J/L: direction | Q: quit',20,838,.46)
            if now-last_save>.5:
                (directory/'live_status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
                cv2.imwrite(str(directory/'preview.jpg'),canvas)
                last_save=now
            key=255
            if not args.headless:
                cv2.imshow(title,canvas)
                key=cv2.waitKey(10)&255
                if cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1:
                    break
            else:
                time.sleep(.01)
            if key in (27,ord('q')) or (directory/'STOP').exists():
                break
            if key!=255:
                pending.append(chr(key))
            while pending:
                key=pending.popleft()
                if key==' ':
                    worker.request('stop')
                elif key in ('j','l'):
                    worker.request('direction',-1 if key=='j' else 1)
                elif key in ('a','d','z','x'):
                    selected=max(1,min(args.max_pwm,selected+{'a':-1,'d':1,'z':-5,'x':5}[key]))
                    worker.request('select',selected)
                elif key in ('b','t','s','k','h','g','r','p'):
                    worker.request({'b':'baseline','t':'trial','s':'scan','k':'bootstrap',
                                    'h':'holding','g':'hold_scan','r':'reversal','p':'apply'}[key])
            if args.seconds and now-started>=args.seconds:
                break
    finally:
        worker.end.set()
        if worker.ident:
            worker.join(5)
        vision.end.set()
        camera.end.set()
        if vision.ident:
            vision.join(10)
        if camera.ident:
            camera.join(5)
        if not worker.is_alive():
            events.close()
            trials.close()
        metadata.update(ended_at=datetime.now().isoformat(),resolution=camera.resolution,
                        workers_stopped=not any(w.is_alive() for w in (worker,vision,camera)),
                        error=camera.error or vision.error,stage=worker.stage)
        (directory/'metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
        cv2.destroyAllWindows()
    print('Saved calibration:',directory,flush=True)


if __name__=='__main__':
    main()
