"""Manual system identification: camera+YOLO+ArUco and independently logged motor FSM."""
import argparse
from collections import deque
from datetime import datetime
import json
from pathlib import Path
import time

import cv2
import numpy as np

from control.esp32_client import ESP32_IP
from control.motor_controller import MotorConfig
from control.actions import ACTION_VALUES, validate_action
from .camera import CameraWorker
from .config import DEFAULT_WEIGHTS,RAW_ROOT,pwm_channels,clock
from .logging import CSVLog,JSONLog
from .motor import MotorWorker,CONTROL_FIELDS
from .vision import VisionWorker

TITLE = 'Measured toy dynamics - SPACE: stop | F: arm | X: disarm | Q: quit'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hardware',action='store_true',help='Enable HTTP control, initially disarmed')
    parser.add_argument('--ip',default=ESP32_IP)
    parser.add_argument('--camera',type=int,default=0)
    parser.add_argument('--source',type=Path)
    parser.add_argument('--weights',type=Path,default=DEFAULT_WEIGHTS)
    parser.add_argument('--device',default='0')
    parser.add_argument('--imgsz',type=int,default=1280)
    parser.add_argument('--confidence',type=float,default=.35)
    parser.add_argument('--roi',type=float,nargs=4,metavar=('X1','Y1','X2','Y2'))
    parser.add_argument('--width',type=int,default=0)
    parser.add_argument('--height',type=int,default=0)
    parser.add_argument('--fps',type=float,default=30)
    parser.add_argument('--seconds',type=float,default=0)
    parser.add_argument('--headless',action='store_true')
    parser.add_argument('--no-video',action='store_true')
    parser.add_argument('--pivot-config',type=Path,help='JSON: manual_pivots and/or offsets, each 4x2 pixels')
    parser.add_argument('--output',type=Path,default=RAW_ROOT)
    args = parser.parse_args()
    if args.hardware and (args.source or args.headless):
        parser.error('Hardware requires live camera and interactive display')
    if args.headless and args.seconds<=0:
        parser.error('--headless requires --seconds > 0')
    if args.fps<=0:
        parser.error('FPS must be positive')
    if args.roi and (args.roi[0]>=args.roi[2] or args.roi[1]>=args.roi[3]):
        parser.error('ROI must be x1 y1 x2 y2')
    config = json.loads(args.pivot_config.read_text(encoding='utf-8')) if args.pivot_config else {}
    directory = args.output/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    directory.mkdir(parents=True,exist_ok=False)
    manifest = {'schema':1,'hardware':args.hardware,'started_at':datetime.now().isoformat(),
                't_origin_monotonic':clock(),'camera':args.camera,'source':str(args.source) if args.source else None,
                'capture_timestamp_semantics':('QPC origin + video frame index/source FPS (replay only)'
                    if args.source else 'QPC host read completion; exposure/virtual-camera delay unmeasured'),
                'clock':'time.perf_counter_ns / QueryPerformanceCounter',
                'camera_delay_offset_s':0.0,'weights':str(args.weights.resolve()),
                'device':args.device,'imgsz':args.imgsz,'confidence':args.confidence,'roi':args.roi,
                'nominal_video_playback_fps':args.fps,'capture_fps_policy':'preserve Camo output',
                'video_recorded':not args.no_video,
                'motor_config':vars(MotorConfig.load()),'pivot_config':config,
                'action_values':list(ACTION_VALUES),'action_range':[-255,255],'action_encoding':'signed_pwm',
                'drive_pwm_range':[180,255],'coordinate_system':'native camera pixels',
                'episode_policy':'one collector run = one episode; do not split frames randomly'}
    (directory/'metadata.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    events = JSONLog(directory/'commands.jsonl')
    controls = CSVLog(directory/'controls.csv',CONTROL_FIELDS)
    motor = MotorWorker(events,controls,hardware=args.hardware,ip=args.ip)
    camera = CameraWorker(directory,args.camera,args.source,args.width,args.height,args.fps,not args.no_video)
    vision = VisionWorker(camera,directory,args.weights,confidence=args.confidence,imgsz=args.imgsz,
                          device=args.device,manual_pivots=config.get('manual_pivots'),offsets=config.get('offsets'),roi=args.roi)
    selected = 0
    slider_sync = False
    pending = deque()
    trace = deque(maxlen=1200)
    previous_frame = -1
    previous_capture = None
    capture_hz = inference_hz = 0.0
    last_status = 0.0
    last_issue = ''
    buttons = [((20,770,175,815),'J: REVERSE','j'),((190,770,345,815),'SPACE: STOP',' '),
               ((360,770,515,815),'L: FORWARD','l'),((530,770,670,815),'F: ARM','f'),
               ((685,770,840,815),'X: DISARM','x')]
    def set_action(value):
        nonlocal selected,slider_sync
        selected = validate_action(value)
        if not args.headless:
            slider_sync=True
            cv2.setTrackbarPos('Signed PWM',TITLE,ACTION_VALUES.index(selected))
            slider_sync=False
        motor.request_action(selected)
    def slider(value):
        nonlocal selected
        if not slider_sync:
            selected = ACTION_VALUES[value]
            motor.request_action(selected)
    def mouse(event,x,y,flags,param):
        if event==cv2.EVENT_LBUTTONDOWN:
            for (x1,y1,x2,y2),label,key in buttons:
                if x1<=x<=x2 and y1<=y<=y2:
                    pending.append(key)
    start = clock()
    print('Episode:',directory,flush=True)
    print('Hardware enabled (DISARMED)' if args.hardware else 'PREVIEW - no HTTP motor commands',flush=True)
    try:
        if not args.headless:
            cv2.namedWindow(TITLE,cv2.WINDOW_AUTOSIZE)
            cv2.createTrackbar('Signed PWM',TITLE,ACTION_VALUES.index(0),len(ACTION_VALUES)-1,slider)
            cv2.setMouseCallback(TITLE,mouse)
        motor.start()
        camera.start()
        vision.start()
        while True:
            now = clock()
            if (directory/'STOP').exists():
                break
            packet = vision.get()
            obs = packet[0] if packet else None
            valid = bool(obs and obs['observation_valid'] and now-obs['t_capture']<.75
                         and not camera.error and not vision.error)
            motor.heartbeat(obs['t_capture'] if valid else None)
            status = motor.snapshot()
            issue=status.get('fault') or camera.error or vision.error
            if issue and issue!=last_issue:
                print('Stopped/invalid:',issue,'(Q to close; restart after resolving)',flush=True)
                last_issue=issue
            canvas = np.full((860,1280,3),(25,23,20),np.uint8)
            def text(label,x,y,scale=.57,color=(220,225,230)):
                cv2.putText(canvas,str(label),(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)
            text('MEASURED TOY DYNAMICS',20,30,.85,(100,230,220))
            text('LIVE HARDWARE / '+('ARMED' if status['armed'] else 'DISARMED') if args.hardware
                 else 'PREVIEW - MOTOR DISABLED',20,58,.63,(0,180,255))
            if packet:
                obs,raw,objects,markers = packet
                view = cv2.resize(raw,(900,506))
                sx,sy = 900/raw.shape[1],506/raw.shape[0]
                for item in objects:
                    x1,y1,x2,y2 = item['xyxy']
                    ignored=item.get('excluded_as_marker',False)
                    color = (40,200,255) if item['class']=='toy' and not ignored else (130,130,130)
                    cv2.rectangle(view,(int(x1*sx),int(y1*sy)),(int(x2*sx),int(y2*sy)),color,1)
                    label='marker' if ignored else item['class']
                    cv2.putText(view,f"{label} {item['confidence']:.2f}",(int(x1*sx),max(15,int(y1*sy)-5)),
                                cv2.FONT_HERSHEY_SIMPLEX,.45,color,1)
                for i in range(4):
                    if obs[f'pivot_{i}_x'] is not None:
                        p=(int(obs[f'pivot_{i}_x']*sx),int(obs[f'pivot_{i}_y']*sy))
                        cv2.circle(view,p,5,(0,255,0),1)
                        cv2.putText(view,f'P{i}',(p[0]+6,p[1]),cv2.FONT_HERSHEY_SIMPLEX,.4,(0,255,0),1)
                for marker in markers:
                    corners=np.asarray(marker['corners_px'])*[sx,sy]
                    cv2.polylines(view,[corners.astype(np.int32)],True,(0,255,0),1)
                    if obs[f"pivot_{marker['id']}_x"] is None:
                        p=tuple(corners[0].astype(int))
                        cv2.putText(view,f"ID {marker['id']}",(p[0],max(15,p[1]-5)),
                                    cv2.FONT_HERSHEY_SIMPLEX,.45,(0,255,0),1)
                if obs['velocity_valid']:
                    p=(int(obs['toy_x']*sx),int(obs['toy_y']*sy))
                    end=(int(p[0]+obs['toy_vx']*sx*.25),int(p[1]+obs['toy_vy']*sy*.25))
                    cv2.arrowedLine(view,p,end,(255,180,40),2)
                canvas[80:586,:900]=view
                speed = float(np.hypot(obs['toy_vx'],obs['toy_vy'])) if obs['velocity_valid'] else None
                a,b = pwm_channels(status['applied_pwm'],status['applied_direction'])
                if obs['frame_id']!=previous_frame:
                    if previous_capture is not None and obs['t_capture']>previous_capture:
                        interval=obs['t_capture']-previous_capture
                        capture_hz=(obs['frame_id']-previous_frame)/interval
                        inference_hz=1/interval
                    trace.append((obs['t_capture'],selected/255,(a-b)/255,speed))
                    previous_frame=obs['frame_id']
                    previous_capture=obs['t_capture']
                lines = [f'Action selected: {selected:+.3f}',f"Action accepted: {status['action']:+.3f}",
                         f'Target PWM: {abs(selected)}',
                         f"FSM: {status['state']}",f"Wait: {status['remaining_s']:.3f} s",
                         f'ACK GPIO A/B: {a} / {b}',f"ACK known: {status['applied_known']}",
                         f'Speed: {speed:.2f} px/s' if speed is not None else 'Speed: unavailable',
                         f"Vx: {obs['toy_vx']:.2f}" if obs['velocity_valid'] else 'Vx: unavailable',
                         f"Vy: {obs['toy_vy']:.2f}" if obs['velocity_valid'] else 'Vy: unavailable',
                         f"Tracking: {'VALID' if valid else 'INVALID'}",
                         f"Latency: {now-obs['t_capture']:.3f} s",f"Confidence: {obs['toy_confidence']}",
                         f"Pivots moved: {obs['pivots_moved']}",'PWM: -255..-180 / 0 / 180..255',
                         f'Capture/infer: {capture_hz:.1f}/{inference_hz:.1f} Hz']
                for i,line in enumerate(lines):
                    text(line,920,90+i*29,.52)
            else:
                text('Loading YOLO and acquiring camera / pivots...',40,280,.8)
            text(('ERROR: '+issue[:105]) if issue else
                 'Endpoint presets: PWM 255 | reversal: STOP ACK + 200ms',20,615,.57,(0,200,255))
            visible=[r for r in trace if now-r[0]<20]
            cv2.line(canvas,(20,694),(890,694),(80,80,80),1)
            for channel,color in ((1,(80,220,140)),(2,(255,170,70))):
                points=np.array([[20+(r[0]-(now-20))*43.5,694-r[channel]*42] for r in visible],np.int32)
                if len(points)>1:
                    cv2.polylines(canvas,[points],False,color,1)
            measured=[r for r in visible if r[3] is not None]
            speed_scale=max([r[3] for r in measured]+[1.])
            speed_points=np.array([[20+(r[0]-(now-20))*43.5,737-r[3]/speed_scale*90] for r in measured],np.int32)
            if len(speed_points)>1:
                cv2.polylines(canvas,[speed_points],False,(230,230,230),1)
            text(f'Speed chart max: {speed_scale:.1f} px/s',920,600,.48)
            text('20s: action (green), ACK signed PWM (blue), measured speed (white; auto scale)',20,752,.48)
            for (x1,y1,x2,y2),label,key in buttons:
                cv2.rectangle(canvas,(x1,y1),(x2,y2),(55,60,65),-1)
                text(label,x1+8,y1+28,.48)
            text('J/A: reverse -255 | SPACE: stop 0 | L/D: forward +255 | Q: quit',20,845,.48)
            if now-last_status>.5:
                (directory/'live_status.json').write_text(json.dumps({'motor':status,'observation':obs,
                     'tracking_valid_now':valid,'selected_action':selected,'wall_time_unix':time.time()},indent=2),encoding='utf-8')
                cv2.imwrite(str(directory/'preview.jpg'),canvas)
                last_status=now
            key=-1
            if not args.headless:
                cv2.imshow(TITLE,canvas)
                key=cv2.waitKey(10)&0xFF
                if cv2.getWindowProperty(TITLE,cv2.WND_PROP_VISIBLE)<1:
                    break
            else:
                time.sleep(.01)
            if key in (27,ord('q')):
                break
            if key not in (-1,255):
                pending.append(chr(key))
            while pending:
                pressed=pending.popleft()
                if pressed=='f':
                    set_action(0)
                    motor.arm()
                elif pressed=='x':
                    set_action(0)
                    motor.disarm()
                elif pressed==' ':
                    set_action(0)
                elif pressed in ('j','a'):
                    set_action(-255)
                elif pressed in ('l','d'):
                    set_action(255)
            if args.seconds and now-start>=args.seconds:
                break
    finally:
        motor.end.set()
        motor.join(timeout=4) if motor.ident else None
        vision.end.set()
        camera.end.set()
        vision.join(timeout=10) if vision.ident else None
        camera.join(timeout=5) if camera.ident else None
        if not motor.is_alive():
            events.close()
            controls.close()
        manifest.update(ended_at=datetime.now().isoformat(),resolution=camera.resolution,
                        model_names=vision.names,pivots_fixed=None if vision.pivots.fixed is None else vision.pivots.fixed.tolist(),
                        input_error=camera.error or vision.error,motor_status=motor.snapshot(),
                        workers_stopped=not any(w.is_alive() for w in (motor,vision,camera)))
        (directory/'metadata.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        cv2.destroyAllWindows()
    print('Saved episode:',directory,flush=True)


if __name__=='__main__':
    main()
