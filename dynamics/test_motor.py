"""Interactive motor-only test using the existing controller and measured HTTP adapter."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import time

import cv2
import numpy as np

from control.esp32_client import ESP32_IP
from .config import ROOT,clock
from .logging import CSVLog,JSONLog
from .motor import MotorWorker,CONTROL_FIELDS


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ip',default=ESP32_IP)
    args=parser.parse_args()
    directory=ROOT/'runs/dynamics/motor_test'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    directory.mkdir(parents=True)
    events=JSONLog(directory/'commands.jsonl')
    controls=CSVLog(directory/'controls.csv',CONTROL_FIELDS)
    motor=MotorWorker(events,controls,hardware=True,ip=args.ip,require_tracking=False)
    title='Motor only - J reverse / L forward / SPACE stop / Q quit'
    action=0.
    pending=[]
    buttons=[((25,290,220,350),'J: REVERSE','j'),((240,290,435,350),'SPACE: STOP',' '),
             ((455,290,650,350),'L: FORWARD','l')]
    def mouse(event,x,y,flags,param):
        if event==cv2.EVENT_LBUTTONDOWN:
            for (x1,y1,x2,y2),label,key in buttons:
                if x1<=x<=x2 and y1<=y<=y2:
                    pending.append(key)
    cv2.namedWindow(title,cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(title,mouse)
    motor.heartbeat()
    motor.start()
    motor.arm()  # Connect and acknowledge STOP; no movement until user requests it.
    print('Motor-only test:',directory,flush=True)
    print('J reverse / L forward / SPACE stop / Q quit',flush=True)
    try:
        last_save=0.
        while True:
            now=clock()
            motor.heartbeat()
            status=motor.snapshot()
            canvas=np.full((460,900,3),(25,23,20),np.uint8)
            def text(label,x,y,size=.65,color=(220,225,230)):
                cv2.putText(canvas,str(label),(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)
            text('MOTOR ONLY - NO CAMERA REQUIRED',25,35,.8,(100,230,220))
            text(f"State: {status['state']} | {'READY' if status['armed'] else 'CONNECTING / DISARMED'}",25,80)
            text(f'Action requested: {action:+.3f}',25,115)
            text(f"ACK PWM: {status['applied_pwm']} | direction: {status['applied_direction']:+d}",25,150)
            text(f"Transition remaining: {status['remaining_s']:.3f} s",25,185)
            text('Endpoint keys: PWM 255 | reversal: STOP ACK + 200ms',25,225,.58,(0,200,255))
            if status['fault']:
                text('ERROR: '+status['fault'][:90],25,265,.5,(50,80,255))
            for (x1,y1,x2,y2),label,key in buttons:
                cv2.rectangle(canvas,(x1,y1),(x2,y2),(55,60,65),-1)
                text(label,x1+12,y1+37,.6)
            text('Key presets: -255 / 0 / +255 | API: signed PWM 180..255',25,395,.51)
            text('J/A: reverse | L/D: forward | SPACE stop | Q/Esc quit',25,430,.51)
            cv2.imshow(title,canvas)
            if now-last_save>.25:
                (directory/'live_status.json').write_text(json.dumps(dict(status,selected_action=action),indent=2),encoding='utf-8')
                cv2.imwrite(str(directory/'preview.jpg'),canvas)
                last_save=now
            key=cv2.waitKey(10)&255
            if key in (27,ord('q')) or (directory/'STOP').exists() or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1:
                break
            if key!=255:
                pending.append(chr(key))
            while pending:
                pressed=pending.pop(0)
                if pressed==' ':
                    action=0.
                elif pressed in ('j','a'):
                    action=-255
                elif pressed in ('l','d'):
                    action=255
                elif pressed=='f' and not status['fault']:
                    motor.arm()
                    action=0.
                motor.request_action(action)
    finally:
        motor.end.set()
        motor.join(4)
        if not motor.is_alive():
            events.close()
            controls.close()
        cv2.destroyAllWindows()


if __name__=='__main__':
    main()
