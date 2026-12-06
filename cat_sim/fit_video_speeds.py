"""Estimate situation-specific speeds from selected real-video bbox centers.

No keypoints, training or tests. Plane mapping is a manual image approximation,
NOT metric calibration. Short, manually selected behavior windows are provisional.
"""
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/cat_speed'
# Hand-located pivot centers at 1920x1080; order TL,TR,BR,BL.
PIVOTS={
    '1early':[(493,199),(1075,20),(1122,714),(437,560)],
    '1late':[(496,190),(1070,17),(1117,720),(531,651)],
    '3':[(487,195),(1075,24),(1130,726),(544,656)],
    '4':[(472,204),(1057,15),(1130,713),(541,670)],
    '6':[(458,243),(1052,27),(1128,723),(532,676)],
}
# video, projection, cat, situation, start, end. No strategy-choice fitting.
WINDOWS=[
    (1,'1early','reo','close',3.5,6.3),
    (1,'1early','reo','close',8.2,10.8),
    (1,'1early','reo','return',22.1,22.5),
    (1,'1late','reo','lunge',217.73,218.07),
    (1,'1late','reo','coast',218.07,219.65),
    (1,'1late','reo','lunge',428.8,429.2),
    (1,'1late','reo','coast',429.7,430.5),
    (3,'3','oz','cut',32.5,37.),
    (3,'3','oz','cut',64.2,69.2),
    (4,'4','oz','close',109.8,114.7),
    (6,'6','oz','lunge',57.6,57.87),
    (6,'6','oz','coast',57.87,58.65),
    (6,'6','oz','lunge',60.75,61.3),
    (6,'6','oz','coast',61.3,61.8),
    (6,'6','reo','return',68.5,68.85),
]


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    model=YOLO(str(ROOT/'runs/pose/cat_pose_huge/weights/best.pt'))
    rows=[]
    clip_stats=[]
    mapping={}
    for video,key,cat,situation,start,end in WINDOWS:
        H=cv2.getPerspectiveTransform(np.float32(PIVOTS[key]),np.float32([(.7,.5),(3.2,.5),(3.2,2.3),(.7,2.3)]))
        mapping[key]=H.tolist()
        cap=cv2.VideoCapture(str(ROOT/'clean_videos'/f'clean_video_{video}.mp4'))
        fps=cap.get(cv2.CAP_PROP_FPS)
        stride=1 if end-start<.8 else 2
        first,last=round(start*fps),round(end*fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES,first)
        samples=[]
        clip=f'v{video}_{start}_{end}_{cat}_{situation}'
        for idx in range(first,last+1):
            ok,frame=cap.read()
            if not ok: break
            if (idx-first)%stride: continue
            frame=cv2.resize(frame,(1920,1080),interpolation=cv2.INTER_AREA)
            result=model.predict(frame,imgsz=1280,conf=.45,device=0,verbose=False)[0]
            boxes=[box for box in result.boxes if result.names[int(box.cls.item())]==cat]
            if len(boxes)!=1:
                samples.append(None)
                continue
            box=boxes[0]
            xyxy=box.xyxy[0].cpu().numpy()
            center=(xyxy[:2]+xyxy[2:])/2
            point=cv2.perspectiveTransform(center.reshape(1,1,2),H).reshape(2)
            sample=dict(clip=clip,video=video,cat=cat,situation=situation,t=idx/fps,
                        image_x=float(center[0]),image_y=float(center[1]),
                        x=float(point[0]),y=float(point[1]),confidence=float(box.conf.item()),
                        speed='',vx='',vy='')
            samples.append(sample)
            if idx==first:
                a,b,c,d=map(int,xyxy)
                cv2.rectangle(frame,(a,b),(c,d),(0,230,100),3)
                for px,py in PIVOTS[key]: cv2.circle(frame,(px,py),10,(0,0,255),2)
                cv2.imwrite(str(OUT/f'{clip}.jpg'),frame)
        cap.release()
        # Local linear fit suppresses bbox jitter; never bridge missing frames.
        for i in range(2,len(samples)-2):
            chunk=samples[i-2:i+3]
            if any(r is None for r in chunk): continue
            times=np.array([r['t'] for r in chunk]);times-=times.mean()
            pos=np.array([[r['x'],r['y']] for r in chunk])
            velocity=(times[:,None]*pos).sum(axis=0)/(times@times)
            samples[i].update(vx=float(velocity[0]),vy=float(velocity[1]),speed=float(np.linalg.norm(velocity)))
        good=[r for r in samples if r is not None]
        speeds=[r['speed'] for r in good if r['speed']!='']
        clip_stats.append(dict(clip=clip,frames=len(samples),detected=len(good),velocity_samples=len(speeds),speed_median=float(np.median(speeds)) if speeds else None))
        rows.extend(good)
        print(clip,len(good),'detections',flush=True)
    with (OUT/'bbox_motion.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    stats={}
    for cat in ('reo','oz'):
        stats[cat]={}
        for situation in ('close','cut','lunge','coast','return'):
            values=[r['speed'] for r in rows if r['cat']==cat and r['situation']==situation and r['speed']!='']
            if values:
                stats[cat][situation]=dict(n=len(values),median=float(np.median(values)),p10=float(np.percentile(values,10)),p90=float(np.percentile(values,90)),clips=sum(c['velocity_samples']>0 and c['clip'].endswith(f'_{cat}_{situation}') for c in clip_stats))
    report=dict(status='provisional_bbox_video_plane_estimate',calibrated=False,units='simulation plane units / second; horizontal pivot span=2.5, vertical span=1.8',
        weights='runs/pose/cat_pose_huge/weights/best.pt',keypoints_used=False,
        caveats=['Manual approximate pivot positions and behavior window boundaries.','Not metric: actual floor dimensions unknown.','BBox center is elevated/deforms with pose; projection has parallax and jitter.','Clips and frames are correlated; n is not independent trial count.','No paired toy-speed measurement or fitted strategy-choice probabilities.','Sparse lunge/coast/return windows are descriptive; do not auto-fit braking or acceleration from these alone.'],
        image_size=[1920,1080],pivots=PIVOTS,homographies=mapping,windows=WINDOWS,clip_stats=clip_stats,stats=stats)
    (OUT/'speed_estimates.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    from .video_profiles import save_profiles
    save_profiles(OUT/'speed_estimates.json')
    print(json.dumps(stats),flush=True)


if __name__=='__main__': main()
