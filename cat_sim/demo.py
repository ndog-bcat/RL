"""Render four synthetic scenarios; does not use hardware or trained toy models."""
import argparse
import csv
import json
from dataclasses import replace
from math import cos
from pathlib import Path

import cv2
import numpy as np

from .model import CatConfig, CatSimulator, ToyMotion
from .observation import PixelObserver, body_contains


def path_point(distance):
    corners = ((.7,.5),(3.2,.5),(3.2,2.3),(.7,2.3))
    distance %= 8.6
    for i,(x,y) in enumerate(corners):
        nx,ny = corners[(i+1)%4]
        length = ((nx-x)**2+(ny-y)**2)**.5
        if distance<length:
            ux,uy = (nx-x)/length,(ny-y)/length
            return x+ux*distance,y+uy*distance,ux,uy
        distance -= length
    return .7,.5,1.,0.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds',type=float,default=30.)
    parser.add_argument('--seed',type=int,default=2)
    parser.add_argument('--strategy',choices=('random','follow','cut','wait','lunge'),default='random')
    parser.add_argument('--out',type=Path,default=Path('runs/cat_sim'))
    parser.add_argument('--show',action='store_true',help='Open optional live preview; Q quits')
    parser.add_argument('--body-length',type=float,default=None,help='Override photo-based body length')
    parser.add_argument('--body-width',type=float,default=None,help='Override photo-based body width')
    parser.add_argument('--cat',choices=('both','reo','oz','prototype'),default='both')
    args = parser.parse_args()
    if not 0 < args.seconds <= 3600:
        parser.error('--seconds must be in (0,3600]')
    args.out.mkdir(parents=True,exist_ok=True)
    weights = (.38,.38,.14,.10) if args.strategy=='random' else tuple(float(s==args.strategy.upper()) for s in CatSimulator.STRATEGIES)
    body_overrides={}
    if args.body_length is not None: body_overrides['body_length']=args.body_length
    if args.body_width is not None: body_overrides['body_width']=args.body_width
    config = CatConfig(strategy_weights=weights,**body_overrides)
    from .video_profiles import video_config
    identities = ('reo','oz','reo','oz') if args.cat=='both' else (args.cat,)*4
    configs = [config if name=='prototype' else replace(video_config(name),strategy_weights=weights,**body_overrides) for name in identities]
    cats = [CatSimulator(c,seed=args.seed) for c in configs]
    # Demo mapping only: full 2560x1440 frame, independent of four-panel offsets.
    # Replace with measured camera homography before real deployment.
    camera_matrix = ((560.,0.,140.),(0.,348.,141.),(0.,0.,1.))
    observers = [PixelObserver((2560,1440),camera_matrix) for _ in range(4)]
    names = ('SLOW TOY','FAST TOY','CHANGING SPEED','TEMPORARILY HIDDEN')
    if args.cat=='both': names=('SLOW TOY / reo','SLOW TOY / oz','FAST TOY / reo','FAST TOY / oz')
    distances = [0.]*4
    trails = [[] for _ in cats]
    video_path = args.out/'preview.mp4'
    video = cv2.VideoWriter(str(video_path),cv2.VideoWriter_fourcc(*'mp4v'),30,(1280,960))
    if not video.isOpened():
        raise RuntimeError('Cannot create MP4 output')
    rows = 0
    fields = ('scenario','t','toy_x','toy_y','toy_vx','toy_vy','toy_visible','cat_x','cat_y','cat_vx','cat_vy','cat_bbox_xmin','cat_bbox_ymin','cat_bbox_xmax','cat_bbox_ymax','state','strategy','slip_proxy','target_in_memory','event','lunge_mode','heading','aim_x','aim_y','launch_distance','launch_heading_error','launch_velocity_error','launch_speed','observation_spot')
    try:
        with (args.out/'trajectory.csv').open('w',newline='',encoding='utf-8-sig') as f, (args.out/'observations.jsonl').open('w',encoding='utf-8') as observations:
            writer = csv.DictWriter(f,fieldnames=fields)
            writer.writeheader()
            for frame_id in range(round(args.seconds*30)):
                t = frame_id/30
                canvas = np.full((960,1280,3),24,np.uint8)
                for k,cat in enumerate(cats):
                    config=cat.config
                    xoff,yoff = k%2*640,k//2*480
                    def pixel(x,y):
                        return (xoff+int(35+x*140),yoff+int(47+y*116))
                    speed = (.65,2.1,.65+1.45*(.5-.5*cos(t*.6)),1.4)[k]
                    visible = not (k==3 and 4.5<=t%9<6.2)
                    if args.cat=='both':
                        speed=.65 if k<2 else 2.1
                        visible=True
                    x,y,ux,uy = path_point(distances[k])
                    toy = ToyMotion(x,y,ux*speed,uy*speed,visible)
                    state = cat.step(toy,1/30)
                    obj = observers[k].cat_object(state,identities[k])
                    # Synchronize toy position to cat step end for this export.
                    end_x,end_y,_,_ = path_point(distances[k]+speed/30)
                    observations.write(json.dumps(dict(scenario=names[k],t=state['t'],
                        policy_observation=dict(frame_size=[2560,1440],objects=[] if obj is None else [obj],
                            toy_center=observers[k].project((end_x,end_y)) if visible else None),
                        simulation_info=dict(body_contact_proxy=body_contains(state,(end_x,end_y)))))+'\n')
                    distances[k] += speed/30
                    trails[k].append(pixel(cat.x,cat.y))
                    trails[k] = trails[k][-120:]
                    cv2.rectangle(canvas,pixel(0,0),pixel(4,3),(65,65,65),1)
                    for spot_idx,(sx,sy) in enumerate(cat.spots):
                        radius=13 if cat.spot_weights[spot_idx]==max(cat.spot_weights) else 8
                        cv2.circle(canvas,pixel(sx,sy),radius,(180,130,70),2 if radius==13 else 1)
                        cv2.putText(canvas,f'S{spot_idx+1}',pixel(sx-.08,sy-.15),0,.32,(180,160,110),1)
                    for px,py in ((.7,.5),(3.2,.5),(3.2,2.3),(.7,2.3)):
                        cv2.circle(canvas,pixel(px,py),5,(150,150,150),-1)
                    if len(trails[k])>1:
                        cv2.polylines(canvas,[np.array(trails[k],np.int32)],False,(100,110,65),2)
                    if visible:
                        cv2.circle(canvas,pixel(x,y),6,(80,190,255),-1)
                    else:
                        cv2.circle(canvas,pixel(x,y),6,(75,75,75),1)
                    color = (80,120,255) if cat.state=='LUNGE' else (160,220,110)
                    corners = np.array([pixel(*p) for p in state['body_corners']],np.int32)
                    cv2.fillConvexPoly(canvas,corners,color)
                    x1,y1,x2,y2 = state['bbox_xyxy']
                    cv2.rectangle(canvas,pixel(x1,y1),pixel(x2,y2),(220,220,220),1)
                    if cat.destination:
                        cv2.drawMarker(canvas,pixel(*cat.destination),(200,100,200),cv2.MARKER_CROSS,12,1)
                    if cat.state=='LUNGE':
                        cv2.line(canvas,pixel(cat.x,cat.y),pixel(*cat.destination),(100,90,220),1)
                    lines = (names[k],f'{cat.state} | {cat.strategy}',
                             f'Toy / regular pursuit limit: {speed/config.pursuit_speed:.2f}',
                             f't={t:.1f}s | slip proxy={cat.slipping}')
                    for j,text in enumerate(lines):
                        cv2.putText(canvas,text,(xoff+35,yoff+25 if j==0 else yoff+408+(j-1)*22),cv2.FONT_HERSHEY_SIMPLEX,.48,(220,220,220),1,cv2.LINE_AA)
                    launch = state['launch_info']
                    writer.writerow(dict(scenario=names[k],t=state['t'],toy_x=x,toy_y=y,toy_vx=toy.vx,toy_vy=toy.vy,toy_visible=visible,cat_x=cat.x,cat_y=cat.y,cat_vx=cat.vx,cat_vy=cat.vy,cat_bbox_xmin=x1,cat_bbox_ymin=y1,cat_bbox_xmax=x2,cat_bbox_ymax=y2,state=cat.state,strategy=cat.strategy,slip_proxy=cat.slipping,target_in_memory=state['target_in_memory'],event=cat.event,lunge_mode=cat.lunge_mode,heading=cat.heading,aim_x=cat.destination[0] if cat.state=='LUNGE' else '',aim_y=cat.destination[1] if cat.state=='LUNGE' else '',launch_distance=launch.get('distance',''),launch_heading_error=launch.get('heading_error',''),launch_velocity_error=launch.get('velocity_error',''),launch_speed=launch.get('speed',''),observation_spot=cat.observation_spot))
                    rows += 1
                cv2.putText(canvas,'SYNTHETIC / UNCALIBRATED  |  toy sample: start of step; cat: end of step',(18,953),cv2.FONT_HERSHEY_SIMPLEX,.40,(130,180,240),1,cv2.LINE_AA)
                video.write(canvas)
                if frame_id in (0,round(args.seconds*15),round(args.seconds*30)-1):
                    cv2.imwrite(str(args.out/f'frame_{frame_id:05d}.jpg'),canvas)
                if args.show:
                    cv2.imshow('Cat behavior prototype',canvas)
                    if cv2.waitKey(1)&255 in (ord('q'),27):
                        break
    finally:
        video.release()
        if args.show:
            cv2.destroyAllWindows()
    (args.out/'metadata.json').write_text(json.dumps(dict(synthetic=True,calibrated=False,cat_profiles=identities,configs=[vars(c) for c in configs],speed_profile_status='partial bbox video estimates' if args.cat!='prototype' else 'prototype',seed=args.seed,strategy=args.strategy,rows=rows,units='arbitrary video-plane units; synthetic trajectories, partially video-fitted pursuit caps',trajectory_timing='t is cat step end; toy fields are input at t-1/30'),indent=2),encoding='utf-8')
    print(video_path.resolve())
    (args.out/'observation_metadata.json').write_text(json.dumps(dict(
        calibrated=False,frame_size=[2560,1440],plane_to_pixel=camera_matrix,
        projection_status='synthetic demo mapping; not measured camera calibration',
        body_size_status='fixed per cat from user reference photo; no size randomization',
        confidence_status='synthetic constant 1.0; not detector confidence calibration',
        contact_status='body rectangle contact proxy; not measured catch success',
        policy_input='policy_observation only; simulation_info is privileged'),indent=2),encoding='utf-8')
    print(f'{rows} synthetic trajectory rows saved')


if __name__=='__main__':
    main()
