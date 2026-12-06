"""Overlay a free rollout driven by recorded ACK actions on held-out video."""
import argparse
import bisect
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from .config import ROOT
from .dataset import _extract_session_pivots, read_jsonl
from .analyze_recording import communication_uncertainty
from .preview_model import load_model, step
from .relative_coordinates import pivot_length, REPRESENTATION


def action_timeline(events):
    commands=sorted((e for e in events if e.get('event')=='http' and e.get('success')
        and e.get('endpoint') in ('/motor','/stop')),key=lambda e:e['t_ack'])
    times=[];actions=[]
    for e in commands:
        action=int(e['pwm'])*int(e['direction']) if e['endpoint']=='/motor' else 0
        if not actions or action!=actions[-1]:
            times.append(float(e['t_ack']));actions.append(action)
    return np.array(times),np.array(actions)


def select_segment(rows,count,seconds,uncertain,action_lag_s=0.,first_ack=-float('inf'),start_frame=None):
    for start in range(len(rows)-count):
        seed=rows[start:start+count]
        if not all(r['observation_valid']=='True' and r['command_known']=='True' for r in seed):continue
        seed_times=[float(r['t_capture']) for r in seed]
        if start_frame is not None and int(seed[0]['frame_id'])<start_frame:continue
        if seed_times[0]-action_lag_s<first_ack:continue
        if max(np.diff(seed_times))>.2:continue
        t0=seed_times[-1];end=t0+seconds
        if end>float(rows[-1]['t_capture']):break
        if any(a<end and b>seed_times[0]-action_lag_s for a,b in uncertain):continue
        finish=start+count-1
        while finish+1<len(rows) and float(rows[finish]['t_capture'])<end:finish+=1
        earlier=bisect.bisect_left([float(r['t_capture']) for r in rows],seed_times[0]-action_lag_s)
        interval=rows[earlier:finish+1]
        if not all(r['command_known']=='True' and r['communication_uncertain']=='False' for r in interval):continue
        if max(np.diff([float(r['t_capture']) for r in interval]))>.2:continue
        return start,finish
    raise ValueError('No requested-length segment with known commands and valid initial history')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,default=ROOT/'runs/dynamics/train/relative_transitions_v1/best_model.pt')
    parser.add_argument('--session',default='20261205_214343_466738')
    parser.add_argument('--seconds',type=float,default=60.)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--start-frame',type=int,default=None,help='Minimum initial frame for matched model comparisons')
    parser.add_argument('--allow-training-session',action='store_true',help='Explicitly permit in-sample visual diagnostics; not independent validation')
    args=parser.parse_args()
    if not np.isfinite(args.seconds) or not 0<args.seconds<=600:parser.error('seconds must be >0 and <=600')
    torch.set_num_threads(2)
    model,checkpoint=load_model(args.model);count=checkpoint['history']
    from .relative_coordinates import TRANSITION_REPRESENTATION
    from .transition_data import CommandTimeline
    transition=checkpoint.get('representation')==TRANSITION_REPRESENTATION
    held_out=args.session in checkpoint['preprocessing']['validation_sessions']
    if not held_out and not args.allow_training_session:
        parser.error('Select a held-out validation session for this comparison')
    if not held_out and args.session not in checkpoint['preprocessing']['train_sessions']:
        parser.error('Session is absent from model preprocessing manifest')
    root=ROOT/'datasets/dynamics/raw'/args.session
    with (root/'tracks_actions.csv').open(newline='') as f:rows=list(csv.DictReader(f))
    metadata=json.loads((root/'metadata.json').read_text())
    events=read_jsonl(root/'commands.jsonl');uncertain=communication_uncertainty(events)
    command_timeline=CommandTimeline(events) if transition else None
    lag=float(checkpoint['preprocessing'].get('action_lag_s',0.))
    ack_times,ack_actions=action_timeline(events)
    start,finish=select_segment(rows,count,args.seconds,uncertain,lag,ack_times[0],args.start_frame)
    pivots,valid=_extract_session_pivots(rows,metadata)
    if not valid:raise ValueError('Missing pivot geometry')
    center=pivots.mean(axis=0);v=pivots[1]-pivots[0];theta=np.arctan2(v[1],v[0])
    rot=np.array([[np.cos(theta),np.sin(theta)],[-np.sin(theta),np.cos(theta)]])
    geometry=np.r_[((pivots-center)@rot.T).ravel(),1.];length=pivot_length(geometry)
    geometry[:8]/=length
    block=type('Geometry',(),{'geometry':geometry,'representation':REPRESENTATION})()
    stamps=np.array([float(r['t_capture']) for r in rows])
    seed=rows[start:start+count];t0=stamps[start+count-1];tend=t0+args.seconds
    hist=np.array([np.r_[(np.array([float(r['toy_x']),float(r['toy_y'])])-center)@rot.T,
        np.array([float(r['toy_vx']),float(r['toy_vy'])])@rot.T] for r in seed])/length
    def action_at(t):
        i=bisect.bisect_right(ack_times,t)-1
        if i<0:raise ValueError('Command unknown')
        return int(ack_actions[i])
    history_times=list(stamps[start:start+count])
    actions=np.array([action_at(t-lag)/255 for t in history_times]);previous_dt=np.r_[0.,np.diff(history_times)]
    context=np.array([command_timeline.at(t)[1] for t in history_times]) if transition else None
    age=np.array([float(r['t_capture'])-np.mean(stamps[max(0,start+i-4):start+i+1]) for i,r in enumerate(seed)])
    # Preserve captured time intervals (as in training), splitting only at ACK
    # action changes. Avoid imposing a synthetic fixed-rate simulation clock.
    endpoints=sorted(set([float(t) for t in stamps[start+count:finish+1] if t<tend]
        +[float(t+lag) for t in ack_times if t0<t+lag<tend]+[tend]))
    pred_times=[t0];prediction=[hist[-1].copy()];action_log=[]
    current=t0
    for endpoint in endpoints:
        while current<endpoint-1e-9:
            dt=endpoint-current;action=action_at(current-lag+1e-9)
            actions[-1]=action/255
            if transition:context[-1]=command_timeline.at(current)[1]
            state=step(model,block,hist,actions,previous_dt,age,dt,context)
            if not np.isfinite(state).all():raise ValueError('Prediction became non-finite')
            action_log.append(action);current+=dt
            hist=np.vstack((hist[1:],state));history_times.append(current)
            age=np.r_[age[1:],current-np.mean(history_times[-count:])]
            previous_dt=np.r_[previous_dt[1:],dt];actions=np.r_[actions[1:],action/255]
            if transition:context=np.vstack((context[1:],command_timeline.at(current)[1]))
            pred_times.append(current);prediction.append(state.copy())
    pred_times=np.array(pred_times);prediction=np.array(prediction)
    raw_prediction=prediction[:,:2]*length@rot+center
    def predicted_at(t):return np.array([np.interp(t,pred_times,raw_prediction[:,i]) for i in range(2)])
    comparisons=[]
    for i in range(start+count,finish+1):
        r=rows[i];t=stamps[i]
        if t>tend:break
        if r['observation_valid']!='True' or r['command_in_flight']=='True':continue
        observed=np.array([float(r['toy_x']),float(r['toy_y'])]);pred=predicted_at(t)
        comparisons.append(dict(frame_id=int(r['frame_id']),elapsed_s=float(t-t0),
            observed_x=float(observed[0]),observed_y=float(observed[1]),
            predicted_x=float(pred[0]),predicted_y=float(pred[1]),
            distance_px=float(np.linalg.norm(pred-observed))))
    args.out.mkdir(parents=True,exist_ok=False)
    with (args.out/'comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(comparisons[0]));writer.writeheader();writer.writerows(comparisons)
    video_path=args.out/'recorded_actions_comparison.mp4'
    writer=cv2.VideoWriter(str(video_path),cv2.VideoWriter_fourcc(*'mp4v'),10,(1280,720))
    if not writer.isOpened():raise ValueError('Cannot write video')
    cap=cv2.VideoCapture(str(root/'raw.avi'));raw_mode=cap.set(cv2.CAP_PROP_FORMAT,-1)
    fps=10;render_times=np.linspace(t0,tend,int(args.seconds*fps)+1)
    # Use the latest captured frame at each real timestamp, never nominal AVI FPS.
    indices=np.searchsorted(stamps,render_times,side='right')-1
    cursor=-1;image=None;gif=[];actual_trail=[]
    try:
        for k,(t,idx) in enumerate(zip(render_times,indices)):
            while cursor<idx:
                ok,packet=cap.read();cursor+=1
                if not ok:raise ValueError(f'Video ends at frame {cursor}')
                if cursor==idx:
                    image=cv2.imdecode(packet,cv2.IMREAD_REDUCED_COLOR_2) if raw_mode else packet
                    if image is None:raise ValueError('Frame decode failed')
            canvas=cv2.resize(image,(1280,720));sx=1280/metadata['resolution'][0];sy=720/metadata['resolution'][1]
            def xy(p):return tuple(np.rint(p*[sx,sy]).astype(int))
            pred=predicted_at(t);q=rows[idx]
            for i,p in enumerate(pivots):
                cv2.circle(canvas,xy(p),7,(255,255,255),2)
                cv2.putText(canvas,f'P{i}',xy(p+[20,0]),0,.5,(255,255,255),1)
            if q['toy_detected']=='True':
                observed=np.array([float(q['toy_x']),float(q['toy_y'])]);actual_trail.append(xy(observed))
                cv2.circle(canvas,xy(observed),10,(0,255,0),2)
            pp=raw_prediction[(pred_times>=max(t0,t-2))&(pred_times<=t)]
            pts=np.array([xy(p) for p in pp],np.int32)
            if len(pts)>1:cv2.polylines(canvas,[pts],False,(255,100,0),2)
            pxy=xy(pred)
            if 0<=pxy[0]<1280 and 0<=pxy[1]<720:cv2.circle(canvas,pxy,10,(255,100,0),-1)
            if len(actual_trail)>1:cv2.polylines(canvas,[np.array(actual_trail[-20:],np.int32)],False,(0,255,0),2)
            cv2.rectangle(canvas,(0,0),(1280,85),(25,25,25),-1)
            label='HELD-OUT' if held_out else 'TRAINING VIDEO - IN-SAMPLE'
            cv2.putText(canvas,f'{label} | t={t-t0:.1f}s | ACK PWM {action_at(t):+d} | NO STATE RESETS',(15,27),0,.6,(255,255,255),1)
            cv2.putText(canvas,'GREEN: observed toy   BLUE: learned prediction | video 1x (GIF preview 4x)',(15,60),0,.6,(255,255,255),1)
            writer.write(canvas)
            if k%8==0:gif.append(Image.fromarray(cv2.cvtColor(cv2.resize(canvas,(896,504)),cv2.COLOR_BGR2RGB)))
    finally:cap.release();writer.release()
    gif[0].save(args.out/'preview_4x.gif',save_all=True,append_images=gif[1:],duration=200,loop=0)
    distances=np.array([r['distance_px'] for r in comparisons])
    report=dict(session=args.session,held_out=held_out,model=str(args.model),seconds=args.seconds,action_lag_s=lag,
        initial_frame_ids=[int(r['frame_id']) for r in seed],start_recording_seconds=float(t0-stamps[0]),
        predicted_steps=len(prediction)-1,observation_scored_frames=len(comparisons),
        mean_distance_px=float(distances.mean()),median_distance_px=float(np.median(distances)),
        p90_distance_px=float(np.quantile(distances,.9)),final_scored_distance_px=float(distances[-1]),
        position_rmse_per_axis_px=float(np.sqrt(np.mean(distances**2)/2)),
        policy='Only initial history uses observed states. Future states are predicted. Real captured times and recorded ACK actions, split at action changes. No synthetic reversal delay added.',
        timing_limit='Physical application within HTTP send/ACK and camera pipeline delay remain unmeasured.',
        truth_source='Detector observations in recorded video, not manually verified ground truth.')
    (args.out/'summary.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2));print('Saved:',args.out)


if __name__=='__main__':main()
