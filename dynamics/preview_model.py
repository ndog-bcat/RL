"""Offline learned-dynamics preview. No camera, network, or hardware control."""
import argparse
from datetime import datetime
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from .dataset import load_dataset, split_sessions, features
from .models import ResidualMLP, ResidualMLPDynamics, StandardScaler
from .relative_coordinates import REPRESENTATION,TRANSITION_REPRESENTATION, normalize_blocks

ROOT = Path(__file__).resolve().parents[1]


def load_model(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    from .path_model import PATH_REPRESENTATION, PathDynamics
    if checkpoint.get('representation') == PATH_REPRESENTATION:
        return PathDynamics.from_checkpoint(checkpoint),checkpoint
    if checkpoint.get('representation') not in (REPRESENTATION,TRANSITION_REPRESENTATION):
        raise ValueError('Preview requires a pivot_relative_v1 checkpoint')
    members = []
    for weights in checkpoint['state_dicts']:
        net = ResidualMLP(checkpoint['in_dim'], checkpoint['hidden_dim'], checkpoint['depth'])
        net.load_state_dict(weights)
        members.append(net)
    model = ResidualMLPDynamics(members, StandardScaler.from_dict(checkpoint['scaler']),
        np.asarray(checkpoint['target_scale']), torch.device('cpu'))
    model.representation=checkpoint['representation']
    return model, checkpoint


def step(model, block, history, actions, previous_dt, age, dt,context=None):
    representation=getattr(model,'representation',REPRESENTATION)
    x = features(history, actions, previous_dt, age, dt, block.geometry, representation,context)[None]
    return model.predict_next(x, history[-1:,:], np.array([dt]))[0]


def replay(model, block, count):
    hist = block.states[:count].copy()
    prediction = [hist[-1].copy()]
    dt = np.r_[0., np.diff(block.times)]
    for i in range(count-1, len(block.times)-1):
        sl = slice(i-count+1,i+1)
        next_state = step(model,block,hist,block.actions[sl],dt[sl],block.velocity_age[sl],dt[i+1],
                          block.command_context[sl] if block.command_context is not None else None)
        prediction.append(next_state)
        hist = np.vstack((hist[1:],next_state))
    return dict(block=block,times=block.times[count-1:]-block.times[count-1],
        truth=block.states[count-1:,:2]*block.length_scale_px,
        prediction=np.asarray(prediction)[:,:2]*block.length_scale_px,
        actions=block.actions[count-1:]*255,mode='HELD-OUT REPLAY')


def free_run(model, block, count, seconds=8., dt=1/20, action_lag_s=0.):
    hist=block.states[:count].copy()
    actions=block.actions[:count].copy()
    deltas=np.r_[0.,np.diff(block.times[:count])]
    age=block.velocity_age[:count].copy()
    prediction=[hist[-1].copy()]; applied=[actions[-1]*255]
    previous_action=applied[-1]; last_direction=int(np.sign(previous_action)); stopped_at=None
    timestamps=list(block.times[:count]-block.times[count-1])
    context=block.command_context[:count].copy() if block.command_context is not None else None
    last_change=0.
    command_times=[-action_lag_s-1.];command_actions=[previous_action]
    for k in range(int(seconds/dt)):
        t=k*dt
        phase=t%8.
        desired=210 if phase<2 else -210 if phase<4 else 180 if phase<6 else 0
        direction=int(np.sign(desired))
        actual=desired
        # Same minimum coast rule as the recorder, using ideal simulated timing.
        if direction and last_direction and direction != last_direction:
            if previous_action:
                stopped_at=t
            if stopped_at is not None and t-stopped_at < .2-1e-9:
                actual=0
        if actual:
            last_direction=int(np.sign(actual));stopped_at=None
        elif previous_action and stopped_at is None:
            stopped_at=t
        command_times.append(t);command_actions.append(actual)
        effective=command_actions[np.searchsorted(command_times,t-action_lag_s,side='right')-1]
        actions[-1]=effective/255
        if actual!=previous_action:last_change=t
        if context is not None:context[-1]=[desired/255,min(2.,t-last_change),0.]
        next_state=step(model,block,hist,actions,deltas,age,dt,context)
        if not np.isfinite(next_state).all():
            raise RuntimeError('Free rollout became non-finite')
        prediction.append(next_state);applied[-1]=actual;applied.append(actual)
        hist=np.vstack((hist[1:],next_state))
        timestamps.append((k+1)*dt)
        velocity_age=timestamps[-1]-np.mean(timestamps[-count:])
        age=np.r_[age[1:],velocity_age];deltas=np.r_[deltas[1:],dt]
        actions=np.r_[actions[1:],effective/255]
        if context is not None:context=np.vstack((context[1:],[desired/255,min(2.,t+dt-last_change),0.]))
        previous_action=actual
    return dict(block=block,times=np.arange(len(prediction))*dt,
        truth=None,prediction=np.asarray(prediction)[:,:2]*block.length_scale_px,
        actions=np.asarray(applied),mode='FREE ROLLOUT - NO STATE RESETS')


def draw_scene(scene,t,index):
    w,h=600,420
    image=np.full((h,w,3),248,np.uint8)
    b=scene['block'];pivots=b.geometry[:8].reshape(4,2)*b.length_scale_px
    lo=pivots.min(axis=0);hi=pivots.max(axis=0)
    center=(lo+hi)/2;extent=max(hi-lo)*1.4
    scale=300/extent
    def point(p):return np.rint((p-center)*scale+[300,225]).astype(int)
    def trajectory(points,color):
        for a,c in zip(points[:-1],points[1:]):
            pa,pc=point(a),point(c)
            if np.max(np.abs(np.r_[pa,pc]))<100000:
                cv2.line(image,tuple(pa),tuple(pc),color,2,cv2.LINE_AA)
    cv2.putText(image,f'{index+1}. {scene["mode"]}',(12,24),0,.48,(20,20,20),1)
    speed=scene.get('playback_speed',1.)
    cv2.putText(image,f't={t:.2f}s | playback {speed:g}x | init frame {int(b.frame_ids[4])}',(12,47),0,.46,(70,70,70),1)
    for i,p in enumerate(pivots):
        xy=point(p);cv2.circle(image,tuple(xy),7,(70,70,70),-1)
        cv2.putText(image,f'P{i}',tuple(xy+[9,-5]),0,.45,(70,70,70),1)
    j=min(np.searchsorted(scene['times'],t,side='right')-1,len(scene['times'])-1);j=max(j,0)
    pred=scene['prediction'];trajectory(pred[:j+1],(220,95,30))
    if scene['truth'] is not None:
        truth=scene['truth'];trajectory(truth[:j+1],(35,35,35))
        cv2.circle(image,tuple(point(truth[j])),7,(35,35,35),-1)
        distance=np.linalg.norm(pred[j]-truth[j])
        cv2.putText(image,f'black: observed | blue: predicted | error {distance:.0f}px',(12,395),0,.42,(30,30,30),1)
    else:
        cv2.putText(image,'blue: learned model | synthetic commands | no measured truth',(12,395),0,.40,(30,30,30),1)
    xy=point(pred[j])
    if 0<=xy[0]<w and 60<=xy[1]<380:
        cv2.circle(image,tuple(xy),7,(220,95,30),-1)
    else:
        cv2.putText(image,'PREDICTION OUT OF VIEW',(110,220),0,.65,(0,0,220),2)
    cv2.putText(image,f'applied PWM {scene["actions"][j]:+.0f}',(12,71),0,.48,(70,70,70),1)
    return image


def write_preview(scenes,path,slowdown=1.):
    fps=20;duration=max(s['times'][-1] for s in scenes)
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),fps,(1200,840))
    if not writer.isOpened():raise RuntimeError(f'Cannot write {path}')
    gif=[]
    try:
        for k in range(int(duration*slowdown*fps)+1):
            t=min(k/(fps*slowdown),duration)
            panels=[draw_scene(s,t,i) for i,s in enumerate(scenes)]
            canvas=np.vstack((np.hstack(panels[:2]),np.hstack(panels[2:])))
            writer.write(canvas)
            if k%4==0:
                small=cv2.resize(canvas,(900,630))
                gif.append(Image.fromarray(cv2.cvtColor(small,cv2.COLOR_BGR2RGB)))
    finally:writer.release()
    gif[0].save(path.with_suffix('.gif'),save_all=True,append_images=gif[1:],duration=200,loop=0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,default=ROOT/'runs/dynamics/train/relative_transitions_v1/best_model.pt')
    parser.add_argument('--out',type=Path,default=None)
    parser.add_argument('--seconds',type=float,default=8.)
    parser.add_argument('--playback-speed',type=float,default=1.)
    args=parser.parse_args()
    if not np.isfinite(args.seconds) or not 0 < args.seconds <= 600:
        parser.error('seconds must be >0 and <=600')
    if not np.isfinite(args.playback_speed) or not .25 <= args.playback_speed <= 20:
        parser.error('playback-speed must be .25..20')
    torch.set_num_threads(2)
    model,checkpoint=load_model(args.model)
    prep=checkpoint['preprocessing'];history=checkpoint['history']
    config=json.loads((args.model.parent/'config.json').read_text())
    lag=prep.get('action_lag_s',0.)
    transition=checkpoint.get('representation')==TRANSITION_REPRESENTATION
    if transition:
        from .transition_data import load_transition_dataset
        blocks,_=load_transition_dataset(ROOT/config['dataset'])
    else:blocks,_=load_dataset(ROOT/config['dataset'],action_lag_s=lag)
    blocks=normalize_blocks(blocks)
    if transition:
        from dataclasses import replace
        blocks=[replace(b,representation=TRANSITION_REPRESENTATION) for b in blocks]
    _,validation=split_sessions(blocks,prep['validation_sessions'])
    candidates=sorted((b for b in validation if len(b.times)>=history+20),key=lambda b:len(b.times),reverse=True)
    selected=[]
    for sign in (1,-1,0):
        group=[b for b in candidates if np.sign(np.median(b.actions))==sign and all(b is not x for x in selected)]
        if group:selected.append(group[0])
    for b in candidates:
        if len(selected)==4:break
        if all(b is not x for x in selected):selected.append(b)
    if len(selected)!=4:raise ValueError('Need four sufficiently long held-out trajectories')
    out=args.out or ROOT/'runs/dynamics/model_preview'/datetime.now().strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True,exist_ok=False)
    observed=[replay(model,b,history) for b in selected]
    free=[free_run(model,b,history,seconds=args.seconds,action_lag_s=lag) for b in selected]
    for scene in free:scene['playback_speed']=args.playback_speed
    write_preview(observed,out/'validation_replay.mp4',slowdown=2.)
    write_preview(free,out/'free_rollout.mp4',slowdown=1/args.playback_speed)
    np.savez_compressed(out/'free_rollout.npz',
        times=free[0]['times'],prediction_px=np.stack([s['prediction'] for s in free]),
        applied_pwm=np.stack([s['actions'] for s in free]))
    report=dict(model=str(args.model),hardware=False,history=history,
        replay_policy='Initialize from observed history once; all later states are predictions. Recorded action/timing inputs only.',
        free_seconds=args.seconds,playback_speed=args.playback_speed,action_lag_s=lag,
        free_policy='Repeat 8s synthetic +210/-210/+180/0 cycle; minimum 0.2s reversal coast; no state resets or clipping.',
        cases=[dict(session=b.session,block=b.block,initial_frame=int(b.frame_ids[history-1]),
            replay_seconds=float(s['times'][-1]),replay_final_distance_px=float(np.linalg.norm(s['prediction'][-1]-s['truth'][-1])),
            free_final_position_px=f['prediction'][-1].tolist(),
            free_max_radius_in_pivot_lengths=float(np.max(np.linalg.norm(f['prediction'],axis=1))/b.length_scale_px),
            free_max_step_px=float(np.max(np.linalg.norm(np.diff(f['prediction'],axis=0),axis=1)))) for b,s,f in zip(selected,observed,free)])
    (out/'summary.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2));print('Saved:',out)


if __name__=='__main__':main()
