"""Measure open-loop error versus episode duration from multiple held-out starts."""
import bisect
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from dynamics.config import ROOT
from dynamics.dataset import _extract_session_pivots,read_jsonl
from dynamics.analyze_recording import communication_uncertainty
from dynamics.compare_recording import select_segment,action_timeline
from dynamics.preview_model import load_model,step
from dynamics.relative_coordinates import pivot_length,REPRESENTATION


def main():
    torch.set_num_threads(2)
    model,checkpoint=load_model(ROOT/'runs/dynamics/train/relative_transitions_v1/best_model.pt')
    session='20261205_214343_466738';assert session in checkpoint['preprocessing']['validation_sessions']
    root=ROOT/'datasets/dynamics/raw'/session
    with (root/'tracks_actions.csv').open(newline='') as f:rows=list(csv.DictReader(f))
    times=np.array([float(r['t_capture']) for r in rows]);events=read_jsonl(root/'commands.jsonl')
    ack_times,ack_actions=action_timeline(events);uncertain=communication_uncertainty(events)
    metadata=json.loads((root/'metadata.json').read_text());pivots,valid=_extract_session_pivots(rows,metadata);assert valid
    center=pivots.mean(axis=0);v=pivots[1]-pivots[0];theta=np.arctan2(v[1],v[0])
    rot=np.array([[np.cos(theta),np.sin(theta)],[-np.sin(theta),np.cos(theta)]])
    geometry=np.r_[((pivots-center)@rot.T).ravel(),1.];length=pivot_length(geometry);geometry[:8]/=length
    block=type('Geometry',(),{'geometry':geometry,'representation':REPRESENTATION})()
    h=checkpoint['history'];horizons=[.5,1.,2.,3.,5.,8.,10.,15.,20.,30.]
    selected=[];minimum=0
    while len(selected)<20:
        try:start,finish=select_segment(rows,h,30.,uncertain,0.,ack_times[0],minimum)
        except ValueError:break
        selected.append((start,finish))
        # At least two seconds between starts; all durations share these starts.
        j=bisect.bisect_left(times,times[start]+2.)
        if j>=len(rows):break
        minimum=int(rows[j]['frame_id'])
    if len(selected)<5:raise ValueError('Too few eligible held-out starting states')
    def action_at(t):return ack_actions[bisect.bisect_right(ack_times,t)-1]
    cases=[]
    for number,(start,finish) in enumerate(selected):
        seed=rows[start:start+h];t0=times[start+h-1];end=t0+30.
        hist=np.array([np.r_[(np.array([float(r['toy_x']),float(r['toy_y'])])-center)@rot.T,
            np.array([float(r['toy_vx']),float(r['toy_vy'])])@rot.T] for r in seed])/length
        ht=list(times[start:start+h]);actions=np.array([action_at(t)/255 for t in ht])
        previous_dt=np.r_[0.,np.diff(ht)]
        age=np.array([times[k]-times[max(0,k-4):k+1].mean() for k in range(start,start+h)])
        endpoints=sorted(set([float(t) for t in times[start+h:finish+1] if t<end]
                            +[float(t) for t in ack_times if t0<t<end]+[end]))
        pred_times=[t0];predictions=[hist[-1,:2].copy()];current=t0
        for t in endpoints:
            dt=t-current
            if dt<1e-9:continue
            action=action_at(current+1e-9);actions[-1]=action/255
            state=step(model,block,hist,actions,previous_dt,age,dt)
            if not np.isfinite(state).all():raise ValueError('Non-finite prediction')
            current=t;hist=np.vstack((hist[1:],state));ht.append(t)
            previous_dt=np.r_[previous_dt[1:],dt];age=np.r_[age[1:],t-np.mean(ht[-h:])]
            actions=np.r_[actions[1:],action/255];pred_times.append(t);predictions.append(state[:2].copy())
        pred_times=np.array(pred_times);predictions=np.array(predictions)*length@rot+center
        scored=[]
        for i in range(start+h,finish+1):
            t=times[i]
            if t>end:break
            r=rows[i]
            if r['observation_valid']!='True' or r['command_in_flight']=='True':continue
            prediction=np.array([np.interp(t,pred_times,predictions[:,axis]) for axis in (0,1)])
            actual=np.array([float(r['toy_x']),float(r['toy_y'])])
            scored.append((t-t0,float(np.linalg.norm(prediction-actual))))
        scored=np.array(scored)
        metrics={}
        for horizon in horizons:
            prefix=scored[scored[:,0]<=horizon]
            nearest=int(np.argmin(np.abs(scored[:,0]-horizon)))
            endpoint=float(scored[nearest,1]) if abs(scored[nearest,0]-horizon)<=.1 else None
            metrics[str(horizon)]=dict(count=len(prefix),mean_distance_px=float(prefix[:,1].mean()) if len(prefix) else None,
                p90_distance_px=float(np.quantile(prefix[:,1],.9)) if len(prefix) else None,endpoint_distance_px=endpoint)
        cases.append(dict(initial_frame=int(seed[0]['frame_id']),start_seconds=float(t0-times[0]),metrics=metrics))
        print(f'Compared {number+1}/{len(selected)} starts',flush=True)
    curve=[]
    for horizon in horizons:
        values=[c['metrics'][str(horizon)] for c in cases]
        means=[v['mean_distance_px'] for v in values if v['mean_distance_px'] is not None]
        endpoints=[v['endpoint_distance_px'] for v in values if v['endpoint_distance_px'] is not None]
        curve.append(dict(seconds=horizon,cases=len(means),mean_episode_distance_px=float(np.mean(means)),
            median_episode_distance_px=float(np.median(means)),p90_episode_mean_distance_px=float(np.quantile(means,.9)),
            endpoint_cases=len(endpoints),median_endpoint_distance_px=float(np.median(endpoints)) if endpoints else None))
    out=ROOT/'runs/dynamics/error_audit/episode_horizon_v1';out.mkdir(parents=True,exist_ok=True)
    report=dict(model='relative_transitions_v1',session=session,initial_states=len(cases),
        policy='Same initial-state cohort for all durations; recorded actions and capture timing; no resets after initial 5 observed frames; scoring detector observations only.',
        limitation='Overlapping excerpts from one held-out recording; not independent trials or new-session validation.',curve=curve,cases=cases)
    (out/'summary.json').write_text(json.dumps(report,indent=2))
    fig,ax=plt.subplots(figsize=(8,5));x=[r['seconds'] for r in curve]
    ax.plot(x,[r['mean_episode_distance_px'] for r in curve],'o-',label='Mean error across starts')
    ax.plot(x,[r['p90_episode_mean_distance_px'] for r in curve],'o--',label='90th percentile across starts')
    ax.set_xlabel('Episode duration (s)');ax.set_ylabel('Mean position distance (px)');ax.legend();ax.grid(alpha=.3)
    fig.tight_layout();fig.savefig(out/'horizon_error.png',dpi=140);plt.close(fig)
    print(json.dumps(dict(initial_states=len(cases),curve=curve),indent=2))


if __name__=='__main__':main()
