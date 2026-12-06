"""Read-only error audit: local predictions versus accumulated recorded replay."""
import bisect
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from dynamics.config import ROOT
from dynamics.dataset import read_jsonl,_extract_session_pivots,features
from dynamics.preview_model import load_model
from dynamics.compare_recording import action_timeline
from dynamics.analyze_recording import communication_uncertainty
from dynamics.relative_coordinates import pivot_length,REPRESENTATION


def main():
    torch.set_num_threads(2)
    session='20261205_214343_466738'
    source=ROOT/'datasets/dynamics/raw'/session
    out=ROOT/'runs/dynamics/error_audit/relative_transitions_v1'
    out.mkdir(parents=True,exist_ok=True)
    model,checkpoint=load_model(ROOT/'runs/dynamics/train/relative_transitions_v1/best_model.pt')
    assert session in checkpoint['preprocessing']['validation_sessions']
    with (source/'tracks_actions.csv').open(newline='') as f:rows=list(csv.DictReader(f))
    meta=json.loads((source/'metadata.json').read_text());events=read_jsonl(source/'commands.jsonl')
    uncertain=communication_uncertainty(events)
    pivots,valid=_extract_session_pivots(rows,meta);assert valid
    center=pivots.mean(axis=0);angle=np.arctan2(*(pivots[1]-pivots[0])[::-1])
    rot=np.array([[np.cos(angle),np.sin(angle)],[-np.sin(angle),np.cos(angle)]])
    geometry=np.r_[((pivots-center)@rot.T).ravel(),1.];length=pivot_length(geometry);geometry[:8]/=length
    times=np.array([float(r['t_capture']) for r in rows]);t0=times[0]
    ack_times,ack_actions=action_timeline(events)
    def at(t):
        j=bisect.bisect_right(ack_times,t)-1
        if j<0:return None
        action=int(ack_actions[j]);elapsed=t-ack_times[j]
        earlier=ack_actions[:j];prior=next((int(a) for a in earlier[::-1] if a),0)
        if action==0:kind='stop_first_0.5s' if elapsed<.5 else 'stop_late'
        elif elapsed<.5:
            kind='reverse_first_0.5s' if prior and np.sign(prior)!=np.sign(action) else 'start_or_change_first_0.5s'
        else:kind='drive_steady'
        return action,kind,float(elapsed)
    h=checkpoint['history'];states=[]
    for r in rows:
        try:
            p=np.array([float(r['toy_x']),float(r['toy_y'])]);v=np.array([float(r['toy_vx']),float(r['toy_vy'])])
            states.append(np.r_[(p-center)@rot.T,v@rot.T]/length)
        except ValueError:states.append(np.full(4,np.nan))
    states=np.array(states);x=[];ids=[];excluded=dict(unknown=0,invalid_observation=0,gap=0,action_change_inside_step=0)
    for i in range(h-1,len(rows)-1):
        start=i-h+1;window=rows[start:i+2]
        if any(r['command_known']!='True' or r['communication_uncertain']=='True' for r in window) or any(a<times[i+1] and b>times[start] for a,b in uncertain):
            excluded['unknown']+=1;continue
        if any(r['observation_valid']!='True' for r in window) or not np.isfinite(states[start:i+2]).all():
            excluded['invalid_observation']+=1;continue
        if np.max(np.diff(times[start:i+2]))>.2:
            excluded['gap']+=1;continue
        if any(times[i]<t<=times[i+1] for t in ack_times):
            excluded['action_change_inside_step']+=1;continue
        actions=np.array([at(t)[0]/255 for t in times[start:i+1]])
        previous_dt=np.r_[times[start]-times[start-1] if start else 0.,np.diff(times[start:i+1])]
        age=np.array([times[k]-times[k-4:k+1].mean() if k>=4 else 0 for k in range(start,i+1)])
        x.append(features(states[start:i+1],actions,previous_dt,age,times[i+1]-times[i],geometry,REPRESENTATION));ids.append(i)
    ids=np.array(ids);dt=times[ids+1]-times[ids]
    predicted=model.predict_next(np.array(x),states[ids],dt)
    error=(predicted[:,:2]-states[ids+1,:2])*length
    observed_motion=(states[ids+1,:2]-states[ids,:2])*length
    predicted_motion=(predicted[:,:2]-states[ids,:2])*length
    entries=[]
    for j,i in enumerate(ids):
        action,kind,age=at(times[i])
        nearest=np.linalg.norm(states[i,:2]-geometry[:8].reshape(4,2),axis=1).min()*length
        observed_speed=np.linalg.norm(observed_motion[j])/dt[j];pred_speed=np.linalg.norm(predicted_motion[j])/dt[j]
        cos=float(np.dot(observed_motion[j],predicted_motion[j])/(np.linalg.norm(observed_motion[j])*np.linalg.norm(predicted_motion[j])+1e-12))
        entries.append(dict(frame_id=int(rows[i]['frame_id']),time_s=float(times[i]-t0),action=action,
            condition=kind,corner=bool(nearest<length*.1),nearest_pivot_px=float(nearest),dt_s=float(dt[j]),
            error_px=float(np.linalg.norm(error[j])),observed_motion_speed_px_s=float(observed_speed),
            predicted_motion_speed_px_s=float(pred_speed),direction_cos=cos))
    def stats(group):
        if not group:return dict(count=0)
        arr=lambda key:np.array([r[key] for r in group])
        return dict(count=len(group),median_error_px=float(np.median(arr('error_px'))),
            rmse_per_axis_px=float(np.sqrt(np.mean(arr('error_px')**2)/2)),
            p90_error_px=float(np.quantile(arr('error_px'),.9)),
            mean_observed_motion_speed=float(arr('observed_motion_speed_px_s').mean()),
            mean_predicted_motion_speed=float(arr('predicted_motion_speed_px_s').mean()),
            moving_direction_cos_median=float(np.median([r['direction_cos'] for r in group if r['observed_motion_speed_px_s']>100]))
                if any(r['observed_motion_speed_px_s']>100 for r in group) else None)
    summary=dict(session=session,held_out=True,policy='Every one-step prediction starts from observed history; no errors inherited from earlier predictions. Step containing an action change excluded.',
        exclusions=excluded,overall=stats(entries),
        by_condition={k:stats([r for r in entries if r['condition']==k]) for k in sorted({r['condition'] for r in entries})},
        by_action={str(a):stats([r for r in entries if r['action']==a]) for a in sorted({r['action'] for r in entries})},
        by_corner={str(k):stats([r for r in entries if r['corner']==k]) for k in [True,False]},
        worst_one_step=sorted(entries,key=lambda r:r['error_px'],reverse=True)[:12])
    # Diagnostic only: sensitivity to command-to-image timing. No parameter is
    # fitted, no dataset/model is modified, and this is not independent testing.
    lags=[0.,.05,.1,.15,.2,.3,.4]
    cohort=[j for j,i in enumerate(ids) if at(times[i-h+1]-.4) is not None
        and not any(a<times[i+1] and b>times[i-h+1]-.4 for a,b in uncertain)]
    timing=[]
    for lag in lags:
        xx=np.array(x)[cohort].copy()
        for k,j in enumerate(cohort):
            i=ids[j]
            for offset,t in enumerate(times[i-h+1:i+1]):xx[k,offset*13+10]=at(t-lag)[0]/255
        shifted=model.predict_next(xx,states[ids[cohort]],dt[cohort])
        distances=np.linalg.norm((shifted[:,:2]-states[ids[cohort]+1,:2])*length,axis=1)
        changed=[k for k,j in enumerate(cohort) if entries[j]['condition']!='drive_steady' and entries[j]['condition']!='stop_late']
        timing.append(dict(action_lag_s=lag,count=len(cohort),rmse_per_axis_px=float(np.sqrt(np.mean(distances**2)/2)),
            transition_count=len(changed),transition_rmse_per_axis_px=float(np.sqrt(np.mean(distances[changed]**2)/2))))
    summary['timing_sensitivity_diagnostic_only']=timing
    comparison=ROOT/'runs/dynamics/model_preview/recorded_actions_capture_timing_60s'
    with (comparison/'comparison.csv').open() as f:cumulative=list(csv.DictReader(f))
    origin=json.loads((comparison/'summary.json').read_text())['start_recording_seconds']
    for r in cumulative:
        r['action'],r['condition'],r['since_change_s']=at(t0+origin+float(r['elapsed_s']))
    first=next((i for i in range(len(cumulative)-2) if all(float(r['distance_px'])>100 for r in cumulative[i:i+3])),None)
    summary['first_sustained_100px']=cumulative[first] if first is not None else None
    summary['first_12s']=[r for r in cumulative if float(r['elapsed_s'])<=12][::10]
    with (out/'one_step.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(entries[0]));w.writeheader();w.writerows(entries)
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    fig,axes=plt.subplots(3,1,figsize=(13,9),sharex=True)
    tt=np.array([float(r['elapsed_s']) for r in cumulative]);absolute=tt+origin
    axes[0].plot(absolute,[float(r['distance_px']) for r in cumulative]);axes[0].set_ylabel('Accumulated distance (px)')
    axes[1].scatter([r['time_s'] for r in entries],[r['error_px'] for r in entries],s=4);axes[1].set_ylabel('One-step distance (px)')
    axes[2].step(ack_times-t0,ack_actions,where='post');axes[2].set_ylabel('ACK signed PWM');axes[2].set_xlabel('Recording time (s)')
    axes[2].set_xlim(origin,origin+60)
    for ax in axes:ax.grid(alpha=.3)
    fig.tight_layout();fig.savefig(out/'error_timeline.png',dpi=130);plt.close(fig)
    print(json.dumps({k:v for k,v in summary.items() if k not in ['worst_one_step','first_12s']},indent=2))
    print('Saved:',out)


if __name__=='__main__':main()
