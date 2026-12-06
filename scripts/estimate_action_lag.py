"""Select an effective action lag on training sessions only, with a frozen model."""
import argparse
import bisect
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from dynamics.config import ROOT
from dynamics.dataset import read_jsonl,_extract_session_pivots,features
from dynamics.relative_coordinates import pivot_length,REPRESENTATION
from dynamics.preview_model import load_model
from dynamics.compare_recording import action_timeline
from dynamics.analyze_recording import communication_uncertainty,measurement_windows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,default=ROOT/'runs/dynamics/train/relative_transitions_v1/best_model.pt')
    parser.add_argument('--out',type=Path,default=ROOT/'runs/dynamics/alignment/train_only_v2.json')
    args=parser.parse_args();torch.set_num_threads(2)
    if args.out.exists():parser.error(f'Report already exists: {args.out}')
    model,c=load_model(args.model)
    config=json.loads((args.model.parent/'config.json').read_text())
    dataset=ROOT/config['dataset'];validation=c['preprocessing']['validation_sessions']
    # Enumerate only: validation CSVs are not loaded, predicted, or scored.
    train_sessions=c['preprocessing']['train_sessions']
    candidates=np.array([0.,.05,.1,.15,.2,.25,.3,.4])
    contexts={}
    xs=[];states_in=[];targets=[];deltas=[];lengths=[];histories=[];session_ids=[];transitions=[]
    h=c['history']
    for session in train_sessions:
        if session in validation:raise ValueError('Training/validation overlap')
        root=dataset/session
        events=read_jsonl(root/'commands.jsonl');times,actions=action_timeline(events)
        uncertain=communication_uncertainty(events);contexts[session]=(times,actions)
        with (root/'tracks_actions.csv').open(newline='') as f:rows=list(csv.DictReader(f))
        stamps=np.array([float(r['t_capture']) for r in rows])
        meta=json.loads((root/'metadata.json').read_text());pivots,valid=_extract_session_pivots(rows,meta)
        if not valid:raise ValueError(f'Missing pivots: {session}')
        center=pivots.mean(axis=0);v=pivots[1]-pivots[0];theta=np.arctan2(v[1],v[0])
        rot=np.array([[np.cos(theta),np.sin(theta)],[-np.sin(theta),np.cos(theta)]])
        geometry=np.r_[((pivots-center)@rot.T).ravel(),1.];length=pivot_length(geometry);geometry[:8]/=length
        states=[]
        for r in rows:
            try:states.append(np.r_[(np.array([float(r['toy_x']),float(r['toy_y'])])-center)@rot.T,
                np.array([float(r['toy_vx']),float(r['toy_vy'])])@rot.T]/length)
            except ValueError:states.append(np.full(4,np.nan))
        states=np.array(states)
        for i in range(h-1,len(rows)-1):
            start=i-h+1;a=stamps[start]-.4;z=stamps[i+1]
            if a<times[0] or any(s<z and e>a for s,e in uncertain):continue
            if any(r['observation_valid']!='True' for r in rows[start:i+2]):continue
            if not np.isfinite(states[start:i+2]).all() or np.max(np.diff(stamps[start:i+2]))>.2:continue
            left=max(0,bisect.bisect_left(stamps,a))
            if any(r['command_known']!='True' or r['communication_uncertain']=='True' for r in rows[left:i+2]):continue
            if any(stamps[i]<t<=z for t in times):continue
            ht=stamps[start:i+1]
            act=np.array([actions[bisect.bisect_right(times,t)-1]/255 for t in ht])
            pdt=np.r_[stamps[start]-stamps[start-1] if start else 0.,np.diff(ht)]
            age=np.array([stamps[k]-stamps[max(0,k-4):k+1].mean() for k in range(start,i+1)])
            xs.append(features(states[start:i+1],act,pdt,age,z-stamps[i],geometry,REPRESENTATION))
            states_in.append(states[i]);targets.append(states[i+1]);deltas.append(z-stamps[i]);lengths.append(length)
            histories.append(ht);session_ids.append(session)
            j=bisect.bisect_right(times,stamps[i])-1;transitions.append(stamps[i]-times[j]<.5)
    transitions=np.array(transitions);session_ids=np.array(session_ids)
    if not xs or not transitions.any():raise ValueError('No common training transition cohort')
    base_x=np.array(xs);state=np.array(states_in);target=np.array(targets);dt=np.array(deltas)
    lengths=np.array(lengths);curves=[];baseline={}
    for lag in candidates:
        x=base_x.copy()
        for n,session in enumerate(session_ids):
            ts,actions=contexts[session]
            for offset,t in enumerate(histories[n]-lag):
                x[n,offset*13+10]=actions[bisect.bisect_right(ts,t)-1]/255
        pred=model.predict_next(x,state,dt)
        sq=np.mean(((pred[:,:2]-target[:,:2])*lengths[:,None])**2,axis=1)
        per_session={};ratios=[]
        for session in train_sessions:
            ix=(session_ids==session)&transitions
            if not ix.any():continue
            mse=float(sq[ix].mean())
            if lag==0:baseline[session]=max(mse,1e-12)
            ratios.append(mse/baseline[session])
            per_session[session]=dict(count=int(ix.sum()),transition_rmse_px=float(np.sqrt(mse)))
        curves.append(dict(lag_s=float(lag),equal_session_relative_mse=float(np.mean(ratios)),
            overall_rmse_px=float(np.sqrt(sq.mean())),per_session=per_session))
    best=min(curves,key=lambda r:r['equal_session_relative_mse'])
    report=dict(selected_action_lag_s=best['lag_s'],train_sessions=train_sessions,
        validation_sessions_excluded=validation,dataset=str(dataset.resolve()),
        frozen_model=str(args.model.resolve()),model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
        cohort_samples=len(base_x),transition_samples=int(transitions.sum()),candidates=curves,
        cohort_policy='Training-session observations with known commands, valid initial/target states, no uncertainty or frame gaps. Includes known transition frames outside completed measurement windows for lag diagnosis; training filters are preserved separately.',
        selection='Minimum equal-session mean transition MSE relative to lag 0 on common training-only samples',
        interpretation='Effective model alignment parameter; not a physical camera-delay measurement. Held-out performance requires retraining and separate evaluation.')
    args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
