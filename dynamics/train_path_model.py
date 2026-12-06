"""Fit a route from training sessions, then learn only signed route speed."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader,TensorDataset

from .config import ROOT
from .dataset import load_dataset,split_sessions,make_samples,make_rollout_sequences,rollout_refs
from .relative_coordinates import normalize_blocks,REPRESENTATION
from .path_model import ClosedPath,PathSpeedNet,PathDynamics,phase_features,PATH_REPRESENTATION
from .train_dynamics import evaluate_one_step,evaluate_rollout


def encode_sequences(path,seq):
    phase,speed=path.encode(seq.states)
    phase=np.unwrap(phase*2*np.pi,axis=1)/(2*np.pi)
    return phase.astype(np.float32),speed.astype(np.float32)


def rollout_loss(net,phase,speed,actions,previous_dt,age,next_dt,history,horizon,scale):
    hp=phase[:,:history];hv=speed[:,:history];loss=0.
    for k in range(horizon):
        sl=slice(k,k+history);dt=next_dt[:,k]
        x=phase_features(hp,hv,actions[:,sl],previous_dt[:,sl],age[:,sl],dt)
        rate=net(x)*scale
        predicted=hp[:,-1]+dt*rate
        # Unwrapped target retains direction and avoids a discontinuity at phase 0/1.
        error=(predicted-phase[:,history+k])/(dt.clamp(min=.001)*scale)
        loss=loss+torch.nn.functional.smooth_l1_loss(error,torch.zeros_like(error))
        hp=torch.cat((hp[:,1:],predicted[:,None]),dim=1)
        hv=torch.cat((hv[:,1:],rate[:,None]),dim=1)
    return loss/horizon


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',default='datasets/dynamics/train_sets/relative_transitions_v1')
    parser.add_argument('--validation-sessions',nargs='+',default=['20261205_214343_466738'])
    parser.add_argument('--run-name',default=None)
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--history',type=int,default=5)
    parser.add_argument('--epochs',type=int,default=120)
    parser.add_argument('--hidden-dim',type=int,default=64)
    parser.add_argument('--batch-size',type=int,default=128)
    parser.add_argument('--lr',type=float,default=.001)
    parser.add_argument('--weight-decay',type=float,default=.001)
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    if min(args.history,args.epochs,args.hidden_dim,args.batch_size)<1:parser.error('Counts must be positive')
    out=ROOT/'runs/dynamics/train'/(args.run_name or datetime.now().strftime('path_%Y%m%d_%H%M%S'))
    if out.exists():parser.error(f'Run already exists: {out}')
    torch.set_num_threads(2);torch.manual_seed(args.seed);np.random.seed(args.seed)
    blocks,reports=load_dataset(ROOT/args.dataset);blocks=normalize_blocks(blocks)
    train,val=split_sessions(blocks,args.validation_sessions)
    path,coverage=ClosedPath.fit(np.concatenate([b.states[:,:2] for b in train]))
    def projection_stats(group):
        d=np.concatenate([path.project(b.states[:,:2])[1]*b.length_scale_px for b in group])
        return dict(mean_distance_px=float(d.mean()),p90_distance_px=float(np.quantile(d,.9)))
    train_seq=make_rollout_sequences(train,history=args.history,horizon=5)
    val_seq=make_rollout_sequences(val,history=args.history,horizon=5)
    tp,tv=encode_sequences(path,train_seq);vp,vv=encode_sequences(path,val_seq)
    rates=np.diff(tp[:,args.history-1:],axis=1)/train_seq.next_dt
    scale=max(float(np.std(rates)),.001)
    prep=dict(representation=PATH_REPRESENTATION,input_representation=REPRESENTATION,
        train_sessions=sorted({b.session for b in train}),validation_sessions=sorted({b.session for b in val}),
        path_fit_sessions=sorted({b.session for b in train}),coordinate_unit='mean_of_six_pivot_pair_distances',
        rate_unit='signed_laps_per_second',path_perimeter=path.perimeter,rate_scale=scale,
        path_coverage=coverage,projection_train=projection_stats(train),projection_validation=projection_stats(val),
        train_sequences=len(tp),val_sequences=len(vp),history=args.history,input_dimension=args.history*6+1,
        dataset_reports=reports)
    out.mkdir(parents=True)
    (out/'preparation.json').write_text(json.dumps(prep,indent=2))
    (out/'path.json').write_text(json.dumps(dict(vertices=path.vertices.tolist(),fit_sessions=prep['path_fit_sessions']),indent=2))
    fig,ax=plt.subplots(figsize=(7,7))
    for group,color,label in [(train,'gray','Train observations'),(val,'orange','Held-out observations')]:
        points=np.concatenate([b.states[:,:2] for b in group]);ax.scatter(points[::3,0],points[::3,1],s=1,c=color,label=label,alpha=.3)
    route=np.vstack((path.vertices,path.vertices[0]));ax.plot(route[:,0],route[:,1],'b-',label='Path fitted on train only')
    ax.set_aspect('equal');ax.invert_yaxis();ax.legend();ax.set_xlabel('Normalized x');ax.set_ylabel('Normalized y')
    fig.savefig(out/'path_fit.png',dpi=140);plt.close(fig)
    print(json.dumps({k:prep[k] for k in ['train_sequences','val_sequences','input_dimension','projection_train','projection_validation']},indent=2),flush=True)
    if args.prepare_only:
        print('Preparation only; speed model training was not started. Saved:',out);return
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net=PathSpeedNet(args.history,args.hidden_dim).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=args.weight_decay)
    tensor=lambda a:torch.as_tensor(a,dtype=torch.float32)
    train_t=[tensor(a) for a in (tp,tv,train_seq.actions,train_seq.prev_dt,train_seq.vel_age,train_seq.next_dt)]
    val_t=[tensor(a).to(device) for a in (vp,vv,val_seq.actions,val_seq.prev_dt,val_seq.vel_age,val_seq.next_dt)]
    loader=DataLoader(TensorDataset(*train_t),batch_size=args.batch_size,shuffle=True)
    best=float('inf');weights=None;log=[];began=time.perf_counter()
    print(f'Device: {device} | path speed model | hidden={args.hidden_dim} | epochs={args.epochs}',flush=True)
    for epoch in range(1,args.epochs+1):
        net.train();total=0.
        for batch in loader:
            batch=[a.to(device) for a in batch];opt.zero_grad()
            loss=rollout_loss(net,*batch,args.history,5,scale);loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step();total+=loss.item()*len(batch[0])
        net.eval()
        with torch.no_grad():vl=float(rollout_loss(net,*val_t,args.history,5,scale))
        if vl<best:best=vl;weights={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        log.append(dict(epoch=epoch,train_loss=total/len(tp),val_loss=vl))
        if epoch==1 or epoch%10==0 or epoch==args.epochs:
            print(f'Epoch {epoch}/{args.epochs} | train {total/len(tp):.4f} | val {vl:.4f} | {(time.perf_counter()-began)/60:.1f}min',flush=True)
    net.load_state_dict(weights)
    checkpoint=dict(representation=PATH_REPRESENTATION,state_dict=weights,history=args.history,
        hidden_dim=args.hidden_dim,path_vertices=path.vertices.tolist(),rate_scale=scale,preprocessing=prep)
    torch.save(checkpoint,out/'best_model.pt')
    (out/'config.json').write_text(json.dumps(vars(args),indent=2))
    adapter=PathDynamics(path,net,args.history,scale,device)
    samples=make_samples(val,history=args.history)
    metrics=dict(one_step=evaluate_one_step(adapter,samples),training_log=log)
    for horizon in (5,10):metrics[f'rollout_{horizon}'],_=evaluate_rollout(adapter,samples,horizon,args.history)
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
    print(json.dumps({k:v for k,v in metrics.items() if k!='training_log'},indent=2));print('Saved:',out)


if __name__=='__main__':main()
