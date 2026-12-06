"""Audit which completed transition trials survive the dynamics loader."""
import csv
import json
from pathlib import Path

import numpy as np

from dynamics.config import ROOT
from dynamics.dataset import load_session,read_jsonl


def main():
    dataset=ROOT/'datasets/dynamics/train_sets/relative_transitions_v1'
    session='20261206_044958_373857';root=dataset/session
    with (root/'tracks_actions.csv').open(newline='') as f:rows=list(csv.DictReader(f))
    times=np.array([float(r['t_capture']) for r in rows]);ids=np.array([int(r['frame_id']) for r in rows])
    schedule=read_jsonl(root/'schedule.jsonl')
    discarded={e['request_id'] for e in schedule if e['event'] in ('interval_interrupted','interval_aborted','interval_abandoned')}
    ends={e['request_id']:e for e in schedule if e['event']=='interval_end' and e.get('valid',True) and e['request_id'] not in discarded}
    starts={e['request_id']:e for e in schedule if e['event']=='interval_started' and e['request_id'] in ends}
    report={}
    for lag in (0.,.2):
        blocks,loader_report=load_session(root,action_lag_s=lag)
        retained={int(fid) for b in blocks for fid in b.frame_ids}
        one_targets={int(fid) for b in blocks for fid in b.frame_ids[5:]}
        five_targets={int(fid) for b in blocks if len(b.times)>=10 for fid in b.frame_ids[5:]}
        validmask=np.array([r['observation_valid']=='True' for r in rows])
        knownmask=np.array([r['command_known']=='True' and r['communication_uncertain']=='False' for r in rows])
        measurement=np.array([r.get('measurement_valid')=='True' for r in rows])
        groups={}
        for name,kinds in [('reverse',{'reverse_drive'}),('motor_off',{'stop_coast','reverse_coast'})]:
            trials=[]
            for rid,e in starts.items():
                if e.get('kind') not in kinds:continue
                onset=float(e['t_ack'])
                ix=np.flatnonzero((times>=onset)&(times<onset+.5))
                first_retained=[float(t-onset) for b in blocks for t in b.times if onset<=t<float(ends[rid]['t'])]
                first_target=[float(b.times[i]-onset) for b in blocks for i in range(5,len(b.times))
                              if onset<=b.times[i]<float(ends[rid]['t'])]
                # A rollout spanning onset learns the change, rather than only post-change motion.
                bridges=sum(1 for b in blocks for i in range(4,len(b.times)-5)
                            if b.times[i]<onset<=b.times[i+5])
                history_bridges=sum(1 for b in blocks for i in range(4,len(b.times)-1)
                                    if b.times[i-4]<onset<=b.times[i])
                one_count=sum(int(ids[i]) in one_targets for i in ix)
                trials.append(dict(index=e['index'],request_id=rid,kind=e['kind'],raw_frames=len(ix),
                    observation_valid=int(validmask[ix].sum()),known_command=int(knownmask[ix].sum()),
                    known_and_observed=int((validmask[ix]&knownmask[ix]).sum()),
                    measurement_valid=int(measurement[ix].sum()),
                    retained_state_frames=sum(int(ids[i]) in retained for i in ix),
                    one_step_target_frames=one_count,five_step_target_frames=sum(int(ids[i]) in five_targets for i in ix),
                    first_retained_state_delay_s=min(first_retained) if first_retained else None,
                    first_one_step_target_delay_s=min(first_target) if first_target else None,
                    five_step_rollouts_crossing_onset=bridges,one_step_histories_crossing_onset=history_bridges))
            totals={key:sum(r[key] for r in trials) for key in ['raw_frames','observation_valid','known_command',
                'known_and_observed','measurement_valid','retained_state_frames','one_step_target_frames',
                'five_step_target_frames','five_step_rollouts_crossing_onset','one_step_histories_crossing_onset']}
            delays=[r['first_one_step_target_delay_s'] for r in trials if r['first_one_step_target_delay_s'] is not None]
            groups[name]=dict(completed_events=len(trials),events_with_any_first_half_second_target=sum(r['one_step_target_frames']>0 for r in trials),
                events_with_rollout_crossing_onset=sum(r['five_step_rollouts_crossing_onset']>0 for r in trials),
                median_first_target_delay_s=float(np.median(delays)) if delays else None,totals=totals,trials=trials)
        report[str(lag)]=dict(loader_report=loader_report,groups=groups)
    # Count change edges that appear in actual train samples, not merely loader blocks.
    training_sessions=['20261205_211928_594808','20261205_212525_595123','20261205_213607_448809',session]
    edges=[];input_changes=0;future_changes=0;sequences=0
    for name in training_sessions:
        blocks,_=load_session(dataset/name)
        edge_count=sum(int(np.count_nonzero(np.diff(b.actions))) for b in blocks)
        edges.append(dict(session=name,action_change_edges_in_blocks=edge_count))
        for b in blocks:
            for i in range(4,len(b.times)-5):
                sequences+=1
                input_changes+=int(np.any(np.diff(b.actions[i-4:i+1])!=0))
                future_changes+=int(np.any(np.diff(b.actions[i:i+5])!=0))
    result=dict(session=session,first_transition_window_seconds=.5,history=5,rollout_steps=5,
        definitions='Counts are unique image frames per completed event, not independent trials. Motor-off includes planned stop after reversal; internal reversal coast is separate.',
        training_block_change_edges=edges,training_five_step_sequences=sequences,
        sequences_with_action_change_in_input_history=input_changes,sequences_with_action_change_in_prediction=future_changes,
        versions=report)
    out=ROOT/'runs/dynamics/error_audit/transition_coverage';out.mkdir(parents=True,exist_ok=True)
    (out/'summary.json').write_text(json.dumps(result,indent=2))
    compact={k:v for k,v in result.items() if k!='versions'}
    compact['versions']={lag:{name:{k:v for k,v in group.items() if k!='trials'} for name,group in data['groups'].items()} for lag,data in report.items()}
    print(json.dumps(compact,indent=2));print('Saved:',out)


if __name__=='__main__':main()
