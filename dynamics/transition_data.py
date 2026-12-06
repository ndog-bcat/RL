"""Keep safe visual histories through command changes; mask ambiguous targets."""
import bisect
import csv
import json
from pathlib import Path

import numpy as np

from .dataset import Trajectory,read_jsonl,_extract_session_pivots
from .analyze_recording import communication_uncertainty,invalid_command_after


class CommandTimeline:
    def __init__(self,events):
        self.commands=sorted([e for e in events if e.get('event')=='http' and e.get('success')
            and e.get('endpoint') in ('/motor','/stop')],key=lambda e:e['t_ack'])
        self.acks=np.array([e['t_ack'] for e in self.commands])
        self.changes=[];self.change_actions=[]
        for e in self.commands:
            action=e['pwm']*e['direction'] if e['endpoint']=='/motor' else 0
            if not self.change_actions or action!=self.change_actions[-1]:
                self.changes.append(e['t_ack']);self.change_actions.append(action)
        self.requests=sorted([e for e in events if e.get('event')=='action_request'],key=lambda e:e['t_request'])
        self.request_times=[e['t_request'] for e in self.requests]
        self.ambiguous=[]
        for e in events:
            if e.get('event')!='http' or e.get('endpoint') not in ('/motor','/stop'):continue
            j=bisect.bisect_right(self.acks,e['t_send'])-1
            old=self.commands[j] if j>=0 else None
            old_action=old['pwm']*old['direction'] if old and old['endpoint']=='/motor' else 0
            requested=e['pwm']*e['direction'] if e['endpoint']=='/motor' else 0
            refresh=(old is not None and e.get('success') and requested==old_action
                and (old_action==0 or e['t_ack']<old['t_send']+1.3))
            if not refresh:self.ambiguous.append((float(e['t_send']),float(e['t_ack'])))

    def at(self,t):
        j=bisect.bisect_right(self.acks,t)-1
        if j<0:return None
        e=self.commands[j];action=e['pwm']*e['direction'] if e['endpoint']=='/motor' else 0
        k=bisect.bisect_right(self.changes,t)-1
        q=bisect.bisect_right(self.request_times,t)-1
        requested=self.requests[q]['action'] if q>=0 else action
        pending=any(a<=t<b for a,b in self.ambiguous)
        return action/255,np.array([requested/255,min(2.,max(0.,t-self.changes[k])),float(pending)])

    def crosses_ambiguity(self,a,b):return any(start<b and end>a for start,end in self.ambiguous)


def load_transition_session(path,max_gap=.2):
    path=Path(path);meta=json.loads((path/'metadata.json').read_text())
    if not meta.get('ended_at') or not meta.get('workers_stopped'):raise ValueError('Recording is still active')
    with (path/'tracks_actions.csv').open(newline='') as f:rows=list(csv.DictReader(f))
    with (path/'observations.csv').open(newline='') as f:obs=list(csv.DictReader(f))
    if len(rows)!=len(obs) or any((a['frame_id'],a['t_capture'])!=(b['frame_id'],b['t_capture']) for a,b in zip(rows,obs)):
        raise ValueError('Observations and tracks do not match')
    events=read_jsonl(path/'commands.jsonl');timeline=CommandTimeline(events)
    uncertain=communication_uncertainty(events);cutoff=invalid_command_after(events,meta.get('schema',0)>=3)
    schedule=read_jsonl(path/'schedule.jsonl')
    requests={e['request_id']:e.get('t_request',e.get('t_start')) for e in schedule
        if e.get('event') in ('interval_request','interval_restarted')}
    discarded=[]
    for e in schedule:
        if e.get('event') in ('interval_interrupted','interval_aborted','interval_abandoned'):
            start=e.get('t_start',requests.get(e['request_id']));end=e.get('t')
            if start is not None and end is not None:discarded.append((start,end))
    pivots,has_geometry=_extract_session_pivots(rows,meta)
    if not has_geometry:raise ValueError(f'{path.name}: no stable pivot geometry')
    center=pivots.mean(axis=0);v=pivots[1]-pivots[0];theta=np.arctan2(v[1],v[0])
    rot=np.array([[np.cos(theta),np.sin(theta)],[-np.sin(theta),np.cos(theta)]])
    geometry=np.r_[((pivots-center)@rot.T).ravel(),1.]
    times=np.array([float(r['t_capture']) for r in rows]);ids=np.array([int(r['frame_id']) for r in rows])
    if np.any(np.diff(times)<=0) or np.any(np.diff(ids)<=0):raise ValueError('Non-increasing frame timeline')
    camera_ok=np.array([r.get('toy_detected')=='True' and r.get('observation_valid')=='True'
                       and r.get('velocity_valid')=='True' for r in rows])
    # Explicit camera exclusions survive regardless of measurement-window flags.
    exclusions=path/'camera_exclusions.json'
    excluded=set(json.loads(exclusions.read_text())['frame_ids']) if exclusions.exists() else set()
    states=np.full((len(rows),4),np.nan);actions=np.zeros(len(rows));context=np.zeros((len(rows),3));safe=np.zeros(len(rows),bool);mask=np.zeros(len(rows),bool)
    for i,(r,t) in enumerate(zip(rows,times)):
        command=timeline.at(t)
        if command is None:continue
        actions[i],context[i]=command
        try:
            states[i]=np.r_[(np.array([float(r['toy_x']),float(r['toy_y'])])-center)@rot.T,
                np.array([float(r['toy_vx']),float(r['toy_vy'])])@rot.T]
        except ValueError:continue
        safe[i]=(camera_ok[i] and ids[i] not in excluded and np.isfinite(states[i]).all()
            and r.get('command_known')=='True' and r.get('communication_uncertain')!='True'
            and t<cutoff and not any(a<=t<b for a,b in uncertain)
            and not any(a<=t<=b for a,b in discarded))
        if safe[i] and i and not (times[i]-times[i-1]>max_gap or ids[i]-ids[i-1]!=1):
            # A changed command's send/ACK interval has no point-target loss.
            mask[i]=not timeline.crosses_ambiguity(times[i-1],t)
    blocks=[];current=[]
    def flush():
        if len(current)>=2:
            ix=np.array(current);age=np.array([times[k]-np.mean(times[max(0,k-4):k+1]) for k in ix])
            blocks.append(Trajectory(path.name,len(blocks),-1,times[ix],states[ix],actions[ix],age,
                geometry.copy(),ids[ix],command_context=context[ix],supervision_mask=mask[ix]))
        current.clear()
    for i,t in enumerate(times):
        if current:
            previous=current[-1]
            broken=(not safe[i] or ids[i]!=ids[previous]+1 or t-times[previous]>max_gap
                or any(a<t and b>times[previous] for a,b in uncertain+discarded))
            if broken:flush()
        if safe[i]:current.append(i)
    flush()
    report=dict(session=path.name,frames=len(rows),retained_states=sum(len(b.times) for b in blocks),
        supervised_states=sum(int(b.supervision_mask.sum()) for b in blocks),
        masked_command_application_states=sum(int((~b.supervision_mask).sum()) for b in blocks),
        blocks=len(blocks),camera_exclusion_frames=len(excluded),
        policy='Observed histories retained through known HTTP command changes; ambiguous target intervals masked. Communication loss, invalid observations and camera exclusions break histories.')
    return blocks,report


def load_transition_dataset(root):
    blocks=[];reports=[]
    for p in sorted(Path(root).iterdir()):
        if p.is_dir() and (p/'metadata.json').exists():
            b,r=load_transition_session(p);blocks.extend(b);reports.append(r)
    if len(reports)<2:raise ValueError('Need at least two sessions')
    return blocks,reports
