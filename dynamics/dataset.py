"""Session-disjoint image-plane dynamics data. Never interpolate invalid observations."""
from dataclasses import dataclass
import bisect
import csv
import json
from pathlib import Path

import numpy as np

from .analyze_recording import communication_uncertainty, invalid_command_after
from .relative_coordinates import LEGACY, REPRESENTATION,TRANSITION_REPRESENTATION


@dataclass
class Trajectory:
    session: str
    block: int
    trial: int
    times: np.ndarray
    states: np.ndarray
    actions: np.ndarray
    velocity_age: np.ndarray
    geometry: np.ndarray
    frame_ids: np.ndarray
    length_scale_px: float = 1.
    representation: str = LEGACY
    command_context: np.ndarray | None = None
    supervision_mask: np.ndarray | None = None


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line]


def _finite(row, names):
    try:
        return np.isfinite([float(row[name]) for name in names]).all()
    except (ValueError, KeyError, TypeError):
        return False


def _extract_session_pivots(rows, meta):
    cols = [f'pivot_{i}_{axis}' for i in range(4) for axis in ('x', 'y')]
    pts = []
    for r in rows:
        if _finite(r, cols):
            pts.append([float(r[c]) for c in cols])
    if len(pts) >= 10:
        arr = np.asarray(pts, dtype=float).reshape(-1, 4, 2)
        if float(arr.std(axis=0).max()) < 3.0:
            return np.median(arr, axis=0), True
    pivots = np.asarray(meta.get('pivots_fixed'), dtype=float)
    pivot_movement_flag = any(r.get('pivots_moved') == 'True' for r in rows)
    if pivots.shape == (4, 2) and np.isfinite(pivots).all() and not pivot_movement_flag:
        return pivots, True
    return None, False


def load_session(path, max_gap=.2, support_frames=5, action_lag_s=0.):
    if not np.isfinite(action_lag_s) or not 0 <= action_lag_s <= 1:
        raise ValueError('action_lag_s must be finite and in 0..1 seconds')
    path = Path(path)
    meta = json.loads((path/'metadata.json').read_text(encoding='utf-8'))
    if not meta.get('ended_at') or not meta.get('workers_stopped'):
        raise ValueError(f'{path.name}: recording has not stopped cleanly')
    with (path/'tracks_actions.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    with (path/'observations.csv').open(encoding='utf-8', newline='') as f:
        observations = list(csv.DictReader(f))
    if len(rows) != len(observations) or any(
            a['frame_id'] != b['frame_id'] or a['t_capture'] != b['t_capture']
            for a,b in zip(rows, observations)):
        raise ValueError(f'{path.name}: observations/tracks rows disagree')
    events = read_jsonl(path/'commands.jsonl')
    schedule = read_jsonl(path/'schedule.jsonl')
    discarded = {e['request_id'] for e in schedule if e.get('event') in
                 ('interval_interrupted','interval_aborted','interval_abandoned')}
    started = {e['request_id']: e['t_ack'] for e in schedule if e.get('event')=='interval_started'}
    windows = sorted((started[e['request_id']], e['t'], e['request_id']) for e in schedule
                     if e.get('event')=='interval_end' and e.get('valid',True)
                     and e['request_id'] in started and e['request_id'] not in discarded)
    window_starts = [w[0] for w in windows]
    uncertain = communication_uncertainty(events)
    cutoff = invalid_command_after(events, meta.get('schema',0)>=3)
    commands = sorted((e for e in events if e.get('event')=='http' and e.get('success')
                       and e.get('endpoint') in ('/motor','/stop')), key=lambda e:e['t_ack'])
    ack_times = [e['t_ack'] for e in commands]
    ambiguous_requests = []
    for event in events:
        if event.get('event')!='http' or event.get('endpoint') not in ('/motor','/stop'):
            continue
        j = bisect.bisect_right(ack_times,event['t_send'])-1
        previous = commands[j] if j>=0 else None
        requested = event['pwm']*event['direction'] if event['endpoint']=='/motor' else 0
        old = previous['pwm']*previous['direction'] if previous and previous['endpoint']=='/motor' else 0
        safe_refresh = (previous is not None and event.get('success') and requested==old
                        and (old==0 or event['t_ack']<previous['t_send']+1.3))
        if not safe_refresh:ambiguous_requests.append((event['t_send'],event['t_ack']))
    pivots, has_geometry = _extract_session_pivots(rows, meta)
    pivot_movement_flag = any(r.get('pivots_moved')=='True' for r in rows)
    if has_geometry:
        center = pivots.mean(axis=0)
        vec = pivots[1] - pivots[0]
        theta = float(np.arctan2(vec[1], vec[0]))
        c, sn = np.cos(-theta), np.sin(-theta)
        rot = np.array([[c, -sn], [sn, c]], dtype=float)
        pivots_local = (pivots - center) @ rot.T
        geometry = np.r_[pivots_local.ravel(), 1.]
    else:
        center = np.zeros(2)
        rot = np.eye(2, dtype=float)
        geometry = np.zeros(9)
    times = np.array([float(r['t_capture']) for r in rows])
    ids = np.array([int(r['frame_id']) for r in rows])
    if np.any(np.diff(times)<=0) or np.any(np.diff(ids)<=0):
        raise ValueError(f'{path.name}: timestamps/frame IDs must increase')
    trials = np.full(len(rows),-1,int)
    action = np.full(len(rows),np.nan)
    base = np.zeros(len(rows),bool)
    valid = np.zeros(len(rows),bool)
    age = np.full(len(rows),np.nan)
    states = np.full((len(rows),4),np.nan)
    for i,(row,t) in enumerate(zip(rows,times)):
        w = bisect.bisect_right(window_starts,t)-1
        if w>=0 and t<windows[w][1]:
            trials[i] = windows[w][2]
        j = bisect.bisect_right(ack_times,t)-1
        if j<0:
            continue
        command = commands[j]
        signed_pwm = int(command['pwm'])*int(command['direction']) if command['endpoint']=='/motor' else 0
        recorded_action = float(row['acked_action']) if row.get('acked_action') else np.nan
        source_action_matches = recorded_action==signed_pwm
        aligned = t-action_lag_s
        lag_known = True
        if action_lag_s:
            k=bisect.bisect_right(ack_times,aligned)-1
            trial=bisect.bisect_right(window_starts,aligned)-1
            lag_known = (k>=0 and trial>=0 and aligned<windows[trial][1] and aligned<cutoff
                and not any(start<=aligned<end for start,end in uncertain)
                and not any(start<=aligned<end for start,end in ambiguous_requests)
                and not any(start<t and end>aligned for start,end in uncertain))
            if k>=0:
                delayed_command=commands[k]
                signed_pwm=int(delayed_command['pwm'])*int(delayed_command['direction']) if delayed_command['endpoint']=='/motor' else 0
        base[i] = (trials[i]>=0 and t<cutoff and row.get('command_known')=='True'
            and row.get('measurement_valid','True')=='True'
            and not any(start<=t<end for start,end in ambiguous_requests)
            and row.get('communication_uncertain','False')!='True'
            and source_action_matches and lag_known
            and _finite(row,('toy_x','toy_y'))
            and not any(start<=t<end for start,end in uncertain))
        action[i] = signed_pwm/255.
        if _finite(row,('toy_x','toy_y','toy_vx','toy_vy')):
            pos_l = rot @ np.array([float(row['toy_x'])-center[0], float(row['toy_y'])-center[1]])
            vel_l = rot @ np.array([float(row['toy_vx']), float(row['toy_vy'])])
            states[i] = [pos_l[0], pos_l[1], vel_l[0], vel_l[1]]
        if i>=support_frames-1 and row.get('observation_valid')=='True' and row.get('velocity_valid')=='True':
            sl = slice(i-support_frames+1,i+1)
            valid[i] = (base[sl].all() and np.all(trials[sl]>=0)
                and np.all(np.diff(ids[sl])==1) and np.max(np.diff(times[sl]))<=max_gap
                and np.isfinite(states[i]).all())
            if valid[i]:age[i] = t-times[sl].mean()
    blocks = []
    current = []
    def flush():
        if len(current)>=2:
            ix = np.array(current)
            blocks.append(Trajectory(path.name,len(blocks),int(trials[ix[0]]),times[ix],states[ix],
                                     action[ix],age[ix],geometry.copy(),ids[ix]))
        current.clear()
    for i in range(len(rows)):
        contiguous = (current and ids[i]==ids[current[-1]]+1
                      and times[i]-times[current[-1]]<=max_gap and trials[i]>=0)
        if not valid[i] or (current and not contiguous):flush()
        if valid[i]:current.append(i)
    flush()
    report = dict(session=path.name,frames=len(rows),observation_valid=sum(r.get('observation_valid')=='True' for r in rows),
        action_and_measurement_valid=int(base.sum()),velocity_support_valid=int(valid.sum()),
        same_output_keepalive_frames_retained=sum(bool(base[i] and r.get('command_in_flight')=='True') for i,r in enumerate(rows)),
        blocks=len(blocks),longest_block=max((len(b.times) for b in blocks),default=0),
        complete_trials=len(windows),discarded_trials=len(discarded),completed=meta.get('completed'),
        geometry_source='observed_pivots_median' if has_geometry else 'raw_pixel_origin',
        pivot_movement_flag=pivot_movement_flag,
        velocity_age_ms_median=float(np.nanmedian(age)*1000) if valid.any() else None,
        reversal_delay_s=meta.get('reverse_delay_s'),action_lag_s=action_lag_s,action_change_transitions=sum(
            int(np.count_nonzero(np.diff(b.actions))) for b in blocks))
    return blocks, report


def load_dataset(root, max_gap=.2, action_lag_s=0.):
    paths = sorted(p for p in Path(root).iterdir() if p.is_dir() and (p/'metadata.json').exists())
    if len(paths)<2:raise ValueError('Need at least two sessions for a disjoint train/validation split')
    blocks, reports = [], []
    for path in paths:
        new, report = load_session(path,max_gap=max_gap,action_lag_s=action_lag_s)
        blocks.extend(new);reports.append(report)
    return blocks,reports


def split_sessions(blocks, validation_sessions=None):
    sessions = sorted({b.session for b in blocks})
    validation = set(validation_sessions or sessions[-1:])
    if not validation.issubset(sessions):raise ValueError('Unknown validation session')
    train = [b for b in blocks if b.session not in validation]
    val = [b for b in blocks if b.session in validation]
    if not train or not val:raise ValueError('Both train and validation need valid trajectories')
    return train,val


def feature_names(history=5, representation=LEGACY):
    motion = (tuple(f'toy_minus_pivot_{i}_{axis}' for i in range(4) for axis in ('x','y'))
              + ('vx','vy')) if representation in (REPRESENTATION,TRANSITION_REPRESENTATION) else ('x','y','vx','vy')
    extra=('requested_action','action_age','command_in_flight') if representation==TRANSITION_REPRESENTATION else ()
    names = [f'h{j}_{name}' for j in range(history) for name in
             motion+('action','previous_dt','velocity_age')+extra]
    return names+['next_dt']+[f'pivot_{i}_{axis}' for i in range(4) for axis in ('dx','dy')]+['geometry_valid']


def features(states,actions,previous_dt,velocity_age,dt,geometry,representation=LEGACY,context=None):
    if representation in (REPRESENTATION,TRANSITION_REPRESENTATION):
        pivots = np.asarray(geometry[:8]).reshape(4,2)
        relative = states[:,None,:2] - pivots[None,:,:]
        motion = np.column_stack((relative.reshape(len(states),8),states[:,2:]))
        geometry = np.r_[(pivots-pivots.mean(axis=0)).ravel(),geometry[8]]
    elif representation == LEGACY:
        motion = states
    else:
        raise ValueError(f'Unknown representation: {representation}')
    rows = np.column_stack((motion,actions,previous_dt,velocity_age))
    if representation==TRANSITION_REPRESENTATION:
        if context is None:raise ValueError('Transition representation requires command context')
        rows=np.column_stack((rows,context))
    return np.r_[rows.ravel(),dt,geometry]


@dataclass
class Samples:
    x: np.ndarray
    state: np.ndarray
    next_state: np.ndarray
    dt: np.ndarray
    refs: list


@dataclass
class RolloutSequences:
    states: np.ndarray
    actions: np.ndarray
    prev_dt: np.ndarray
    vel_age: np.ndarray
    next_dt: np.ndarray
    geometry: np.ndarray
    context: np.ndarray | None = None
    mask: np.ndarray | None = None


def make_samples(blocks,history=5):
    x,s,n,dt,refs = [],[],[],[],[]
    for block in blocks:
        prev_dt = np.r_[0.,np.diff(block.times)]
        for i in range(history-1,len(block.times)-1):
            if block.supervision_mask is not None and not block.supervision_mask[i+1]:continue
            sl = slice(i-history+1,i+1)
            delta = block.times[i+1]-block.times[i]
            context=block.command_context[sl] if block.command_context is not None else None
            x.append(features(block.states[sl],block.actions[sl],prev_dt[sl],block.velocity_age[sl],delta,block.geometry,block.representation,context))
            s.append(block.states[i]);n.append(block.states[i+1]);dt.append(delta);refs.append((block,i))
    if not x:raise ValueError(f'No continuous transitions for history={history}')
    return Samples(np.asarray(x),np.asarray(s),np.asarray(n),np.asarray(dt),refs)


def make_rollout_sequences(blocks, history=5, horizon=5):
    st, ac, pdt, vage, ndt, geom,context,masks = [], [], [], [], [], [],[],[]
    for block in blocks:
        prev_dt = np.r_[0., np.diff(block.times)]
        all_dt = np.diff(block.times)
        for i in range(history - 1, len(block.times) - horizon):
            if block.supervision_mask is not None and not block.supervision_mask[i+1]:continue
            sl = slice(i - history + 1, i + horizon + 1)
            st.append(block.states[sl])
            ac.append(block.actions[sl])
            pdt.append(prev_dt[sl])
            vage.append(block.velocity_age[sl])
            ndt.append(all_dt[i : i + horizon])
            geom.append(block.geometry)
            context.append(block.command_context[sl] if block.command_context is not None else np.zeros((history+horizon,3)))
            masks.append(block.supervision_mask[sl] if block.supervision_mask is not None else np.ones(history+horizon,bool))
    if not st:
        raise ValueError(f'No continuous sequences for history={history}, horizon={horizon}')
    return RolloutSequences(
        states=np.asarray(st, dtype=np.float32),
        actions=np.asarray(ac, dtype=np.float32),
        prev_dt=np.asarray(pdt, dtype=np.float32),
        vel_age=np.asarray(vage, dtype=np.float32),
        next_dt=np.asarray(ndt, dtype=np.float32),
        geometry=np.asarray(geom, dtype=np.float32),
        context=np.asarray(context,dtype=np.float32),mask=np.asarray(masks,dtype=np.float32),
    )


def rollout_refs(samples,horizon):
    return [(b,i) for b,i in samples.refs if i+horizon<len(b.times)]
