"""Camera evidence for PWM calibration; no physical route or encoder assumed."""
from dataclasses import asdict,dataclass

import numpy as np


@dataclass(frozen=True)
class MotionThresholds:
    displacement_px: float
    speed_px_s: float
    noise_radius_px: float
    noise_speed_px_s: float
    sample_hz: float


def velocities(samples,window=5,max_gap=.25):
    """Causal velocity vectors, invalidating gaps rather than filling them with zeros."""
    result=[]
    for i in range(window-1,len(samples)):
        chunk=np.array(samples[i-window+1:i+1],float)
        if not np.isfinite(chunk).all() or np.max(np.diff(chunk[:,0]))>max_gap:
            continue
        t=chunk[:,0]-chunk[:,0].mean()
        if t@t<=1e-10:
            continue
        v=(t[:,None]*chunk[:,1:]).sum(axis=0)/(t@t)
        result.append((float(chunk[-1,0]),v))
    return result


def baseline_thresholds(samples,min_distance=8.,min_speed=8.,min_duration=1.8):
    a=np.asarray(samples,float)
    if a.ndim!=2 or a.shape[1]!=3 or len(a)<15 or not np.isfinite(a).all():
        raise ValueError('Need >=15 valid stationary toy observations')
    if np.any(np.diff(a[:,0])<=0) or np.max(np.diff(a[:,0]))>.25:
        raise ValueError('Tracking gaps in baseline; improve toy detection')
    duration=a[-1,0]-a[0,0]
    if duration<min_duration:
        raise ValueError('Baseline is too short')
    t=a[:,0]-a[:,0].mean()
    drift=np.linalg.norm((t[:,None]*a[:,1:]).sum(axis=0)/(t@t))
    if drift>min_speed:
        raise ValueError('Toy is moving during baseline; stop and keep camera fixed')
    center=np.median(a[:,1:],axis=0)
    radius=float(np.quantile(np.linalg.norm(a[:,1:]-center,axis=1),.95))
    estimates=velocities(a)
    if len(estimates)<5:
        raise ValueError('Not enough valid baseline velocity estimates')
    noise_speed=float(np.quantile([np.linalg.norm(v) for _,v in estimates],.95))
    return MotionThresholds(max(min_distance,4*radius),max(min_speed,3*noise_speed),
                            radius,noise_speed,(len(a)-1)/duration)


def evaluate_motion(samples,thresholds,start,end,*,sustain=.30,min_coverage=.75,max_speed=5000.,max_gap=.35):
    """Require sustained speed AND displacement beyond the stationary noise floor."""
    a=np.asarray(samples,float)
    result={'valid':False,'meaningful_motion':None,'reason':'insufficient observations',
            'samples':len(a),'median_speed_px_s':None,'p90_speed_px_s':None,
            'displacement_px':None,'moving_fraction':None,'coverage':0.}
    if a.ndim!=2 or a.shape[1]!=3 or len(a)<6 or not np.isfinite(a).all():
        return result
    if np.any(np.diff(a[:,0])<=0):
        result['reason']='non-increasing timestamps'
        return result
    coverage=(a[-1,0]-a[0,0])/max(end-start,1e-6)
    result['coverage']=float(coverage)
    if coverage<min_coverage or np.max(np.diff(a[:,0]))>max_gap:
        result['reason']='tracking gap or poor coverage; not a stationary result'
        return result
    steps=np.linalg.norm(np.diff(a[:,1:],axis=0),axis=1)/np.diff(a[:,0])
    if steps.max()>max_speed:
        result['reason']='implausible tracking jump'
        return result
    estimates=velocities(a)
    if len(estimates)<3:
        return result
    speeds=np.array([np.linalg.norm(v) for _,v in estimates])
    origin=np.median(a[:3,1:],axis=0)
    radii=np.linalg.norm(a[:,1:]-origin,axis=1)
    displacement=float(np.quantile(radii,.90))
    active=[]
    longest=0.
    run_start=None
    previous=None
    for t,v in estimates:
        index=int(np.searchsorted(a[:,0],t))
        moving=np.linalg.norm(v)>thresholds.speed_px_s and radii[index]>thresholds.displacement_px
        active.append(moving)
        if moving:
            if run_start is None or (previous is not None and t-previous>.25):
                run_start=t
            longest=max(longest,t-run_start)
        else:
            run_start=None
        previous=t
    result.update(valid=True,meaningful_motion=bool(longest>=sustain),reason='measured',
                  median_speed_px_s=float(np.median(speeds)),p90_speed_px_s=float(np.quantile(speeds,.9)),
                  displacement_px=displacement,moving_fraction=float(np.mean(active)),
                  sustained_motion_s=float(longest))
    return result


def summarize_trials(trials,max_pwm=255,confirmations=3):
    result={'hardware_pwm_max':255,'tested_ceiling':max_pwm,
            'units':'native camera px and px/s','directions':{}}
    for direction in (-1,1):
        items=[r for r in trials if r['direction']==direction]
        startup=[r for r in items if r['kind']=='startup' and r.get('valid')]
        hold=[r for r in items if r['kind']=='holding' and r.get('valid')]
        def minimum(rows):
            for pwm in sorted({r['pwm'] for r in rows}):
                group=[r for r in rows if r['pwm']==pwm]
                if len(group)>=confirmations and sum(bool(r['meaningful_motion']) for r in group)/len(group)>=2/3:
                    return pwm
            return None
        speeds={}
        for pwm in sorted({r['pwm'] for r in startup}):
            values=[r['median_speed_px_s'] for r in startup if r['pwm']==pwm and r['meaningful_motion']]
            if values:
                speeds[pwm]=float(np.median(values))
        # A saturation candidate is a descriptive observation, never a safe PWM ceiling.
        saturation=None
        levels=sorted(speeds)
        for i in range(3,len(levels)):
            base=speeds[levels[i-3]]
            if base>0 and all(0 <= (speeds[p]-base)/base < .05 for p in levels[i-2:i+1]):
                saturation=levels[i-3]
                break
        tested=[r['pwm'] for r in items if r.get('valid')]
        confirmed=[p for p in sorted({r['pwm'] for r in startup})
                   if len([r for r in startup if r['pwm']==p])>=confirmations
                   and np.mean([bool(r['meaningful_motion']) for r in startup if r['pwm']==p])>=2/3]
        result['directions'][str(direction)]={
            'minimum_confirmed_start_pwm':minimum(startup),
            'minimum_confirmed_hold_pwm':minimum(hold),
            'highest_valid_tested_pwm':max(tested) if tested else None,
            'highest_confirmed_moving_pwm':max(confirmed) if confirmed else None,
            'speed_plateau_candidate_pwm':saturation,
            'startup_speed_curve_px_s':speeds,
            'note':'Measured under this supply/load only; no electrical safe limit inferred.'}
    return result
