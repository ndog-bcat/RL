"""Summarize measured speed by ACKed PWM/phase; plot reversal timing without fitting a path."""
import argparse
import csv
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np


def report(episode,camera_delay=0.):
    episode=Path(episode)
    with (episode/'observations.csv').open(encoding='utf-8') as f:
        observations=list(csv.DictReader(f))
    with (episode/'controls.csv').open(encoding='utf-8') as f:
        controls=list(csv.DictReader(f))
    if not observations or not controls:
        raise ValueError('No observations / controls in this episode')
    ct=np.array([float(c['t']) for c in controls])
    groups={}
    measured=[]
    phases=[]
    last_phase=None
    for c in controls:
        phase=(c['state'],c['applied_direction'],c['applied_pwm'])
        if phase!=last_phase:
            phases.append({k:c[k] for k in ('t','state','requested_action','applied_pwm','applied_direction','remaining_s','armed')})
            last_phase=phase
    for r in observations:
        if r['observation_valid']!='True':
            continue
        timestamp=float(r['t_capture'])-camera_delay
        i=int(np.searchsorted(ct,timestamp,side='right')-1)
        if i<0 or timestamp-ct[i]>.15:
            continue
        c=controls[i]
        if c['applied_known']!='True':
            continue
        speed=float(np.hypot(float(r['toy_vx']),float(r['toy_vy'])))
        key=(int(c['applied_direction']),int(c['applied_pwm']),c['state'])
        groups.setdefault(key,[]).append(speed)
        measured.append([timestamp,speed,float(c['requested_action']),int(c['applied_pwm'])*int(c['applied_direction'])])
    if not measured:
        raise ValueError('No valid measured velocities aligned with acknowledged commands')
    with (episode/'speed_by_pwm.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f)
        w.writerow(['direction','pwm','controller_state','samples','mean_speed_px_s','median_speed_px_s','std_speed_px_s'])
        for key,values in sorted(groups.items()):
            w.writerow([*key,len(values),np.mean(values),np.median(values),np.std(values)])
    with (episode/'phase_transitions.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(phases[0]))
        w.writeheader()
        w.writerows(phases)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    measured=np.array(measured)
    origin=measured[0,0]
    figure,axes=plt.subplots(3,1,figsize=(13,9),sharex=True)
    axes[0].plot(measured[:,0]-origin,measured[:,2],label='accepted action',linewidth=1)
    axes[0].set_ylabel('Action')
    axes[1].step(ct-origin,[int(c['applied_pwm'])*int(c['applied_direction']) for c in controls],where='post')
    axes[1].set_ylabel('ACK signed PWM')
    axes[2].plot(measured[:,0]-origin,measured[:,1],linewidth=1)
    axes[2].set_ylabel('Measured speed (px/s)')
    axes[2].set_xlabel('Time (s)')
    for previous,current in zip(phases,phases[1:]):
        if previous['state'] in ('REVERSING','STARTING'):
            for axis in axes:
                axis.axvspan(float(previous['t'])-origin,float(current['t'])-origin,
                             color='orange' if previous['state']=='REVERSING' else 'green',alpha=.12)
    figure.suptitle('Measured motor response | orange: reversal wait, green: startup')
    figure.tight_layout()
    figure.savefig(episode/'motor_response.png',dpi=160)
    plt.close(figure)
    figure,axis=plt.subplots(figsize=(9,5))
    for direction in (-1,1):
        rows=[(p,np.median(v),np.std(v),len(v)) for (d,p,s),v in sorted(groups.items()) if d==direction and s=='RUNNING']
        if rows:
            values=np.array(rows)
            axis.errorbar(values[:,0],values[:,1],yerr=values[:,2],fmt='o-',label=f'direction {direction:+d}',markersize=3)
    axis.set(xlabel='Acknowledged PWM',ylabel='Measured speed (px/s)',title='RUNNING samples (not a calibrated steady-state curve)')
    if axis.has_data():
        axis.legend()
    figure.tight_layout()
    figure.savefig(episode/'speed_by_pwm.png',dpi=160)
    plt.close(figure)
    return {'valid_measurements':len(measured),'groups':len(groups),'output':str(episode)}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('episode',type=Path)
    p.add_argument('--camera-delay',type=float,default=0.)
    a=p.parse_args()
    print(json.dumps(report(a.episode,a.camera_delay),indent=2))
