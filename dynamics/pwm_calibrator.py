"""Single-owner, bounded raw-PWM calibration with camera motion evidence."""
from collections import deque
from dataclasses import asdict
import json
import queue
import threading
import csv
import numpy as np

from .config import clock
from .motor import MeasuredClient
from .pwm_measurement import baseline_thresholds,evaluate_motion,summarize_trials,velocities


class PWMCalibrator(threading.Thread):
    def __init__(self,vision,directory,event_log,trial_log,*,ip,start=100,ceiling=255,
                 coarse_step=10,trial_seconds=2.,rest_seconds=2.,ignore_first=.25,
                 min_distance=20.,min_speed=20.,confirmations=3,hardware=True,
                 reversal_delays=(2.,1.,.5,.25,.1,0.)):
        super().__init__(daemon=True)
        if not 1<=start<=ceiling<=255 or coarse_step<1 or confirmations<1:
            raise ValueError('Invalid PWM range / step / confirmations')
        if not .5<=trial_seconds<=5 or rest_seconds<2 or ignore_first<0:
            raise ValueError('Trial must be .5..5s and rest >=2s')
        self.vision,self.directory,self.events,self.trial_log=vision,directory,event_log,trial_log
        self.ip,self.hardware=ip,hardware
        self.start_pwm,self.ceiling,self.coarse_step=start,ceiling,coarse_step
        self.duration,self.rest_seconds,self.ignore_first=trial_seconds,rest_seconds,ignore_first
        self.min_distance,self.min_speed,self.confirmations=min_distance,min_speed,confirmations
        self.requests=queue.Queue()
        self.end=threading.Event()
        self.lock=threading.Lock()
        self.stage='CONNECTING'
        self.message='Connecting; motor stays stopped'
        self.direction=1
        self.pwm=0
        self.selected=start
        self.bootstrap=None
        self.thresholds=None
        self.baseline_id=0
        self.trials=[]
        self.samples=deque(maxlen=200)
        self.job_samples=[]
        self.baseline_samples=[]
        self.anchor_samples={i:[] for i in range(4)}
        self.anchor_refs={}
        self.anchor_shift_since=None
        self.jobs=deque()
        self.active_job=None
        self.rest_until=0.
        self.phase_until=0.
        self.measure_start=0.
        self.gui_seen=clock()
        self.last_frame=-1
        self.last_seen=0.
        self.last_status=self.last_send=0.
        self.refining=False
        self.auto=False
        self.client=None
        self.view={}
        self.binary=None
        self.bounds={}
        self.reverse_search=None
        self.reverse_bounds={}
        self.reversal_delays=tuple(sorted(set(reversal_delays),reverse=True))
        if not self.reversal_delays or any(not np.isfinite(v) or v<0 for v in self.reversal_delays):
            raise ValueError('Reversal delays must be finite and nonnegative')

    def request(self,command,value=None):
        self.requests.put((command,value))

    def heartbeat(self):
        self.gui_seen=clock()

    def snapshot(self):
        with self.lock:
            return dict(self.view)

    def context(self):
        return {'event_mode':'raw_pwm_calibration','stage':self.stage,'direction':self.direction,
                'job':self.active_job,'hardware':self.hardware}

    def stop_output(self,reason):
        if self.client:
            self.client.stop()
        self.pwm=0
        self.rest_until=clock()+self.rest_seconds
        self.message=reason

    def cancel(self,reason):
        self.stop_output(reason)
        if self.active_job:
            result=dict(self.active_job,direction=self.direction,valid=False,meaningful_motion=None,
                        reason=reason,samples=len(self.job_samples),baseline_id=self.baseline_id)
            self.trials.append(result)
            self.trial_log.write(result)
            self.events.write({'event':'trial_aborted','t':clock(),'result':result})
            self.save()
        self.jobs.clear()
        self.active_job=None
        self.auto=False
        self.binary=None
        self.reverse_search=None
        self.stage='REST'

    def set_output(self,pwm):
        self.client.set_motor(int(pwm),self.direction)
        self.pwm=int(pwm)
        self.last_send=clock()

    def save(self):
        result=summarize_trials(self.trials,self.ceiling,self.confirmations)
        result['thresholds']=asdict(self.thresholds) if self.thresholds else None
        result['reversal_rest_s']=self.rest_seconds
        result['trial_s']=self.duration
        result['ignore_initial_observation_s']=self.ignore_first
        result['camera_delay_measured']=False
        result['baseline_id']=self.baseline_id
        result['anchor_reference_px']={str(i):p.tolist() for i,p in self.anchor_refs.items()}
        result['binary_boundaries']=self.bounds
        result['reversal_limits']=self.reversal_limits()
        result['reversal_boundaries']=self.reverse_bounds
        (self.directory/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        fields=['direction','kind','pwm','pass','valid','meaningful_motion','median_speed_px_s',
                'p90_speed_px_s','displacement_px','moving_fraction','coverage','samples','reason']
        with (self.directory/'trials.csv').open('w',newline='',encoding='utf-8') as file:
            writer=csv.DictWriter(file,fieldnames=fields,extrasaction='ignore')
            writer.writeheader()
            writer.writerows(self.trials)
        return result

    def reversal_limits(self):
        limits={}
        for direction in (-1,1):
            rows=[r for r in self.trials if r['kind']=='reversal' and r['direction']==direction and r.get('valid')]
            good=[]
            for delay in sorted({r['delay_s'] for r in rows}):
                group=[r for r in rows if r['delay_s']==delay]
                if len(group)>=self.confirmations and all(r.get('reversed_motion') for r in group):
                    good.append(delay)
            limits[str(direction)]={'minimum_tested_delay_s':min(good) if good else None,
                                    'tested_pwm':sorted({r['pwm'] for r in rows}),
                                    'note':'Observed at tested PWM/load only; no safety guarantee'}
        return limits

    def apply_profile(self):
        self.message='Fixed action policy: -1/0/+1 at PWM 255. Raw calibration cannot overwrite it.'

    def binary_level(self,pwm):
        self.jobs=deque({'pwm':pwm,'kind':'startup','pass':'binary'} for _ in range(self.confirmations))

    def reversal_level(self,delay):
        b=self.reverse_search
        b['testing']=round(delay,2)
        b['offset']=len(self.trials)
        self.jobs=deque({'pwm':b['pwm'],'kind':'reversal','pass':'delay_binary','delay_s':b['testing'],
                         'from_direction':b['from_direction'],'to_direction':-b['from_direction']}
                        for _ in range(self.confirmations))

    def advance_reversal(self):
        b=self.reverse_search
        rows=self.trials[b['offset']:]
        success=len(rows)>=self.confirmations and all(r.get('reversed_motion') for r in rows)
        delay=b['testing']
        if b['phase']=='upper':
            if not success:
                self.message='No confirmed reversal at longest delay; minimum unresolved'
                self.reverse_search=None
                return
            b['high']=delay
            b['phase']='zero'
            self.reversal_level(0.)
            return
        if success:
            b['high']=delay
        else:
            b['low']=delay
        if (delay==0 and success) or b['high']-b['low']<=.010001:
            self.reverse_bounds[str(-b['from_direction'])]={'complete':True,'minimum_requested_delay_s':b['high'],
                'maximum_failed_delay_s':b['low'] if b['low']>=0 else None,'resolution_s':.01,'pwm':b['pwm'],
                'note':'Request wait only; HTTP and capture latency are separately logged'}
            self.message=f"Reversal minimum {b['high']:.2f}s at PWM {b['pwm']} (0.01s resolution)"
            self.reverse_search=None
            return
        b['phase']='bisect'
        self.reversal_level(round((b['high']+b['low'])/2,2))

    def advance_binary(self):
        b=self.binary
        pwm=b['testing']
        group=[r for r in self.trials[b['offset']:] if r.get('valid') and r['pwm']==pwm]
        moving=sum(bool(r['meaningful_motion']) for r in group)>=int(np.ceil(self.confirmations*2/3))
        if b['phase']=='upper':
            if not moving:
                self.bounds[str(self.direction)]={'complete':False,'reason':'No meaningful motion at ceiling'}
                self.binary=None
                self.message='No meaningful motion at 255; lower bound unresolved'
                return
            b['high']=pwm
            b['phase']='lower'
            next_pwm=self.start_pwm
        else:
            if moving:
                b['high']=pwm
            else:
                b['low']=pwm
            if b['high']-b['low']<=1:
                self.bounds[str(self.direction)]={'complete':True,'maximum_nonmoving_pwm':b['low'] if b['low']>=self.start_pwm else None,
                    'minimum_moving_pwm':b['high'],'search_min':self.start_pwm,'search_max':self.ceiling,
                    'below_search_range':b['high']==self.start_pwm}
                self.binary=None
                self.message=f"Binary done: no-motion <= {b['low']}, meaningful motion >= {b['high']} (searched range)"
                return
            next_pwm=(b['low']+b['high'])//2
            b['phase']='bisect'
        b['testing']=next_pwm
        b['offset']=len(self.trials)
        self.binary_level(next_pwm)

    def handle(self,command,value):
        now=clock()
        if command=='stop':
            self.cancel('Stopped by user; no queued reversal')
            return
        if command=='select':
            self.selected=max(1,min(self.ceiling,int(value)))
            return
        if command=='apply':
            self.apply_profile()
            return
        if command=='direction':
            if self.stage in ('DRIVE','BOOTSTRAP','REV_PREP','REV_WAIT') or self.jobs:
                self.cancel('Stopped. Select direction again after rest; reversal was NOT queued.')
                return
            if now<self.rest_until:
                self.message='Direction change blocked until the stop-ACK rest ends'
                return
            if value not in (-1,1):
                return
            self.direction=value
            self.bootstrap=None
            self.message='Direction selected. No movement; press T/S/H explicitly.'
            return
        if command=='baseline':
            if self.pwm or now<self.rest_until:
                self.message='Stop and wait before measuring stationary noise'
                return
            if self.trials:
                archived=self.save()
                (self.directory/f'results_baseline_{self.baseline_id}.json').write_text(json.dumps(archived,indent=2),encoding='utf-8')
                self.trials=[]
            self.bounds={}
            self.binary=None
            self.reverse_bounds={}
            self.reverse_search=None
            self.baseline_id+=1
            self.bootstrap=None
            self.jobs.clear()
            self.auto=False
            self.baseline_samples=[]
            self.anchor_samples={i:[] for i in range(4)}
            self.anchor_refs={}
            self.thresholds=None
            self.stage='BASELINE'
            self.phase_until=now+2.5
            self.message='Keep toy and camera stationary for 2.5s'
            return
        if command=='bootstrap':
            matches=[r for r in self.trials if r['direction']==self.direction and r['pwm']==self.selected
                     and r['kind']=='startup' and r.get('valid') and r.get('meaningful_motion')]
            if not matches:
                self.message='First verify this PWM with a successful startup trial (T)'
                return
            self.bootstrap=self.selected
            self.message=f'Holding tests will start at verified PWM {self.bootstrap}'
            return
        if command not in ('trial','scan','holding','hold_scan','reversal'):
            return
        if not self.hardware:
            self.message='Preview mode: motor commands disabled'
            return
        if self.stage not in ('READY','IDLE') or now<self.rest_until or self.jobs:
            self.message='Busy/resting. Stop first; commands are not queued.'
            return
        if self.thresholds is None or now-self.last_seen>.5:
            self.message='Need stationary baseline (B) and current toy detection'
            return
        self.auto=command in ('scan','hold_scan')
        self.refining=False
        self.binary=None
        if command=='reversal':
            boundary=self.bounds.get(str(self.direction),{})
            if not boundary.get('complete') or self.selected<boundary['minimum_moving_pwm']:
                self.message='Finish binary search for this direction; select a meaningful moving PWM'
                return
            other=self.bounds.get(str(-self.direction),{})
            if not other.get('complete') or self.selected<other['minimum_moving_pwm']:
                self.message='Finish BOTH directional binary searches before reversal tests'
                return
            self.reverse_search={'low':-.01,'high':max(self.reversal_delays),'phase':'upper',
                                 'pwm':self.selected,'from_direction':self.direction}
            self.reversal_level(max(self.reversal_delays))
        elif command=='scan':
            self.auto=False
            self.bounds.pop(str(self.direction),None)
            self.binary={'low':self.start_pwm-1,'high':self.ceiling,'phase':'upper',
                         'testing':self.ceiling,'offset':len(self.trials)}
            self.binary_level(self.ceiling)
        elif command=='hold_scan':
            if command=='hold_scan' and self.bootstrap is None:
                self.auto=False
                self.message='K: select a previously successful startup PWM first'
                return
            self.scan_kind='holding' if command=='hold_scan' else 'startup'
            if command=='hold_scan':
                levels=list(range(self.bootstrap,0,-self.coarse_step))
                if levels[-1]!=1:
                    levels.append(1)
            else:
                levels=list(range(self.start_pwm,self.ceiling+1,self.coarse_step))
                if levels[-1]!=self.ceiling:
                    levels.append(self.ceiling)
                levels += [self.ceiling]*(self.confirmations-1)
            self.scan_start=len(self.trials)
            self.jobs=deque({'pwm':p,'kind':self.scan_kind,'pass':'coarse','bootstrap':self.bootstrap} for p in levels)
        elif command=='holding':
            if self.bootstrap is None or self.selected>self.bootstrap:
                self.message='K: choose a verified starting PWM, then choose a lower PWM for H'
                return
            self.jobs.append({'pwm':self.selected,'kind':'holding','pass':'manual','bootstrap':self.bootstrap})
        else:
            self.jobs.append({'pwm':self.selected,'kind':'startup','pass':'manual'})
        self.start_next()

    def start_next(self):
        if not self.jobs:
            self.stage='READY'
            return
        if clock()-self.last_seen>.5:
            self.jobs.clear()
            self.auto=False
            self.stage='READY'
            self.message='No current toy detection; scan cancelled'
            return
        recent=[s for s in self.samples if clock()-s[0]<1.5]
        if len(recent)<6:
            self.jobs.clear()
            self.auto=False
            self.stage='READY'
            self.message='Need more recent observations before applying PWM'
            return
        # Every fresh startup trial must begin from an observed stationary state.
        estimates=velocities(recent)
        if not estimates:
            self.jobs.clear()
            self.auto=False
            self.stage='READY'
            self.message='Recent tracking is too sparse to confirm a stationary start'
            return
        if estimates and max(np.linalg.norm(v) for _,v in estimates[-3:])>self.thresholds.speed_px_s:
            self.jobs.clear()
            self.auto=False
            self.stage='READY'
            self.message='Toy is still moving at rest; wait and start trial again'
            return
        self.active_job=self.jobs.popleft()
        self.job_samples=[]
        if self.active_job['kind']=='reversal':
            self.direction=self.active_job['from_direction']
            self.stage='REV_PREP'
            self.set_output(self.active_job['pwm'])
            self.phase_until=clock()+self.ignore_first+self.duration
            self.message='Measuring original motion before reversal'
        elif self.active_job['kind']=='holding':
            self.stage='BOOTSTRAP'
            self.set_output(self.active_job['bootstrap'])
            self.phase_until=clock()+self.duration
            self.message='Starting at verified PWM before the holding test'
        else:
            self.begin_measurement()

    def begin_measurement(self):
        self.stage='DRIVE'
        self.set_output(self.active_job['pwm'])
        self.measure_start=clock()+self.ignore_first
        self.phase_until=self.measure_start+self.duration
        self.job_samples=[]
        self.message=f"Measuring {self.active_job['kind']} PWM {self.pwm}, direction {self.direction:+d}"

    def finish_trial(self):
        measured_end=self.phase_until
        self.stop_output('Trial ended; resting after stop ACK')
        result=evaluate_motion(self.job_samples,self.thresholds,self.measure_start,measured_end)
        result.update(self.active_job,direction=self.direction,thresholds=asdict(self.thresholds),baseline_id=self.baseline_id,
                      start=self.measure_start,end=measured_end)
        if self.active_job['kind']=='reversal':
            estimates=velocities(self.job_samples)
            before=np.asarray(self.active_job['before_velocity'])
            opposite=[(t,float(v@before)<0 and np.linalg.norm(v)>self.thresholds.speed_px_s) for t,v in estimates]
            since=None
            sustained=False
            for t,good in opposite:
                if good:
                    since=t if since is None else since
                    sustained |= t-since>=.30
                else:
                    since=None
            result['reversed_motion']=bool(result['meaningful_motion'] and sustained)
            if not result.get('valid'):
                self.jobs.clear()
                self.message='Reversal not confirmed; shorter delays cancelled'
        self.trials.append(result)
        self.trial_log.write(result)
        self.events.write(dict(self.context(),event='trial_result',t=clock(),result=result))
        self.active_job=None
        self.stage='REST'
        if not result['valid']:
            self.jobs.clear()
            self.auto=False
            self.binary=None
            self.reverse_search=None
            self.message='Invalid tracking trial; scan cancelled (not counted as no motion)'
        elif self.binary and not self.jobs:
            self.advance_binary()
        elif self.reverse_search and not self.jobs:
            self.advance_reversal()
        elif self.auto and not self.jobs and not self.refining:
            coarse=[r for r in self.trials[self.scan_start:] if r['valid']]
            positives=[r['pwm'] for r in coarse if r['meaningful_motion']]
            if positives:
                upper=min(positives)
                lower=max([r['pwm'] for r in coarse if not r['meaningful_motion'] and r['pwm']<upper]+[0])
                self.jobs=deque({'pwm':p,'kind':self.scan_kind,'pass':'fine','bootstrap':self.bootstrap}
                                for p in range(lower+1,upper+1) for _ in range(self.confirmations))
                self.refining=True
                self.message=f'Coarse scan complete; refining {lower+1}..{upper} one PWM at a time'
            else:
                self.auto=False
                self.message='No meaningful motion found up to the tested ceiling'
        self.save()

    def run(self):
        try:
            if self.hardware:
                self.client=MeasuredClient(self.ip,self.events,self.context)
                self.client.stop()
                self.client.status()
            self.stage='IDLE'
            self.message='Motor stopped. B: measure stationary noise. No automatic startup.'
            while not self.end.is_set():
                now=clock()
                packet=self.vision.get()
                if packet is not None:
                    row=packet[0]
                    if row['frame_id']!=self.last_frame:
                        self.last_frame=row['frame_id']
                        if (row['toy_detected'] and now-row['t_capture']<.5
                                and np.isfinite([row['toy_x'],row['toy_y']]).all()):
                            sample=(row['t_capture'],row['toy_x'],row['toy_y'])
                            self.last_seen=row['t_capture']
                            self.samples.append(sample)
                            if self.stage=='BASELINE':
                                self.baseline_samples.append(sample)
                                for marker in packet[3]:
                                    self.anchor_samples[marker['id']].append(marker['center_px'])
                            if self.stage=='DRIVE' and self.measure_start<=sample[0]<=self.phase_until:
                                self.job_samples.append(sample)
                        if self.pwm and self.anchor_refs:
                            shifts=[np.asarray(marker['center_px'])-self.anchor_refs[marker['id']]
                                    for marker in packet[3] if marker['id'] in self.anchor_refs]
                            tolerance=max(4.,self.thresholds.noise_radius_px*3)
                            shifted=[v for v in shifts if np.linalg.norm(v)>tolerance]
                            coherent=(len(shifted)>=2 and
                                      max(np.linalg.norm(v-np.median(shifted,axis=0)) for v in shifted)<tolerance)
                            if coherent:
                                self.anchor_shift_since=now if self.anchor_shift_since is None else self.anchor_shift_since
                                if now-self.anchor_shift_since>=.3:
                                    self.cancel('Camera/references shifted; B to recalibrate')
                                    self.thresholds=None
                            else:
                                self.anchor_shift_since=None
                while not self.requests.empty() and not self.end.is_set():
                    self.handle(*self.requests.get_nowait())
                if self.pwm:
                    if now-self.last_seen>.75 or now-self.gui_seen>.75:
                        self.cancel('Tracking/UI lost; stopped, trial not counted as stationary')
                    elif now-self.last_send>=.25:
                        if now-self.last_send>=1.5:
                            raise RuntimeError('Missed motor watchdog deadline')
                        self.set_output(self.pwm)
                    if self.client and now-self.last_status>=1:
                        status=self.client.status()
                        if status['motor_pwm']!=self.pwm or (self.pwm and status['motor_dir']!=self.direction):
                            raise RuntimeError('Firmware command disagrees with last ACK')
                        self.last_status=clock()
                if self.stage=='BASELINE' and now>=self.phase_until:
                    try:
                        self.thresholds=baseline_thresholds(self.baseline_samples,self.min_distance,self.min_speed)
                        self.anchor_refs={i:np.median(points,axis=0) for i,points in self.anchor_samples.items() if len(points)>=3}
                        self.stage='READY'
                        self.message='Ready. S: binary search 100..255. R: reversal delay scan. P: apply results.'
                        self.events.write({'event':'baseline','t':clock(),'thresholds':asdict(self.thresholds)})
                        self.save()
                    except ValueError as exc:
                        self.stage='IDLE'
                        self.message=str(exc)+'; B to retry'
                elif self.stage=='BOOTSTRAP' and now>=self.phase_until:
                    self.begin_measurement()
                elif self.stage=='REV_PREP' and now>=self.phase_until:
                    recent=[s for s in self.samples if s[0]>=now-self.duration]
                    evidence=evaluate_motion(recent,self.thresholds,now-self.duration,now)
                    estimates=velocities(recent)
                    if not evidence['valid'] or not evidence['meaningful_motion'] or not estimates:
                        self.cancel('Original motion not confirmed; reversal cancelled')
                    else:
                        self.active_job['before_velocity']=np.median([v for _,v in estimates[-3:]],axis=0).tolist()
                        self.stop_output('Stop ACK; measuring reversal wait')
                        self.active_job['stop_ack']=clock()
                        self.phase_until=self.active_job['stop_ack']+self.active_job['delay_s']
                        self.stage='REV_WAIT'
                elif self.stage=='REV_WAIT' and now>=self.phase_until:
                    if now-self.last_seen>.5 or now-self.gui_seen>.75:
                        self.cancel('Tracking/UI lost before reversal; cancelled')
                    else:
                        self.direction=self.active_job['to_direction']
                        self.active_job['actual_delay_s']=clock()-self.active_job['stop_ack']
                        self.begin_measurement()
                elif self.stage=='DRIVE' and now>=self.phase_until:
                    self.finish_trial()
                elif self.stage=='REST' and now>=self.rest_until:
                    if self.jobs:
                        self.start_next()
                    else:
                        self.stage='READY' if self.thresholds else 'IDLE'
                        self.auto=False
                with self.lock:
                    self.view={'stage':self.stage,'message':self.message,'direction':self.direction,
                               'applied_pwm':self.pwm,'selected_pwm':self.selected,'bootstrap_pwm':self.bootstrap,
                               'rest_remaining_s':max(0,self.rest_until-clock()),'jobs_left':len(self.jobs),
                               'phase_remaining_s':max(0,self.phase_until-clock()) if self.stage in ('DRIVE','BOOTSTRAP','BASELINE','REV_PREP','REV_WAIT') else 0.,
                               'binary_boundaries':self.bounds,'reversal_limits':self.reversal_limits(),
                               'thresholds':asdict(self.thresholds) if self.thresholds else None,
                               'last_result':self.trials[-1] if self.trials else None,
                               'summary':summarize_trials(self.trials,self.ceiling,self.confirmations)}
                self.end.wait(.01)
        except Exception as exc:
            self.stage='FAULT'
            self.message=str(exc)+'; restart required'
            self.events.write({'event':'fault','t':clock(),'error':str(exc)})
            with self.lock:
                self.view.update(stage=self.stage,message=self.message)
        finally:
            if self.client:
                try:
                    self.client.stop()
                    self.pwm=0
                except Exception as exc:
                    self.events.write({'event':'final_stop_unconfirmed','error':str(exc),'t':clock()})
                self.client.session.close()
            self.save()
