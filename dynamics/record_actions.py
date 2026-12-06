"""Record unannotated video and ACK-timed signed PWM 180..255 without inference."""
import argparse
from datetime import datetime
import json
import math
import time

import cv2

from control.esp32_adapter import KEEPALIVE_S
from control.esp32_client import ESP32_IP
from .alerts import OperatorAlerts, SoundPlayer
from .camera import CameraWorker
from .config import RAW_ROOT, clock
from .logging import JSONLog, CSVLog
from .raw_pwm import (RawPWMMotorWorker, RAW_CONTROL_FIELDS, REVERSE_DELAY_S,
                      WAITING_STATES, INTERVAL_RETRY_LIMIT)
from .motor import (WATCHDOG_S, WATCHDOG_MARGIN_S, REQUEST_BUDGET_S, SLOW_REQUEST_S,
                    MOTOR_REQUEST_BUDGET_S, MOTOR_READ_TIMEOUT_S, STOP_REQUEST_BUDGET_S)
from .transition_schedule import build_transition_schedule


def build_schedule(pwm_step=15, durations=(1.,2.,3.,5.), rest=.5, repeats=1):
    if type(pwm_step) is not int or not 1 <= pwm_step <= 75:
        raise ValueError('pwm-step must be 1..75')
    if type(repeats) is not int or repeats < 1:
        raise ValueError('repeats must be positive')
    if not durations or any(not math.isfinite(d) or not 0 < d <= 15 for d in durations):
        raise ValueError('durations must be finite and in (0,15] seconds')
    if not math.isfinite(rest) or not 0 <= rest <= 10:
        raise ValueError('rest must be 0..10 seconds')
    levels = list(range(180,256,pwm_step))
    if levels[-1] != 255:levels.append(255)
    schedule = [dict(action=0,pwm=0,direction=0,duration_s=1.,kind='baseline')]
    for repeat in range(repeats):
        for duration_index,duration in enumerate(durations):
            directions = (1,-1) if (repeat+duration_index)%2 == 0 else (-1,1)
            for pwm in levels:
                for direction in directions:
                    schedule.append(dict(action=direction*pwm,pwm=pwm,direction=direction,
                                         duration_s=float(duration),kind='drive'))
                if rest:
                    schedule.append(dict(action=0,pwm=0,direction=0,duration_s=float(rest),kind='coast'))
    return levels,schedule


class SweepProgress:
    """Own interval IDs/timers; workers never decide which measurement to replay."""
    def __init__(self, schedule, trials, max_retries=2, *, cooldown_s=2.5, max_auto_recoveries=3,
                 reboot_resume_delay_s=None):
        self.schedule, self.trials, self.max_retries = schedule, trials, max_retries
        # None keeps the original policy: an ESP reboot waits for the operator's R.
        self.reboot_resume_delay_s = reboot_resume_delay_s
        self.reboot_resume_at = self.reboot_generation = None
        self.reboot_requested_generation = None
        self.reboot_resumes = 0
        self.index = -1
        self.request_id = 0
        self.requested_at = 0.
        self.awaiting = False
        self.deadline = None
        self.recovery_id = 0
        self.pending_restart = self.retry_hold = False
        self.retries = {}
        self.attempt = 0
        self.valid_intervals = []
        self.interrupted_intervals = []
        self.issued = {}
        self.discarded_requests = set()
        self.cooldown_s, self.max_auto_recoveries = cooldown_s, max_auto_recoveries
        self.cooldown_until = None
        self.cooldown_generation = None
        self.auto_recoveries = {}
        self.auto_pending_attempt = None
        self.auto_limit_logged = set()

    def _automatic_recovery(self, now, status, motor):
        if status.get('user_aborted') or motor.end.is_set():
            self.cooldown_until = self.auto_pending_attempt = None
            return
        if self.auto_pending_attempt is not None:
            if status.get('resume_attempt_id',0) <= self.auto_pending_attempt:
                if (status['state']=='HOLD' and status.get('hold_reason_code')==INTERVAL_RETRY_LIMIT
                        and status.get('recovery_id')==self.cooldown_generation):
                    return  # Worker has not completed the requested verification yet.
            self.auto_pending_attempt = None
            if (status['state']=='STOPPED' and status.get('awaiting_fresh_request')
                    and status.get('recovery_id')==self.cooldown_generation):
                self.retries[self.index] = 0
                self.retry_hold = False
                self.trials.write(dict(event='automatic_cooldown_recovered',t=now,index=self.index))
        eligible = (self.retry_hold and self.pending_restart and status['state']=='HOLD'
                    and status.get('hold_reason_code')==INTERVAL_RETRY_LIMIT)
        if not eligible:
            self.cooldown_until = None
            return
        count = self.auto_recoveries.get(self.index,0)
        if count >= self.max_auto_recoveries:
            self.cooldown_until = None
            if self.index not in self.auto_limit_logged:
                self.auto_limit_logged.add(self.index)
                self.trials.write(dict(event='automatic_cooldown_limit',t=now,index=self.index,
                                       recoveries=count,manual_resume_required=True))
            return
        generation = status['recovery_id']
        if self.cooldown_until is None or self.cooldown_generation != generation:
            self.cooldown_generation = generation
            self.cooldown_until = now + self.cooldown_s
            self.trials.write(dict(event='automatic_cooldown_started',t=now,index=self.index,
                                   until=self.cooldown_until,recovery_id=generation))
        if now < self.cooldown_until:
            return
        if motor.resume(automatic=True,expected_recovery_id=generation):
            self.auto_recoveries[self.index] = count + 1
            self.auto_pending_attempt = status.get('resume_attempt_id',0)
            self.cooldown_until = None
            self.trials.write(dict(event='automatic_cooldown_resume',t=now,index=self.index,
                                   recovery_id=generation,recoveries=count+1))

    def _reboot_recovery(self, now, status, motor):
        """After the operator presses EN, verify the new boot and resume without R."""
        if (self.reboot_resume_delay_s is None or status['state'] != 'REBOOT_HOLD'
                or status.get('user_aborted') or motor.end.is_set()):
            self.reboot_resume_at = None
            return
        generation = status['recovery_id']
        if generation == self.reboot_requested_generation:
            # Resume already requested; the worker has not left REBOOT_HOLD yet.
            # A failed verification re-enters a hold with a new recovery_id.
            return
        if self.reboot_resume_at is None or self.reboot_generation != generation:
            self.reboot_generation = generation
            self.reboot_resume_at = now + self.reboot_resume_delay_s
            self.trials.write(dict(event='automatic_reboot_resume_scheduled', t=now, index=self.index,
                                   at=self.reboot_resume_at, recovery_id=generation))
            return
        if now < self.reboot_resume_at:
            return
        self.reboot_resume_at = None
        if motor.resume_after_reboot(generation):
            self.reboot_requested_generation = generation
            # Same bookkeeping as the operator's R: EN was a deliberate reset.
            self.retries[self.index] = 0
            self.retry_hold = False
            self.reboot_resumes += 1
            self.trials.write(dict(event='automatic_reboot_resume', t=now, index=self.index,
                                   recovery_id=generation, count=self.reboot_resumes))

    def interrupt(self, now, reason, failed_request_id=None):
        affected = []
        # An HTTP failure may return just after the manager advanced its timer.
        # Keep the failed request ID so that the preceding attempt is also discarded.
        ids = (failed_request_id, self.request_id) if not self.pending_restart else (failed_request_id,)
        for rid in ids:
            if rid not in self.issued or rid in self.discarded_requests:
                continue
            entry = self.issued[rid]
            index = entry['index']
            self.trials.write(dict(event='interval_interrupted', request_id=rid, t=now,
                valid=False, reason=reason, **entry, **self.schedule[index]))
            self.discarded_requests.add(rid)
            self.interrupted_intervals.append(index)
            if index in self.valid_intervals:
                self.valid_intervals.remove(index)
            affected.append(index)
        if affected:
            self.index = min([self.index] + affected)
            self.pending_restart = True
            previous = [entry['attempt'] for entry in self.issued.values() if entry['index']==self.index]
            self.attempt = max(previous,default=0)
        self.awaiting, self.deadline = False, None

    def _issue(self, now, motor, restarted=False):
        self.requested_at = now
        self.request_id = motor.request_action(self.schedule[self.index]['action'])
        self.attempt = self.attempt + 1 if restarted else 1
        self.issued[self.request_id] = dict(index=self.index,t_start=now,attempt=self.attempt)
        if restarted:
            self.retries[self.index] = self.retries.get(self.index, 0) + 1
        self.trials.write(dict(event='interval_restarted' if restarted else 'interval_request',
            index=self.index, t_request=now, request_id=self.request_id,
            attempt=self.attempt, **self.schedule[self.index]))
        self.awaiting, self.deadline, self.pending_restart = True, None, False
        step = self.schedule[self.index]
        print(f"Interval {self.index+1}/{len(self.schedule)}: action={step['action']:+d} | "
              f"{step['duration_s']:.1f}s" + (' | remeasurement' if restarted else ''), flush=True)

    def resume(self, now, motor):
        self.cooldown_until = self.auto_pending_attempt = self.reboot_resume_at = None
        if self.retry_hold or self.pending_restart:
            self.retries[self.index] = 0
            self.retry_hold = False
        self.trials.write(dict(event='user_resume', t=now, index=self.index))
        motor.resume()

    def tick(self, now, status, motor):
        if status.get('user_aborted') or motor.end.is_set():
            self.cooldown_until = self.auto_pending_attempt = self.reboot_resume_at = None
            return False
        generation = status.get('recovery_id', 0)
        if generation != self.recovery_id:
            self.recovery_id = generation
            self.interrupt(now, status.get('hold_reason') or 'communication interrupted',
                           status.get('failure_request_id'))
        self._automatic_recovery(now,status,motor)
        self._reboot_recovery(now,status,motor)
        if status['state'] in WAITING_STATES:
            return False
        if self.retry_hold:
            return False
        if self.pending_restart:
            if status['state'] != 'STOPPED' or not status.get('awaiting_fresh_request'):
                return False
            if self.retries.get(self.index, 0) >= self.max_retries:
                self.retry_hold = True
                motor.hold('Interval retry limit reached; cooldown or R to retry, Q/SPACE to finish',
                           code=INTERVAL_RETRY_LIMIT)
                self.trials.write(dict(event='interval_retry_hold', t=now, index=self.index))
                return False
            self._issue(now, motor, restarted=True)
            return False
        if self.index == -1:
            self.index = 0
            self._issue(now, motor)
            return False
        if self.awaiting:
            if (status['applied_known'] and not status.get('awaiting_fresh_request')
                    and status['applied_request_id'] == self.request_id
                    and status['applied_action'] == self.schedule[self.index]['action']):
                applied = status['applied_request_t_ack']
                self.deadline = applied + self.schedule[self.index]['duration_s']
                self.awaiting = False
                self.trials.write(dict(event='interval_started', index=self.index, t_ack=applied,
                    planned_end=self.deadline, request_id=self.request_id,
                    attempt=self.attempt, **self.schedule[self.index]))
            elif now-self.requested_at > 3:
                self.interrupt(now, 'ACK not confirmed within 3 seconds')
                self.retry_hold = True
                motor.hold('ACK unconfirmed; R: verify and retry, Q/SPACE: finish',code='ACK_UNCONFIRMED')
                return False
        if self.deadline is not None and now >= self.deadline:
            self.trials.write(dict(event='interval_end', index=self.index, t=now,
                request_id=self.request_id, attempt=self.attempt, valid=True,
                **self.schedule[self.index]))
            self.valid_intervals.append(self.index)
            self.index += 1
            self.deadline = None
            if self.index == len(self.schedule):
                return True
            self._issue(now, motor)
        return False


class TransitionProgress(SweepProgress):
    """Retry the whole trial so a reversal/coast retains its driving history."""
    def interrupt(self, now, reason, failed_request_id=None):
        super().interrupt(now, reason, failed_request_id)
        if not self.pending_restart:
            return
        start = self.schedule[self.index]['recovery_start']
        for rid, entry in self.issued.items():
            if entry['index'] < start or rid in self.discarded_requests:
                continue
            self.trials.write(dict(event='interval_interrupted', request_id=rid,
                t=now, valid=False, reason='whole transition trial replay: '+reason,
                **entry, **self.schedule[entry['index']]))
            self.discarded_requests.add(rid)
            self.interrupted_intervals.append(entry['index'])
            if entry['index'] in self.valid_intervals:
                self.valid_intervals.remove(entry['index'])
        self.index = start
        self.attempt = max((entry['attempt'] for entry in self.issued.values()
                            if entry['index'] == start), default=0)
        self.trials.write(dict(event='transition_trial_replay', t=now,
            index=start, trial_id=self.schedule[start]['trial_id'], reason=reason))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ip',default=ESP32_IP)
    parser.add_argument('--camera',type=int,default=0)
    parser.add_argument('--pwm-step',type=int,default=15)
    parser.add_argument('--durations',type=float,nargs='+',default=[1.,2.,3.,5.])
    parser.add_argument('--rest',type=float,default=.5)
    parser.add_argument('--repeats',type=int,default=1)
    parser.add_argument('--profile',choices=('sweep','transitions'),default='sweep')
    parser.add_argument('--levels',type=int,nargs='+',default=[180,195,210,225,240,255],
                        help='PWM levels for transitions profile')
    parser.add_argument('--drive-seconds',type=float,default=2.,help='Transitions drive duration, maximum 2s')
    parser.add_argument('--coast-seconds',type=float,default=2.,help='Transitions motor-off recording duration')
    parser.add_argument('--plan',action='store_true',help='Print schedule without camera/network access')
    parser.add_argument('--reboot-resume-delay',type=float,default=5.,
                        help='Seconds after a verified ESP reboot (EN press) before resuming without R')
    parser.add_argument('--manual-reboot-resume',action='store_true',
                        help='Keep the old policy: an ESP reboot waits for R')
    parser.add_argument('--en-alert-after',type=float,default=30.,
                        help='Seconds of lost communication before asking for EN (firmware self-recovery takes up to ~25s)')
    parser.add_argument('--no-voice',action='store_true',help='Beep only; no spoken alerts')
    parser.add_argument('--silent',action='store_true',help='No alert sounds (banner and console only)')
    args=parser.parse_args()
    if args.reboot_resume_delay < 0 or args.en_alert_after < 0:
        parser.error('Alert and resume delays must be nonnegative')
    reboot_resume_delay=None if args.manual_reboot_resume else args.reboot_resume_delay
    try:
        if args.profile == 'transitions':
            levels,schedule=build_transition_schedule(args.levels,args.drive_seconds,args.coast_seconds,args.repeats)
        else:
            levels,schedule=build_schedule(args.pwm_step,args.durations,args.rest,args.repeats)
    except ValueError as error:parser.error(str(error))
    if args.plan:
        print(json.dumps(dict(pwm_levels=levels,intervals=len(schedule),
            scheduled_seconds=sum(s['duration_s'] for s in schedule),schedule=schedule),indent=2));return
    directory=RAW_ROOT/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    directory.mkdir(parents=True)
    metadata=dict(schema=3,mode='raw_video_signed_pwm_'+args.profile,hardware=True,
        started_at=datetime.now().astimezone().isoformat(),clock='QPC/perf_counter_ns',
        capture_timestamp_semantics='host camera read completion; exposure/virtual-camera delay unmeasured',
        camera_delay_offset_s=0.,action_encoding='signed_pwm',drive_pwm_range=[180,255],
        action_values=sorted({s['action'] for s in schedule}),pwm_levels=levels,schedule=schedule,
        reverse_stop_ack=True,reverse_delay_s=REVERSE_DELAY_S,require_pivots=False,
        communication_policy=dict(keepalive_s=KEEPALIVE_S,watchdog_s=WATCHDOG_S,margin_s=WATCHDOG_MARGIN_S,
            request_budget_s=REQUEST_BUDGET_S,slow_request_s=SLOW_REQUEST_S,
            stop_request_budget_s=STOP_REQUEST_BUDGET_S,episode_preserving_recovery=True,
            recovery_probe_interval_s=.5,automatic_interval_retries=2,
            interval_retry_cooldown_s=2.5,max_automatic_cooldown_recoveries=3,
            reboot_resume_delay_s=reboot_resume_delay,en_alert_after_s=args.en_alert_after,
            reboot_resume_policy=('manual R' if reboot_resume_delay is None else
                'automatic after verified new boot_id and output zero; fresh request required'),
            status_max_attempts=3,motor_request_budget_s=MOTOR_REQUEST_BUDGET_S,
            motor_read_timeout_s=MOTOR_READ_TIMEOUT_S,motor_max_attempts=2,
            retry_motor_commands='unchanged driving output only; verify boot and output before retry',
            watchdog_reference='last successful /motor request send time',
            uncertainty_events='commands.jsonl; recovery requires matching boot_id and output'),
        nominal_video_playback_fps=30,video_codec='MJPG',video_overlay=False,
        frame_time_source='frames.csv; do not use nominal AVI FPS for measurements',
        duration_reference='ACK of matching request_id and signed PWM',live_inference=False,
        post_stop_recording_s=2.)
    if args.profile == 'transitions':
        metadata.update(drive_seconds=args.drive_seconds, coast_seconds=args.coast_seconds,
            max_drive_seconds=2., recovery_policy='Replay whole trial from preparation coast',
            coast_semantics='Fixed-duration motor-off observation; physical rest is not confirmed')
    path=directory/'metadata.json'
    path.write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    events=JSONLog(directory/'commands.jsonl');controls=CSVLog(directory/'controls.csv',RAW_CONTROL_FIELDS)
    trials=JSONLog(directory/'schedule.jsonl')
    camera=CameraWorker(directory,camera=args.camera)
    motor=RawPWMMotorWorker(events,controls,ip=args.ip)
    progress=(TransitionProgress if args.profile == 'transitions' else SweepProgress)(
        schedule,trials,reboot_resume_delay_s=reboot_resume_delay)
    alerts=OperatorAlerts(None if args.silent else SoundPlayer(voice=not args.no_voice),
                          en_after_s=args.en_alert_after,log=trials)
    banner=None
    title='Raw video + PWM | F/ENTER start / R/ENTER resume / SPACE or Q finish'
    requested_at=0.
    last_capture=-1;started=False;ever_armed=False;completed=False;error='';last_save=0.
    try:
        cv2.namedWindow(title,cv2.WINDOW_AUTOSIZE)
        camera.start();motor.start()
        print('Recording video:',directory,flush=True)
        print('Profile:',args.profile,'| PWM:',levels,
              '| F/Enter: start. R/Enter: verify/resume hold. SPACE/Q/Esc: stop and save.',flush=True)
        print('Planned interval time:',sum(s['duration_s'] for s in schedule),
              'seconds; HTTP/reversal delays are additional.',flush=True)
        while True:
            now=clock();packet=camera.get();status=motor.snapshot()
            motor.heartbeat(packet[1] if packet else 0.)
            if motor.end.is_set() or status.get('fault'):
                raise RuntimeError(status.get('fault') or 'Motor worker stopped')
            if camera.error:raise RuntimeError(camera.error)
            if packet and now-packet[1]>1.:raise RuntimeError('Camera recording stalled')
            if status.get('armed'):ever_armed=True
            if started and not status.get('armed') and (ever_armed or now-requested_at>5):
                raise RuntimeError('Motor failed to arm or was disarmed')
            if started and status.get('armed') and packet:
                completed=progress.tick(now,status,motor)
                if completed:break
            banner=alerts.update(now,status,progress) if started else None
            if packet and packet[0]!=last_capture:
                last_capture=packet[0];frame=cv2.resize(packet[2],(960,540))
                caption=f'{min(progress.index+1,len(schedule))}/{len(schedule)} | {status["state"]} | ACK {status["applied_action"]:+d}'
                if not started:caption='VIDEO RECORDING | F / ENTER: START'
                elif args.profile == 'transitions' and 0 <= progress.index < len(schedule):
                    step=schedule[progress.index]
                    cv2.putText(frame,f"TRIAL {step['trial_id']} | {step['kind']}",
                                (15,125),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,255),2)
                cv2.putText(frame,caption,(15,30),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,255,255),2)
                cv2.putText(frame,'R: VERIFY / RESUME HOLD | SPACE / Q / ESC: FINISH',(15,520),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,255,255),1)
                if status.get('hold_reason'):
                    cv2.putText(frame,status['hold_reason'][:100],(15,65),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,180,255),1)
                if progress.cooldown_until is not None:
                    cv2.putText(frame,f'AUTO VERIFY IN {max(0.,progress.cooldown_until-now):.1f}s',
                                (15,95),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,255),1)
                elif progress.retry_hold and progress.auto_recoveries.get(progress.index,0)>=progress.max_auto_recoveries:
                    cv2.putText(frame,'AUTO LIMIT: R TO VERIFY / RESUME, Q TO FINISH',
                                (15,95),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,180,255),1)
                if banner:
                    cv2.rectangle(frame,(0,230),(960,300),(0,0,160),-1)
                    cv2.putText(frame,banner,(15,275),cv2.FONT_HERSHEY_SIMPLEX,.8,(255,255,255),2)
                cv2.imshow(title,frame)
            key=cv2.waitKey(1)&255
            if key in (ord('f'),13,10) and packet and not started:
                motor.arm();started=True;requested_at=clock()
                events.write(dict(event='sweep_start_requested',t=requested_at))
            if key in (ord('r'),13,10) and started and (status['state'] in WAITING_STATES or progress.retry_hold):
                progress.resume(clock(),motor)
            if key in (27,ord('q'),ord(' ')) or (directory/'STOP').exists():
                motor.abort();break
            if packet and cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1:
                motor.abort();break
            if now-last_save>1:
                (directory/'live_status.json').write_text(json.dumps(dict(index=progress.index,total=len(schedule),
                    sweep_started=started,step=schedule[progress.index] if 0<=progress.index<len(schedule) else None,
                    remaining_s=max(0,progress.deadline-now) if progress.deadline else None,
                    retry_hold=progress.retry_hold,
                    cooldown_remaining_s=max(0.,progress.cooldown_until-now) if progress.cooldown_until is not None else None,
                    automatic_cooldown_recoveries=progress.auto_recoveries,
                    operator_alert=banner,automatic_reboot_resumes=progress.reboot_resumes,
                    frame_id=last_capture,motor=status),indent=2),encoding='utf-8')
                last_save=now
            time.sleep(.005)
    except KeyboardInterrupt:print('Stopped by keyboard.',flush=True)
    except Exception as exc:error=str(exc);print('STOP:',error,flush=True)
    finally:
        if not completed:progress.interrupt(clock(),'recording ended before interval completion')
        motor.abort()
        if motor.ident:motor.join(5)
        if camera.ident and not motor.is_alive():time.sleep(2.)
        camera.end.set()
        if camera.ident:camera.join(10)
        final=motor.snapshot();error=error or final.get('fault','') or camera.error
        metadata.update(ended_at=datetime.now().astimezone().isoformat(),completed=completed,error=error,
            sweep_started=started,resolution=camera.resolution,intervals_requested=min(progress.index+1,len(schedule)),
            valid_intervals=progress.valid_intervals,interrupted_intervals=progress.interrupted_intervals,
            automatic_cooldown_recoveries=progress.auto_recoveries,
            automatic_reboot_resumes=progress.reboot_resumes,
            clean_sweep=completed and not error and not progress.interrupted_intervals,
            workers_stopped=not motor.is_alive() and not camera.is_alive(),motor_status=final)
        path.write_text(json.dumps(metadata,indent=2),encoding='utf-8')
        if not motor.is_alive():events.close();controls.close()
        trials.close();cv2.destroyAllWindows();print('Saved:',directory,flush=True)
    if error:raise SystemExit(1)


if __name__=='__main__':main()
