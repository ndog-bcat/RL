"""Operator alerts for unattended hardware recording: beeps plus Korean speech.

The recorder decides *what* the operator must do; this module only announces it.
Sound runs on a background thread so the recording loop never blocks.
"""
import queue
import subprocess
import sys
import threading

EN_REQUIRED = 'en_required'
REBOOT_COUNTDOWN = 'reboot_countdown'
MANUAL_RESUME = 'manual_resume'
RECOVERED = 'recovered'

MESSAGES = {
    EN_REQUIRED: 'ESP 연결이 끊겼습니다. EN 버튼을 눌러 주세요.',
    REBOOT_COUNTDOWN: '재부팅을 확인했습니다. {delay:.0f}초 뒤 자동으로 재개합니다. 장난감에서 손을 떼 주세요.',
    MANUAL_RESUME: '수동 확인이 필요합니다. 녹화 창에서 R 키를 눌러 주세요.',
    RECOVERED: '재개되었습니다.',
}
# (frequency Hz, duration ms) patterns; distinct per alert kind.
BEEPS = {
    EN_REQUIRED: ((1400, 180), (1400, 180), (1400, 180)),
    REBOOT_COUNTDOWN: ((900, 120), (1200, 120)),
    MANUAL_RESUME: ((700, 400), (700, 400)),
    RECOVERED: ((1000, 90), (1500, 90)),
}
BANNERS = {
    EN_REQUIRED: 'ESP OFFLINE {elapsed:.0f}s - PRESS ESP EN BUTTON',
    REBOOT_COUNTDOWN: 'ESP REBOOTED - AUTO RESUME IN {remaining:.1f}s (SPACE/Q: FINISH)',
    MANUAL_RESUME: 'MANUAL CHECK NEEDED - PRESS R (EN FIRST IF ESP IS STUCK)',
}


class SoundPlayer(threading.Thread):
    """Plays queued alerts in order; drops backlog so stale alerts never pile up."""
    def __init__(self, voice=True):
        super().__init__(daemon=True)
        self.voice = voice and sys.platform == 'win32'
        self.items = queue.Queue(maxsize=2)
        self.start()

    def play(self, kind, text):
        try:
            self.items.put_nowait((kind, text))
        except queue.Full:
            pass

    def run(self):
        while True:
            kind, text = self.items.get()
            try:
                self._beep(kind)
                if self.voice and text:
                    self._speak(text)
            except Exception as error:  # Sound must never stop a recording.
                print('Alert sound failed:', error, flush=True)

    @staticmethod
    def _beep(kind):
        if sys.platform != 'win32':
            print('\a', end='', flush=True)
            return
        import winsound
        for frequency, duration in BEEPS.get(kind, ()):
            winsound.Beep(frequency, duration)

    @staticmethod
    def _speak(text):
        script = ('Add-Type -AssemblyName System.Speech;'
                  '$s=New-Object System.Speech.Synthesis.SpeechSynthesizer;'
                  "try{$s.SelectVoiceByHints('NotSet','NotSet',0,[Globalization.CultureInfo]'ko-KR')}catch{};"
                  '$s.Speak([Console]::In.ReadToEnd())')
        subprocess.run(['powershell', '-NoProfile', '-NonInteractive', '-Command', script],
                       input=text, text=True, encoding='utf-8', timeout=30,
                       creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


class OperatorAlerts:
    """Turn recorder/worker status into operator instructions.

    update() returns the banner to draw (or None) and plays sounds on state changes,
    repeating unresolved alerts every repeat_s seconds.
    """
    def __init__(self, player=None, *, en_after_s=5., repeat_s=8., log=None):
        self.player = player
        self.en_after_s, self.repeat_s, self.log = en_after_s, repeat_s, log
        self.outage_since = None
        self.active = None
        self.last_played = None
        self.alerted = False  # An instruction was announced; confirm when resolved.

    def classify(self, now, status, progress):
        state = status.get('state')
        if state == 'COMM_UNAVAILABLE':
            if self.outage_since is None:
                self.outage_since = now
            elapsed = now - self.outage_since
            return (EN_REQUIRED, dict(elapsed=elapsed)) if elapsed >= self.en_after_s else (None, {})
        self.outage_since = None
        if state == 'REBOOT_HOLD':
            resume_at = getattr(progress, 'reboot_resume_at', None)
            if resume_at is not None:
                return REBOOT_COUNTDOWN, dict(remaining=max(0., resume_at-now),
                                              delay=getattr(progress, 'reboot_resume_delay_s', 0.) or 0.)
            if getattr(progress, 'reboot_resume_delay_s', None) is not None:
                return None, {}  # Countdown is about to be scheduled on this tick.
            return MANUAL_RESUME, {}
        if state == 'CONTROL_HOLD':
            return MANUAL_RESUME, {}
        if state == 'HOLD':
            if getattr(progress, 'cooldown_until', None) is not None:
                return None, {}  # Automatic cooldown verification is pending.
            return MANUAL_RESUME, {}
        if getattr(progress, 'retry_hold', False) and getattr(progress, 'cooldown_until', None) is None:
            return MANUAL_RESUME, {}
        return None, {}

    def update(self, now, status, progress):
        if status.get('user_aborted'):
            self.active = None
            return None
        kind, fields = self.classify(now, status, progress)
        waiting = status.get('state') in ('COMM_UNAVAILABLE', 'REBOOT_HOLD', 'CONTROL_HOLD', 'HOLD')
        if (kind is None and self.alerted and not waiting
                and status.get('state') in ('STOPPED', 'RUNNING', 'REVERSING')):
            self.alerted = False
            self._play(now, RECOVERED, {})
        if kind != self.active:
            self.active = kind
            if kind is not None:
                self._play(now, kind, fields)
        elif kind is not None and kind != REBOOT_COUNTDOWN and now - self.last_played >= self.repeat_s:
            self._play(now, kind, fields)
        return BANNERS[kind].format(**fields) if kind in BANNERS else None

    def _play(self, now, kind, fields):
        self.last_played = now
        if kind != RECOVERED:
            self.alerted = True
        text = MESSAGES[kind].format(**{'delay': 0., **fields})
        if self.log is not None:
            self.log.write(dict(event='operator_alert', t=now, kind=kind, message=text))
        print('ALERT:', text, flush=True)
        if self.player is not None:
            self.player.play(kind, text)
