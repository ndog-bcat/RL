"""모터 실험 규격에 따른 비차단 PWM 제어기 (docs/motor_control.md)."""

from dataclasses import dataclass
from enum import Enum, auto
from math import isfinite
import json
from pathlib import Path
from .actions import action_to_pwm, validate_action

PROFILE_PATH = Path(__file__).resolve().parents[1] / 'config/motor_calibration.json'


@dataclass(frozen=True)
class MotorConfig:
    start_pwm: int = 180
    min_pwm: int = 180
    max_pwm: int = 255
    start_duration: float = 0.0
    reverse_delay: float = 0.2
    forward_min_pwm: int | None = None
    reverse_min_pwm: int | None = None

    def __post_init__(self):
        if not all(type(v) is int for v in (self.min_pwm, self.start_pwm, self.max_pwm)):
            raise ValueError("PWM settings must be integers")
        if not 0 < self.min_pwm <= self.start_pwm <= self.max_pwm <= 255:
            raise ValueError("Expected 0 < min_pwm <= start_pwm <= max_pwm <= 255")
        for duration in (self.start_duration, self.reverse_delay):
            if not isfinite(duration) or duration < 0:
                raise ValueError("Durations must be finite and nonnegative")
        for value in (self.forward_min_pwm, self.reverse_min_pwm):
            if value is not None and (type(value) is not int or not 0 < value <= self.max_pwm):
                raise ValueError('Invalid calibrated directional minimum')

    @classmethod
    def load(cls):
        if not PROFILE_PATH.exists():
            return cls()
        return cls(**json.loads(PROFILE_PATH.read_text(encoding='utf-8'))['motor_config'])


class MotorState(Enum):
    STOPPED = auto()
    STARTING = auto()
    RUNNING = auto()
    REVERSING = auto()
    ERROR = auto()


@dataclass(frozen=True)
class MotorCommand:
    pwm: int
    direction: int

    @property
    def signed_pwm(self):
        return self.pwm*self.direction if self.pwm else 0

    @property
    def model_action(self):
        """Applied dynamics input, including zero throughout reversal coast."""
        return self.signed_pwm/255.


_STOP = MotorCommand(0, 0)


class MotorController:
    def __init__(self, config: MotorConfig | None = None):
        self.config = config if config is not None else MotorConfig.load()
        self.state = MotorState.STOPPED
        self._target = _STOP
        self._last_direction = 0
        self._driving = False
        self._restart_after = 0.0
        self._running_after = 0.0

    def set_action(self, action: int) -> None:
        action = validate_action(action)
        if self.state is MotorState.ERROR:
            return
        if action == 0:
            self.stop()
            return
        direction = 1 if action > 0 else -1
        minimum = (self.config.forward_min_pwm if direction > 0 else self.config.reverse_min_pwm)
        pwm, direction = action_to_pwm(action, minimum or self.config.min_pwm,self.config.max_pwm)
        self._target = MotorCommand(pwm, direction)

    @property
    def reverse_delay(self):
        # Old calibration profiles must not disable the 200ms bridge coast.
        return max(.2,self.config.reverse_delay)

    def update(self, current_time: float) -> MotorCommand:
        """Use monotonic seconds. In simulation commands take effect at this tick."""
        if not isfinite(current_time):
            raise ValueError("Expected a finite monotonic time")
        direction = self._target.direction
        opposite = direction != self._last_direction

        # Even if a new action arrived immediately after stop(), emit coast first.
        if self._driving and (self.state is MotorState.STOPPED or opposite):
            self._driving = False
            self._restart_after = current_time + self.reverse_delay
            if direction:
                self.state = MotorState.REVERSING
            return _STOP
        if not direction:
            return _STOP

        if not self._driving:
            if self._last_direction and (opposite or self.state is MotorState.REVERSING):
                if current_time < self._restart_after - 1e-12:
                    self.state = MotorState.REVERSING
                    return _STOP
            self.state = MotorState.STARTING
            self._driving = True
            self._last_direction = direction
            self._running_after = current_time + self.config.start_duration
            return MotorCommand(self._startup_pwm(direction), direction)

        if current_time < self._running_after:
            return MotorCommand(self._startup_pwm(direction), direction)
        self.state = MotorState.RUNNING
        return self._target

    def _startup_pwm(self, direction):
        if not self.config.start_duration:
            return self._target.pwm
        return max(self._target.pwm,self.config.start_pwm)

    def confirm_start(self, current_time: float) -> None:
        """Anchor the startup hold to the first successful hardware start ACK."""
        if self.state is MotorState.STARTING:
            self._running_after = current_time + self.config.start_duration

    def transition_remaining(self, current_time: float) -> float:
        """Seconds until the current startup/reversal transition can finish."""
        if not isfinite(current_time):
            raise ValueError("Expected a finite monotonic time")
        if self.state is MotorState.STARTING:
            return max(0.0, self._running_after - current_time)
        if self.state is MotorState.REVERSING:
            return max(0.0, self._restart_after - current_time)
        return 0.0

    def confirm_stop(self, current_time: float) -> None:
        """Hardware adapter calls once on the first coast ACK before the next update."""
        if not isfinite(current_time):
            raise ValueError("Expected a finite monotonic time")
        if not self._driving:
            self._restart_after = max(self._restart_after, current_time + self.reverse_delay)

    def stop(self) -> None:
        self._target = _STOP
        if self.state is not MotorState.ERROR:
            self.state = MotorState.STOPPED

    def set_error(self) -> None:
        """Latch the fault. Create a new controller after explicit recovery."""
        self.stop()
        self.state = MotorState.ERROR
