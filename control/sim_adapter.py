"""Virtual-time adapter for the same MotorController used by ESP32Adapter."""
from dataclasses import dataclass
from math import isfinite

from .motor_controller import MotorCommand, MotorController


@dataclass(frozen=True)
class AppliedSegment:
    duration_s: float
    command: MotorCommand


class SimulationAdapter:
    """Split a simulation step at control transitions; never skip reversal deadtime.

    Feed each segment.command.model_action and duration_s into the dynamics
    model in order. No model, hardware connection or episode termination lives here.
    """
    def __init__(self, controller=None, start_time=0.):
        if not isfinite(start_time):raise ValueError('Invalid start time')
        self.controller = controller or MotorController()
        self.time = float(start_time)
        self.applied = MotorCommand(0,0)

    def advance(self, action, dt):
        if not isfinite(dt) or dt <= 0:
            raise ValueError('dt must be finite and positive')
        self.controller.set_action(action)
        end = self.time + dt
        segments = []
        while self.time < end:
            command = self.controller.update(self.time)
            if command != self.applied:
                if command.pwm and not self.applied.pwm:
                    self.controller.confirm_start(self.time)
                elif not command.pwm:
                    self.controller.confirm_stop(self.time)
            self.applied = command
            remaining = self.controller.transition_remaining(self.time)
            duration = min(end-self.time,remaining) if remaining > 1e-12 else end-self.time
            if segments and segments[-1].command == command:
                previous = segments.pop()
                segments.append(AppliedSegment(duration+previous.duration_s,command))
            else:
                segments.append(AppliedSegment(duration,command))
            self.time = min(end,self.time+duration)
        return segments
