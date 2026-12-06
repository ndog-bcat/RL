"""Signed integer PWM actions; model inputs may separately use PWM / 255."""
from math import isfinite
from numbers import Real

DRIVE_PWM = 255
MIN_DRIVE_PWM = 180
ACTION_VALUES = tuple(range(-DRIVE_PWM, -MIN_DRIVE_PWM + 1)) + (0,) + tuple(range(MIN_DRIVE_PWM, DRIVE_PWM + 1))


def validate_action(action):
    if isinstance(action, bool) or not isinstance(action, Real):
        raise ValueError('Expected signed integer PWM -255..-180, 0, or 180..255')
    if not isfinite(action) or action != int(action) or (action != 0 and not MIN_DRIVE_PWM <= abs(action) <= DRIVE_PWM):
        raise ValueError('Expected signed integer PWM -255..-180, 0, or 180..255')
    return int(action)


def action_to_pwm(action, min_pwm=MIN_DRIVE_PWM, max_pwm=DRIVE_PWM):
    """Split signed PWM into magnitude and direction without rescaling."""
    action = validate_action(action)
    if type(min_pwm) is not int or type(max_pwm) is not int or not 0 < min_pwm <= max_pwm <= 255:
        raise ValueError('Expected integer PWM limits in 1..255')
    if action == 0:
        return 0, 0
    if not min_pwm <= abs(action) <= max_pwm:
        raise ValueError('Action PWM is outside configured limits')
    return abs(action), 1 if action > 0 else -1
