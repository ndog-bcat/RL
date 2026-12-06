from pathlib import Path
import time


def clock():
    """One high-resolution QPC clock for capture, inference, requests and ACKs."""
    return time.perf_counter_ns()*1e-9

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = ROOT / 'runs/pose/cat_pose_camera300_ft/weights/best.pt'
RAW_ROOT = ROOT / 'datasets/dynamics/raw'
PROCESSED_ROOT = ROOT / 'datasets/dynamics/processed'
RUN_ROOT = ROOT / 'runs/dynamics'
INPUT_NAMES = ['x', 'y', 'vx', 'vy'] + [f'pivot_{i}_rel_{axis}' for i in range(4) for axis in ('x', 'y')] + ['pwm_a', 'pwm_b', 'previous_pwm_a', 'previous_pwm_b']
OUTPUT_NAMES = ['dx', 'dy', 'vx_next', 'vy_next']


def pwm_channels(pwm, direction):
    """GPIO25=A, GPIO26=B. One motor; channels are mutually exclusive."""
    return (int(pwm), 0) if direction == 1 else (0, int(pwm))


def step_pwm_action(action, delta):
    """Step through valid signed PWM values, skipping the unavailable range."""
    from control.actions import ACTION_VALUES, validate_action
    action=validate_action(action)
    if delta>0:return next((v for v in ACTION_VALUES if v>action),255)
    if delta<0:return next((v for v in reversed(ACTION_VALUES) if v<action),-255)
    return action
