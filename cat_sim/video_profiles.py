"""Apply only supported parts of the provisional bbox speed estimates."""
import json
from dataclasses import replace
from pathlib import Path

from .model import CatConfig


def video_config(cat, *, profile_path=None):
    path=Path(profile_path) if profile_path else Path(__file__).with_name('video_speed_profiles.json')
    data=json.loads(path.read_text(encoding='utf-8'))
    profile=data['cats'][cat]
    locations=json.loads(Path(__file__).with_name('observation_spots.json').read_text(encoding='utf-8'))
    preferences=locations['cats'][cat]
    spots=tuple(tuple(locations['spots'][key]['position']) for key in preferences)
    labels=tuple(locations['spots'][key]['label'] for key in preferences)
    body=json.loads(Path(__file__).with_name('body_screen_reference.json').read_text(encoding='utf-8'))
    x1,y1,x2,y2=body['cats'][cat]['body_box_pixels']
    ref_w,ref_h=body['reference_screen_size']
    view_w,view_h=body['simulation_viewport']
    scale_x,scale_y=body['simulation_pixels_per_unit']
    # Fixed reference calibration: changing preview resolution must not resize
    # the simulated body. Never use a noisy detector box as body dimensions.
    body_length=(x2-x1)/ref_w*view_w/scale_x
    body_width=(y2-y1)/ref_h*view_h/scale_y
    # Later measurement (42-interval motion analysis) overrides the older caps.
    measured=json.loads(Path(__file__).with_name('video_motion_profiles.json').read_text(encoding='utf-8'))
    params={**profile['applied_parameters'],**measured['cats'][cat]['applied_parameters']}
    return replace(CatConfig(),**params,observation_spots=spots,
                   observation_weights=tuple(preferences.values()),observation_labels=labels,
                   body_length=body_length,body_width=body_width)


def save_profiles(report_path, destination=None):
    report=json.loads(Path(report_path).read_text(encoding='utf-8'))
    cats={}
    for cat,stats in report['stats'].items():
        # p90 is a provisional control speed cap, NOT a measured physical max.
        follow=stats['close']['p90']
        cut=stats.get('cut',stats['close'])['p90']
        applied=dict(pursuit_speed=max(follow,cut),follow_speed=follow,cut_speed=cut)
        cats[cat]=dict(applied_parameters=applied,observed_speed_distributions=stats,
            missing_or_unapplied=['acceleration','braking','lunge_speed','return_speed','lateral_acceleration','turn_rate'],
            cut_source='cut clips' if 'cut' in stats else 'fallback: same cat close pursuit',
            reason='Only pursuit caps applied. Sparse/transient lunge/coast/return data retained as observations, not trustworthy motor limits.')
    result=dict(calibrated=False,status='partial_video_speed_profile',units=report['units'],
                source=str(Path(report_path).resolve()),keypoints_used=False,cats=cats,
                caveats=report['caveats'],interpretation='Statistical speed fitting, not learned behavior dynamics or transfer validation.')
    path=Path(destination) if destination else Path(__file__).with_name('video_speed_profiles.json')
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return result
