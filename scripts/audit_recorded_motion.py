"""Read-only audit of recorded image-plane speed and direction; no hardware access."""
import csv
import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SESSION = ROOT / 'datasets/dynamics/raw/20261204_231054_057318'
OUTPUT = ROOT / 'runs/dynamics/audit_20261204_231054_057318'


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (SESSION/'tracks_actions.csv').open(encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    valid = [(i,r) for i,r in enumerate(rows) if all(r[k]=='True' for k in
             ('observation_valid','command_known','measurement_valid')) and r['command_in_flight']=='False']
    picks = [next((i for i,r in valid if r['acked_action']==str(a) and
                   np.hypot(float(r['toy_vx']),float(r['toy_vy']))>s),0)
             for a,s in [(180,0),(195,100),(-195,0),(225,100),(-225,100),(255,100),(-255,100),(0,100)]]
    cap = cv2.VideoCapture(str(SESSION/'raw.avi'))
    images=[]
    for i in picks:
        cap.set(cv2.CAP_PROP_POS_FRAMES,i)
        ok,im=cap.read()
        if not ok:raise RuntimeError(f'Cannot read frame {i}')
        r=rows[i]
        h,w=im.shape[:2]
        im=cv2.resize(im,(768,432))
        x,y=float(r['toy_x']),float(r['toy_y'])
        cv2.circle(im,(round(x*768/w),round(y*432/h)),14,(0,255,255),2)
        cv2.putText(im,f"frame {i} action {r['acked_action']} speed "
                    f"{np.hypot(float(r['toy_vx']),float(r['toy_vy'])):.0f} px/s",
                    (12,25),0,.6,(0,255,255),2)
        images.append(im)
    cap.release()
    cv2.imwrite(str(OUTPUT/'samples.jpg'),np.vstack([np.hstack(images[k:k+2]) for k in range(0,len(images),2)]))
    print(json.dumps(dict(picks=picks,valid_samples=len(valid),preview=str(OUTPUT/'samples.jpg'))))
    metadata=json.loads((SESSION/'metadata.json').read_text(encoding='utf-8'))
    pivots=np.asarray(metadata['pivots_fixed'],float)
    center=pivots.mean(axis=0)
    stamps=np.array([float(r['t_capture']) for r in rows])
    positions=np.array([[float(r['toy_x']),float(r['toy_y'])] if r['toy_x'] else [np.nan,np.nan] for r in rows])
    velocities=np.array([[float(r['toy_vx']),float(r['toy_vy'])] if r['toy_vx'] else [np.nan,np.nan] for r in rows])
    color=np.full_like(positions,np.nan)
    color_area=np.zeros(len(rows))
    cache=OUTPUT/'color_tracking.npz'
    cap=cv2.VideoCapture(str(SESSION/'raw.avi'))
    raw_packets=cap.set(cv2.CAP_PROP_FORMAT,-1)
    mask=None
    color_examples=[]
    for i in range(len(rows)):
        if not np.isfinite(positions[i]).all() and i not in picks:
            if not cap.grab():raise RuntimeError(f'Cannot grab frame {i}')
            continue
        ok,frame=cap.read()
        if not ok:raise RuntimeError(f'Cannot read frame {i}')
        small=cv2.imdecode(frame,cv2.IMREAD_REDUCED_COLOR_2) if raw_packets else cv2.resize(frame,None,fx=.5,fy=.5)
        if mask is None:
            mask=np.zeros(small.shape[:2],np.uint8)
            cv2.fillConvexPoly(mask,cv2.convexHull((pivots*.5).astype(np.int32)),255)
            mask=cv2.dilate(mask,np.ones((61,61),np.uint8))
        hsv=cv2.cvtColor(small,cv2.COLOR_BGR2HSV)
        green=cv2.inRange(hsv,np.array([35,70,80]),np.array([100,255,255])) & mask
        count,labels,stats,centroids=cv2.connectedComponentsWithStats(green)
        candidates=[j for j in range(1,count) if 4<=stats[j,cv2.CC_STAT_AREA]<=800]
        candidates.sort(key=lambda j:stats[j,cv2.CC_STAT_AREA],reverse=True)
        if candidates and (len(candidates)==1 or stats[candidates[0],cv2.CC_STAT_AREA]>2*stats[candidates[1],cv2.CC_STAT_AREA]):
            j=candidates[0];color[i]=centroids[j]*2;color_area[i]=stats[j,cv2.CC_STAT_AREA]
        if i in picks:
            image=cv2.resize(small,(768,432))
            if np.isfinite(color[i]).all():
                cv2.circle(image,tuple(np.rint(color[i]*.2).astype(int)),12,(0,0,255),2)
            if np.isfinite(positions[i]).all():
                cv2.circle(image,tuple(np.rint(positions[i]*.2).astype(int)),16,(0,255,255),2)
            cv2.putText(image,f'frame {i}: yellow=YOLO red=color',(10,24),0,.6,(0,255,255),2)
            color_examples.append(image)
        if i%500==0:print(f'Independent video tracking {i}/{len(rows)}',flush=True)
    cap.release()
    np.savez(cache,positions=color,area=color_area)
    cv2.imwrite(str(OUTPUT/'independent_samples.jpg'),np.vstack([np.hstack(color_examples[k:k+2]) for k in range(0,len(color_examples),2)]))
    independent_vel=np.full_like(velocities,np.nan)
    numerical_errors=[]
    def slope(t,p):
        t=t-t.mean()
        return (t[:,None]*p).sum(axis=0)/(t@t)
    for i in range(4,len(rows)):
        t=stamps[i-4:i+1]
        if np.max(np.diff(t))>.2:continue
        if np.isfinite(positions[i-4:i+1]).all() and np.isfinite(velocities[i]).all():
            numerical_errors.append(float(np.linalg.norm(slope(t,positions[i-4:i+1])-velocities[i])))
        if np.isfinite(color[i-4:i+1]).all():
            independent_vel[i]=slope(t,color[i-4:i+1])
    pair=np.isfinite(positions).all(axis=1)&np.isfinite(color).all(axis=1)
    distances=np.linalg.norm(positions[pair]-color[pair],axis=1)
    common=np.isfinite(velocities).all(axis=1)&np.isfinite(independent_vel).all(axis=1)
    # Only compare windows with consistently agreeing object identities.
    aligned=common.copy()
    for i in np.flatnonzero(common):
        aligned[i]=np.isfinite(positions[i-4:i+1]).all() and np.max(np.linalg.norm(positions[i-4:i+1]-color[i-4:i+1],axis=1))<40
    ix=np.flatnonzero(aligned)
    speed=np.linalg.norm(velocities[ix],axis=1)
    independent_speed=np.linalg.norm(independent_vel[ix],axis=1)
    moving=independent_speed>100
    starts={}
    schedule=[json.loads(line) for line in (SESSION/'schedule.jsonl').read_text(encoding='utf-8').splitlines() if line]
    for e in schedule:
        if e['event']=='interval_started':starts[e['request_id']]=e['t_ack']
    stable=np.zeros(len(rows),bool)
    for e in schedule:
        if e['event']=='interval_end' and e.get('valid',True) and e['request_id'] in starts:
            stable|=(stamps>=starts[e['request_id']]+.5)&(stamps<e['t'])
    usable=np.array([all(r[k]=='True' for k in ('observation_valid','command_known','measurement_valid')) and
                     r['command_in_flight']=='False' for r in rows])
    direction={}
    for label,v,p in [('yolo',velocities,positions),('independent_color',independent_vel,color)]:
        radial=p-center
        angular=(radial[:,0]*v[:,1]-radial[:,1]*v[:,0])/(radial**2).sum(axis=1)
        action=np.array([float(r['acked_action']) if r['acked_action'] else 0 for r in rows])
        good=stable&usable&np.isfinite(angular)&(np.linalg.norm(v,axis=1)>100)&(np.abs(angular)>.1)&(action!=0)
        groups={}
        for sign in (-1,1):
            a=angular[good&(np.sign(action)==sign)]
            groups[str(sign)]=dict(samples=len(a),positive_rotation_fraction=float(np.mean(a>0)) if len(a) else None)
        direction[label]=groups
    def quantiles(a):
        return dict(n=len(a),median=float(np.median(a)),p90=float(np.quantile(a,.9))) if len(a) else dict(n=0)
    result=dict(frames=len(rows),detected=int(np.isfinite(positions).all(axis=1).sum()),velocity_samples=int(np.isfinite(velocities).all(axis=1).sum()),
        usable_samples=int(usable.sum()),velocity_recalculation_max_error_px_s=max(numerical_errors,default=None),
        independent_color_frames=int(np.isfinite(color).all(axis=1).sum()),
        yolo_color_position_error_px=quantiles(distances),
        matched_speed_windows=len(ix),moving_speed_windows=int(moving.sum()),
        speed_absolute_error_px_s=quantiles(np.abs(speed[moving]-independent_speed[moving])),
        speed_relative_error=quantiles(np.abs(speed[moving]-independent_speed[moving])/independent_speed[moving]),
        velocity_window_time_lag_ms=quantiles(np.array([
            (stamps[i]-stamps[i-4:i+1].mean())*1000 for i in range(4,len(rows))
            if np.isfinite(velocities[i]).all()])),
        direction=direction,notes=['Image-plane px/s only; five-frame regression, not instantaneous velocity.',
            'Color check uses toy appearance and fixed pivot ROI; not manual ground truth.',
            'Color is evaluated at YOLO-detected frames. Speed comparison requires five positions within 40 px, color speed >100 px/s.',
            'Direction excludes the first 0.5 s of an interval, speed <=100 px/s and angular speed <=0.1 rad/s.',
            'Rotation about pivot centroid; +angular means clockwise in image coordinates.'])
    (OUTPUT/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    with (OUTPUT/'frame_checks.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f);writer.writerow(['frame_id','color_x','color_y','color_vx','color_vy','yolo_x','yolo_y','yolo_vx','yolo_vy'])
        for i in range(len(rows)):writer.writerow([i,*color[i],*independent_vel[i],*positions[i],*velocities[i]])
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
