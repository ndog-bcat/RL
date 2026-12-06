"""Snapshot analyzed sessions and mask repeated camera frames for training."""
import csv
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SESSIONS = ('20261205_211928_594808', '20261205_212525_595123',
            '20261205_213607_448809', '20261205_214343_466738',
            '20261206_044958_373857')
NEW_SESSION = SESSIONS[-1]
VALIDATION = '20261205_214343_466738'
FILES = ('metadata.json', 'commands.jsonl', 'schedule.jsonl',
         'observations.csv', 'tracks_actions.csv')


def main():
    source = ROOT/'datasets/dynamics/raw'
    output = ROOT/'datasets/dynamics/train_sets/relative_transitions_v1'
    quality = ROOT/'runs/dynamics/recording_quality_20261206_044958/report.json'
    if output.exists():
        raise RuntimeError(f'Output already exists: {output}')
    audit = json.loads(quality.read_text())
    if audit['decoded_frames'] != audit['expected_frames'] or audit['decode_failures']:
        raise ValueError('Recording frame count/decode mismatch')
    # Reduced-resolution exact repeat runs >=3 frames, including the confirmed
    # full-resolution freeze. Preserve raw video/CSV; mask only the snapshot.
    runs = [(int(a),int(b)) for a,b,count in audit['exact_repeat_runs'] if count>=3]
    with (source/NEW_SESSION/'frames.csv').open(newline='') as f:
        frames = list(csv.DictReader(f))
    excluded = set()
    for start,end in runs:
        # Reset the five-observation velocity support after the repeated frame.
        excluded.update(int(frames[i]['frame_id']) for i in range(start,min(end+6,len(frames))))
    for session in SESSIONS:
        meta=json.loads((source/session/'metadata.json').read_text())
        if not meta.get('completed') or not meta.get('workers_stopped'):
            raise ValueError(f'Session is incomplete: {session}')
        for name in FILES:
            if not (source/session/name).is_file():raise FileNotFoundError(source/session/name)
    output.mkdir(parents=True)
    provenance = []
    for session in SESSIONS:
        dest=output/session;dest.mkdir()
        for name in FILES:
            original=source/session/name
            digest=hashlib.sha256(original.read_bytes()).hexdigest()
            shutil.copy2(original,dest/name)
            provenance.append(dict(session=session,file=name,source=str(original),source_sha256=digest))
        if session == NEW_SESSION:
            for name in ('observations.csv','tracks_actions.csv'):
                path=dest/name
                with path.open(encoding='utf-8',newline='') as f:
                    reader=csv.DictReader(f);columns=reader.fieldnames;rows=list(reader)
                for row in rows:
                    if int(row['frame_id']) in excluded:
                        for key in ('toy_detected','velocity_valid','observation_valid','measurement_valid'):
                            if key in row:row[key]='False'
                with path.open('w',encoding='utf-8',newline='') as f:
                    writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader();writer.writerows(rows)
    summary=dict(sessions=list(SESSIONS),validation_session=VALIDATION,
        excluded_camera_frame_ids=sorted(excluded),repeated_frame_runs=runs,
        policy='Mask repeats >=3 frames and five following frames; retain existing communication/measurement filters',
        quality_report=str(quality),provenance=provenance)
    (output/'preparation.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('Prepared:',output)
    print('Sessions:',len(SESSIONS),'Excluded camera frames:',len(excluded))


if __name__ == '__main__':
    main()
