"""Inventory existing recordings and snapshot usable observations, without training."""
import csv
import hashlib
import json
import shutil
from pathlib import Path

from dynamics.config import ROOT
from dynamics.transition_data import load_transition_session


def main():
    old=ROOT/'datasets/dynamics/train_sets/relative_transitions_v1'
    output=ROOT/'datasets/dynamics/train_sets/transition_context_v1'
    if output.exists():raise ValueError(f'Output exists: {output}')
    candidates=[]
    for parent in (ROOT/'datasets/dynamics/raw',ROOT/'datasets/dynamics/train_sets/4dir_v1'):
        for p in sorted(parent.iterdir()):
            if p.is_dir() and (p/'metadata.json').exists():candidates.append(p)
    inventory=[];accepted=[]
    required=['metadata.json','commands.jsonl','schedule.jsonl','observations.csv','tracks_actions.csv']
    for original in candidates:
        source=old/original.name if (old/original.name).is_dir() else original
        missing=[name for name in required if not (source/name).is_file()]
        entry=dict(session=original.name,original=str(original),source=str(source),missing=missing)
        if missing:entry.update(included=False,reason='Not analyzed; no usable coordinate/action table')
        else:
            try:
                blocks,report=load_transition_session(source)
                if not any(len(b.times)>=10 for b in blocks):raise ValueError('No continuous ten-frame observed history')
                entry.update(included=True,report=report);accepted.append(source)
            except ValueError as error:entry.update(included=False,reason=str(error))
        inventory.append(entry)
    validation='20261205_214343_466738'
    if not any(p.name==validation for p in accepted):raise ValueError('Original validation session unavailable')
    output.mkdir(parents=True);provenance=[]
    camera=json.loads((old/'preparation.json').read_text())
    for source in accepted:
        dest=output/source.name;dest.mkdir()
        for name in required:
            shutil.copy2(source/name,dest/name)
            provenance.append(dict(session=source.name,file=name,source=str(source/name),sha256=hashlib.sha256((source/name).read_bytes()).hexdigest()))
        if source.name=='20261206_044958_373857':
            (dest/'camera_exclusions.json').write_text(json.dumps(dict(frame_ids=camera['excluded_camera_frame_ids']),indent=2))
    report=dict(sessions=[p.name for p in accepted],validation_session=validation,
        inventory=inventory,provenance=provenance,representation='pivot_transition_v1',
        policy='Keep observed histories; add request/ACK context; ambiguous target loss masked. Unknown communication, discarded attempts and camera exclusions are still rejected.')
    (output/'preparation.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(included=report['sessions'],excluded=[dict(session=e['session'],reason=e.get('reason')) for e in inventory if not e['included']]),indent=2))
    print('Saved:',output)


if __name__=='__main__':main()
