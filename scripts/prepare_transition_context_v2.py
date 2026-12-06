"""Snapshot transition_context_v1 plus newer consistent recordings, without training.

Consistency rule (2026-12-06): a new session is added only if its per-PWM speed matches the
reference recording 20261206_181531_108749. 20261206_195439_592816 ran 0.71x the reference
(0.66 -> 0.87 during the session; battery/mechanical state differed) and is excluded.
Camera freezes: exact repeat runs >=3 frames plus the five following frames are masked,
the same policy as relative_transitions_v1.
"""
import hashlib
import json
import shutil
from pathlib import Path

from dynamics.config import ROOT
from dynamics.transition_data import load_transition_session

OLD = ROOT/'datasets/dynamics/train_sets/transition_context_v1'
OUTPUT = ROOT/'datasets/dynamics/train_sets/transition_context_v2'
VALIDATION = '20261205_214343_466738'
REQUIRED = ['metadata.json', 'commands.jsonl', 'schedule.jsonl', 'observations.csv', 'tracks_actions.csv']
ADDED = {'20261206_181531_108749': ROOT/'runs/dynamics/recording_quality_20261206_181531/report.json'}
EXCLUDED = {'20261206_195439_592816': 'Speed 0.71x reference at the same PWM (0.66 -> 0.87 during the '
                                      'session); toy state inconsistent with the other recordings'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if OUTPUT.exists():
        raise ValueError(f'Output exists: {OUTPUT}')
    old = json.loads((OLD/'preparation.json').read_text())
    sources = [OLD/name for name in old['sessions']]
    exclusions = {}
    for session, quality_path in ADDED.items():
        source = ROOT/'datasets/dynamics/raw'/session
        meta = json.loads((source/'metadata.json').read_text(encoding='utf-8'))
        if not meta.get('completed') or not meta.get('workers_stopped'):
            raise ValueError(f'Session is incomplete: {session}')
        audit = json.loads(quality_path.read_text())
        if audit['decoded_frames'] != audit['expected_frames'] or audit['decode_failures']:
            raise ValueError(f'Recording frame count/decode mismatch: {session}')
        frame_ids = set()
        for start, end, count in audit['exact_repeat_runs']:
            if count >= 3:
                frame_ids.update(range(int(start), int(end) + 6))
        exclusions[session] = sorted(frame_ids)
        sources.append(source)
    OUTPUT.mkdir(parents=True)
    provenance, reports = [], []
    for source in sources:
        dest = OUTPUT/source.name
        dest.mkdir()
        for name in REQUIRED:
            shutil.copy2(source/name, dest/name)
            provenance.append(dict(session=source.name, file=name, source=str(source/name), sha256=sha(source/name)))
        if (source/'camera_exclusions.json').exists():
            shutil.copy2(source/'camera_exclusions.json', dest/'camera_exclusions.json')
        if exclusions.get(source.name):
            (dest/'camera_exclusions.json').write_text(json.dumps(dict(frame_ids=exclusions[source.name]), indent=2))
        blocks, report = load_transition_session(dest)
        if not any(len(b.times) >= 10 for b in blocks):
            raise ValueError(f'No continuous ten-frame observed history: {source.name}')
        reports.append(report)
    summary = dict(sessions=[p.name for p in sources], validation_session=VALIDATION, base=str(OLD),
                   added=list(ADDED), excluded=EXCLUDED, quality_reports={k: str(v) for k, v in ADDED.items()},
                   reports=reports, provenance=provenance, representation='pivot_transition_v1',
                   policy=old.get('policy'))
    (OUTPUT/'preparation.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(dict(sessions=summary['sessions'],
                          supervised_states={r['session']: r['supervised_states'] for r in reports}), indent=1))
    print('Saved:', OUTPUT)


if __name__ == '__main__':
    main()
