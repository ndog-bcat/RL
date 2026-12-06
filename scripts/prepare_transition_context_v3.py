"""transition_context_v3 = transition_context_v2 + 20261206_213618_736975 (fully charged, 2026-12-06 21:36).

The new session is copied from its snapshot made by scripts.prepare_validation_session, so the
v3 dataset and that held-out snapshot share exactly the same frame exclusions (multiple toys,
off-path detections, camera freezes). Speed matched the 18:15 reference (0.99x).
Suggested validation session: 20261206_213618_736975 (longest clean full schedule).
"""
import json
import shutil

from dynamics.config import ROOT
from dynamics.transition_data import load_transition_session

BASE = ROOT/'datasets/dynamics/train_sets/transition_context_v2'
NEW = '20261206_213618_736975'
SNAPSHOT = ROOT/'datasets/dynamics/train_sets'/f'validation_{NEW}'
OUTPUT = ROOT/'datasets/dynamics/train_sets/transition_context_v3'


def main():
    if OUTPUT.exists():
        raise ValueError(f'Output exists: {OUTPUT}')
    if not (SNAPSHOT/NEW).is_dir():
        raise FileNotFoundError(f'Run first: python -m scripts.prepare_validation_session {NEW}')
    base = json.loads((BASE/'preparation.json').read_text())
    OUTPUT.mkdir(parents=True)
    for session in base['sessions']:
        shutil.copytree(BASE/session, OUTPUT/session)
    shutil.copytree(SNAPSHOT/NEW, OUTPUT/NEW)
    reports = [load_transition_session(OUTPUT/s)[1] for s in base['sessions'] + [NEW]]
    snapshot = json.loads((SNAPSHOT/'preparation.json').read_text())
    summary = dict(sessions=base['sessions'] + [NEW], base=str(BASE), added=[NEW],
                   added_preparation={k: v for k, v in snapshot.items() if k != 'provenance'},
                   excluded=base.get('excluded'), suggested_validation_session=NEW,
                   representation='pivot_transition_v1', reports=reports, policy=base.get('policy'))
    (OUTPUT/'preparation.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({r['session']: r['supervised_states'] for r in reports}, indent=1))
    print('Saved:', OUTPUT)


if __name__ == '__main__':
    main()
