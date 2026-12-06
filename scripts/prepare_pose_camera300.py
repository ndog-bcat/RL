"""Preserve the reviewed export and combine it with the existing pose dataset."""

import argparse
import csv
import hashlib
import json
import math
import shutil
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import yaml

ROOT = Path(__file__).resolve().parents[1]


def validate(text, location):
    for index, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        v = [float(x) for x in line.split()]
        if (len(v) != 23 or not all(math.isfinite(x) for x in v)
                or v[0] not in (0, 1, 2)
                or not all(0 <= x <= 1 for x in v[1:5])
                or min(v[3:5]) <= 0):
            raise ValueError(f"Invalid label: {location}:{index}")
        for k in range(5, 23, 3):
            if not (0 <= v[k] <= 1 and 0 <= v[k+1] <= 1 and v[k+2] in (0, 1, 2)):
                raise ValueError(f"Invalid point: {location}:{index}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations', type=Path, required=True)
    args = parser.parse_args()
    base = ROOT / 'datasets/cat_pose_huge'
    camera = ROOT / 'datasets/auto_review/new_camera100'
    output = ROOT / 'datasets/cat_pose_camera300'
    archive_dir = ROOT / 'datasets/cvat_exports/dynamics_20261205_reviewed300'
    if output.exists() or archive_dir.exists():
        parser.error('Output already exists; existing data will not be overwritten.')
    schema = yaml.safe_load((base / 'data.yaml').read_text(encoding='utf-8-sig'))
    rows = list(csv.DictReader((camera / 'manifest.csv').open(encoding='utf-8-sig', newline='')))
    rows.sort(key=lambda r: int(r['frame']))
    if len(rows) != 300:
        raise ValueError('Expected 300 camera images')
    # Last 20% is held out as one temporal block. Leave >1 second before it.
    val_start = rows[240]
    cutoff = int(val_start['frame']) - float(val_start['fps'])
    samples = []
    hashes = set()
    for split in ('train', 'val'):
        for image in sorted((base / 'images' / split).iterdir()):
            if not image.is_file():
                continue
            label = base / 'labels' / split / (image.stem + '.txt')
            text = label.read_text(encoding='utf-8-sig')
            validate(text, label)
            hashes.add(hashlib.sha256(image.read_bytes()).hexdigest())
            samples.append((image, text, split, 'cat_pose_huge'))
    excluded = []
    with ZipFile(args.annotations) as z:
        if z.testzip():
            raise ValueError('Corrupt ZIP')
        exported = yaml.safe_load(z.read('data.yaml'))
        if any(exported[k] != schema[k] for k in ('names', 'kpt_shape')):
            raise ValueError('Schema differs from base dataset')
        entries = [n for n in z.namelist() if n.startswith('labels/') and n.endswith('.txt')]
        labels = {Path(n).stem: n for n in entries}
        expected = {Path(r['image']).stem for r in rows}
        listed = [Path(n).stem for n in z.read('train.txt').decode('utf-8-sig').splitlines() if n.strip()]
        if len(entries) != len(labels) or set(labels) - expected or len(listed) != 300 or set(listed) != expected:
            raise ValueError('ZIP image membership mismatch')
        for r in rows:
            image = camera / r['image']
            if not image.is_file():
                raise ValueError(f'Missing image: {image}')
            if image.stem not in labels:
                excluded.append(dict(image=image.name, reason='missing_label_unconfirmed_background'))
                continue
            text = z.read(labels[image.stem]).decode('utf-8-sig')
            validate(text, labels[image.stem])
            frame = int(r['frame'])
            if cutoff <= frame < int(val_start['frame']):
                excluded.append(dict(image=image.name, reason='temporal_gap_before_validation'))
                continue
            digest = hashlib.sha256(image.read_bytes()).hexdigest()
            if digest in hashes:
                raise ValueError(f'Duplicate new image: {image}')
            hashes.add(digest)
            split = 'val' if frame >= int(val_start['frame']) else 'train'
            samples.append((image, text, split, 'camera_reviewed300'))
    if len({p.stem for p, _, _, _ in samples}) != len(samples):
        raise ValueError('Duplicate image names')
    archive_dir.mkdir(parents=True)
    saved_zip = archive_dir / args.annotations.name
    shutil.copy2(args.annotations, saved_zip)
    manifest = []
    for split in ('train', 'val'):
        (output / 'images' / split).mkdir(parents=True)
        (output / 'labels' / split).mkdir(parents=True)
    for image, text, split, source in samples:
        shutil.copy2(image, output / 'images' / split / image.name)
        (output / 'labels' / split / (image.stem + '.txt')).write_text(text, encoding='utf-8')
        manifest.append(dict(image=image.name, split=split, source=source, original_image=str(image)))
    schema['path'] = output.as_posix()
    (output / 'data.yaml').write_text(yaml.safe_dump(schema, sort_keys=False), encoding='utf-8')
    for name, selection in [('old_val', [r for r in manifest if r['source']=='cat_pose_huge' and r['split']=='val']),
                            ('camera_val', [r for r in manifest if r['source']=='camera_reviewed300' and r['split']=='val'])]:
        (output / (name+'.txt')).write_text(''.join((output/'images'/r['split']/r['image']).as_posix()+'\n' for r in selection), encoding='utf-8')
        subset = dict(schema, val=name+'.txt')
        (output / (name+'.yaml')).write_text(yaml.safe_dump(subset, sort_keys=False), encoding='utf-8')
    with (output/'manifest.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0])); w.writeheader(); w.writerows(manifest)
    summary = dict(total=len(samples), splits=dict(Counter(r['split'] for r in manifest)),
                   source_splits=dict(Counter(r['source']+'/'+r['split'] for r in manifest)),
                   excluded=excluded, archived_zip=str(saved_zip),
                   zip_sha256=hashlib.sha256(saved_zip.read_bytes()).hexdigest(),
                   validation_policy='Preserve old split; last 60 new frames held out with >1 second gap. Same recording, not independent-session validation.')
    (output/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
