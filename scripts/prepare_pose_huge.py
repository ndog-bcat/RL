"""Combine the original split with the 500 CVAT-reviewed training images."""

import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import yaml

from scripts.auto_annotate import validate_labels
from scripts.extract_new_frames import frame_number
from scripts.prepare_pose_dataset import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True, help="CVAT-reviewed 500-image YOLO Pose ZIP")
    args = parser.parse_args()
    original = ROOT / "datasets/cat_pose_v2"
    batch = ROOT / "datasets/auto_review/batch500"
    output = ROOT / "datasets/cat_pose_huge"
    if output.exists():
        parser.error(f"Dataset already exists: {output}. Existing files will not be overwritten.")
    schema = yaml.safe_load((original / "data.yaml").read_text(encoding="utf-8-sig"))
    with (original / "manifest.csv").open(encoding="utf-8-sig", newline="") as handle:
        previous = list(csv.DictReader(handle))
    with (batch / "manifest.csv").open(encoding="utf-8-sig", newline="") as handle:
        new = list(csv.DictReader(handle))
    if len(previous) != 401 or len(new) != 500:
        raise ValueError("Expected original 401 samples and 500 reviewed images")
    samples = []
    for row in previous:
        split, stem = row["split"], row["stem"]
        matches = list((original / "images" / split).glob(f"{stem}.*"))
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one source image: {stem}")
        samples.append(dict(stem=stem, split=split, image=matches[0],
                            label=original / "labels" / split / f"{stem}.txt",
                            source=row["source"], video=row["video"], timestamp=row["time"]))
    with ZipFile(args.annotations) as archive:
        if archive.testzip():
            raise ValueError("CVAT ZIP checksum failure")
        exported = yaml.safe_load(archive.read("data.yaml"))
        if any(exported[key] != schema[key] for key in ("names", "kpt_shape")):
            raise ValueError("CVAT class order or keypoint shape differs from original dataset")
        label_entries = [n for n in archive.namelist() if n.startswith("labels/") and n.endswith(".txt")]
        labels = {Path(n).stem: n for n in label_entries}
        expected = {Path(row["image"]).stem for row in new}
        train_names = [Path(n).stem for n in archive.read("train.txt").decode("utf-8-sig").splitlines()]
        if set(labels) != expected or len(label_entries) != 500 or len(train_names) != 500 or set(train_names) != expected:
            raise ValueError("CVAT export does not match the 500-image extraction manifest")
        for row in new:
            stem = Path(row["image"]).stem
            fps, frame = float(row["fps"]), int(row["frame"])
            for old in previous:
                if old["video"] == f"video{row['video']}":
                    distance = abs(frame - frame_number(old["stem"], fps))
                    gap = 2.0 if old["split"] == "val" else 0.5
                    if distance <= gap * fps:
                        raise ValueError(f"New image overlaps existing data: {stem}, {old['stem']}")
            samples.append(dict(stem=stem, split="train", image=batch / row["image"],
                label=archive.read(labels[stem]).decode("utf-8-sig"), source="cvat_reviewed_500",
                video=f"video{row['video']}", timestamp=row["timestamp_seconds"]))

    if len({s["stem"] for s in samples}) != 901:
        raise ValueError("Duplicate sample names")
    hashes = {}
    existing_duplicates = []
    label_repairs = []
    for sample in samples:
        digest = hashlib.sha256(sample["image"].read_bytes()).hexdigest()
        if digest in hashes:
            if sample["source"] == "cvat_reviewed_500":
                raise ValueError(f"New image duplicates another image: {sample['image']}")
            other = hashes[digest]
            existing_duplicates.append(dict(first=other["stem"], second=sample["stem"],
                                            first_split=other["split"], second_split=sample["split"]))
        else:
            hashes[digest] = sample
        if isinstance(sample["label"], Path) and not sample["label"].is_file():
            raise ValueError(f"Missing label: {sample['label']}")
        text = sample["label"].read_text() if isinstance(sample["label"], Path) else sample["label"]
        cleaned = []
        repairs = []
        for index, line in enumerate(text.splitlines(), 1):
            values = [float(v) for v in line.split()]
            if len(values) != 23:
                raise ValueError(f"Invalid keypoint count: {sample['stem']}, row {index}")
            if min(values[3:5]) <= 0:
                repairs.append(dict(row=index, action="remove_zero_area_object", before=line))
                continue
            tokens = line.split()
            for offset in range(5, 23, 3):
                x, y, visibility = values[offset:offset + 3]
                if visibility == 0 and not (0 <= x <= 1 and 0 <= y <= 1):
                    tokens[offset:offset + 3] = ["0", "0", "0"]
                    repairs.append(dict(row=index, action="normalize_outside_unlabeled_point", keypoint=(offset-5)//3, before=[x,y,visibility]))
            cleaned.append(" ".join(tokens))
        sample["clean_label"] = "\n".join(cleaned) + ("\n" if cleaned else "")
        sample["repaired"] = bool(repairs)
        if repairs:
            label_repairs.append(dict(stem=sample["stem"], split=sample["split"], repairs=repairs))

    output.mkdir()
    manifest = []
    for split in ("train", "val"):
        (output / "images" / split).mkdir(parents=True)
        (output / "labels" / split).mkdir(parents=True)
    for sample in samples:
        split, image, label = sample["split"], sample["image"], sample["label"]
        shutil.copy2(image, output / "images" / split / image.name)
        destination = output / "labels" / split / f"{sample['stem']}.txt"
        if isinstance(label, Path) and not sample["repaired"]:
            shutil.copy2(label, destination)
        else:
            destination.write_text(sample["clean_label"], encoding="utf-8")
        manifest.append(dict(stem=sample["stem"], source=sample["source"], video=sample["video"],
            time=sample["timestamp"], split=split, image_source=str(image),
            label_source=str(label) if isinstance(label, Path) else f"{args.annotations.resolve()}!labels/train/{sample['stem']}.txt"))
    for split in ("train", "val"):
        images = sorted((output / "images" / split).iterdir())
        validate_labels(images, output / "labels" / split, schema)
    # Preserve validation image membership and bytes, recording label repairs separately.
    for source in (original / "images/val").iterdir():
        if source.is_file():
            assert hashlib.sha256(source.read_bytes()).digest() == hashlib.sha256((output / "images/val" / source.name).read_bytes()).digest()
    schema["path"] = output.resolve().as_posix()
    (output / "data.yaml").write_text(yaml.safe_dump(schema, sort_keys=False), encoding="utf-8")
    with (output / "manifest.csv").open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    summary = dict(total=len(samples), split=dict(Counter(s["split"] for s in samples)),
                   sources=dict(Counter(s["source"] for s in samples)),
                   reviewed_zip=str(args.annotations.resolve()),
                   preserved_existing_duplicates=existing_duplicates,
                   label_repairs=label_repairs,
                   reviewed_zip_sha256=hashlib.sha256(args.annotations.read_bytes()).hexdigest())
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Ready: {output / 'data.yaml'}")


if __name__ == "__main__":
    main()
