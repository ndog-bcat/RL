"""Generate editable CVAT pose drafts and retain prediction confidence separately."""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch
import yaml
from ultralytics import YOLO

from scripts.prepare_pose_dataset import ROOT


def load_schema(dataset, export):
    schema = yaml.safe_load((dataset / "data.yaml").read_text(encoding="utf-8-sig"))
    reference = yaml.safe_load((export / "data.yaml").read_text(encoding="utf-8-sig"))
    if schema["names"] != {0: "reo", 1: "oz", 2: "toy"} or schema["kpt_shape"] != [6, 3]:
        raise ValueError("Unexpected dataset class order or keypoint shape")
    if any(reference[k] != schema[k] for k in ("names", "kpt_shape")):
        raise ValueError("CVAT export and training dataset disagree")
    slots = defaultdict(set)
    for path in (dataset / "labels").rglob("*.txt"):
        for line in path.read_text().splitlines():
            values = [float(v) for v in line.split()]
            if len(values) != 23 or values[0] not in schema["names"]:
                raise ValueError(f"Invalid existing pose label: {path}")
            for index in range(6):
                visibility = values[7 + 3 * index]
                if visibility not in (0, 1, 2):
                    raise ValueError(f"Invalid existing visibility: {path}")
                if visibility:
                    slots[int(values[0])].add(index)
    if dict(slots) != {0: set(range(6)), 1: set(range(6)), 2: {0, 1, 2}}:
        raise ValueError(f"Unrecognized active keypoint slots: {dict(slots)}")
    return schema, reference, slots


def validate_labels(images, label_dir, schema):
    if {p.stem for p in images} != {p.stem for p in label_dir.glob("*.txt")}:
        raise ValueError("Image/label names do not match one-to-one")
    for path in label_dir.glob("*.txt"):
        for line in path.read_text().splitlines():
            values = [float(v) for v in line.split()]
            if len(values) != 23 or any(not math.isfinite(v) for v in values):
                raise ValueError(f"Invalid row: {path}")
            if values[0] not in schema["names"] or not all(0 <= v <= 1 for v in values[1:5]):
                raise ValueError(f"Invalid box: {path}")
            if min(values[3:5]) <= 0:
                raise ValueError(f"Degenerate box: {path}")
            for offset in range(5, 23, 3):
                x, y, visibility = values[offset:offset + 3]
                if not (0 <= x <= 1 and 0 <= y <= 1 and visibility in (0, 1, 2)):
                    raise ValueError(f"Invalid keypoint: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Extraction directory containing manifest.csv")
    parser.add_argument("--model", type=Path, default=ROOT / "runs/pose/cat_pose_v2/weights/best.pt")
    parser.add_argument("--box-conf", type=float, default=0.1)
    parser.add_argument("--keypoint-review-conf", type=float, default=0.5, help="Review flag only; retains draft coordinates")
    parser.add_argument("--iou", type=float, default=0.7, help="Same-class NMS overlap threshold")
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    for value in (args.box_conf, args.keypoint_review_conf, args.iou):
        if not 0 <= value <= 1:
            parser.error("Confidence and IoU values must be in [0, 1]")
    if not torch.cuda.is_available() or args.device == "cpu":
        parser.error("This pipeline requires CUDA GPU inference")

    dataset = ROOT / "datasets/cat_pose_v2"
    export = ROOT / "datasets/cvat_exports/pose_extra_208"
    schema, reference, slots = load_schema(dataset, export)
    train_args = yaml.safe_load((ROOT / "runs/pose/cat_pose_v2/args.yaml").read_text())
    imgsz = train_args["imgsz"]
    model = YOLO(str(args.model))
    if model.task != "pose" or model.names != schema["names"]:
        raise ValueError("Model task or class names differ from existing dataset")
    if list(model.model.yaml["kpt_shape"]) != schema["kpt_shape"]:
        raise ValueError("Model keypoint shape differs from existing dataset")
    with (args.input / "manifest.csv").open(encoding="utf-8-sig", newline="") as handle:
        manifest = list(csv.DictReader(handle))
    extraction = json.loads((args.input / "extraction.json").read_text(encoding="utf-8"))
    if extraction["saved"] != len(manifest) or extraction["settings"]["count"] != len(manifest):
        raise ValueError("Extraction is incomplete or manifest count differs from extraction report")
    images = [args.input / row["image"] for row in manifest]
    if not images or len({p.stem for p in images}) != len(images):
        raise ValueError("Empty input or repeated image names")
    if any(not path.is_file() for path in images):
        raise ValueError("Missing input images")
    if {p.name for p in images} != {p.name for p in (args.input / "images/train").glob("*.jpg")}:
        raise ValueError("Input images and extraction manifest disagree")

    # A failed/partial annotation run is retained for inspection. Never overwrite it.
    output = args.input / "annotation"
    label_dir = output / "labels/train"
    output.mkdir(exist_ok=False)
    label_dir.mkdir(parents=True)
    report = []
    for image in images:
        result = model.predict(source=str(image), imgsz=imgsz, device=args.device,
                               conf=args.box_conf, iou=args.iou, batch=1, verbose=False)[0]
        if result.keypoints is None or tuple(result.keypoints.data.shape[1:]) != (6, 3):
            raise ValueError(f"Unexpected keypoint output for {image.name}")
        boxes = result.boxes.xywhn.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        confidences = result.boxes.conf.cpu().numpy()
        height, width = result.orig_shape
        raw_points = result.keypoints.data.cpu().numpy()
        rows = []
        detections = []
        counts = Counter(classes.tolist())
        for index, (box, cls, conf, points) in enumerate(zip(boxes, classes, confidences, raw_points)):
            if cls not in schema["names"] or not np.isfinite(box).all() or not np.isfinite(points).all():
                raise ValueError(f"Invalid prediction for {image.name}")
            normalized = points[:, :2] / np.array([width, height])
            row = [str(cls), *(f"{v:.8f}" for v in np.clip(box, 0, 1))]
            low = []
            invalid = []
            for slot, ((x, y), point) in enumerate(zip(normalized, points)):
                active = slot in slots[cls]
                valid = 0 <= x <= 1 and 0 <= y <= 1 and (x != 0 or y != 0)
                if active and point[2] < args.keypoint_review_conf:
                    low.append(slot)
                if active and not valid:
                    invalid.append(slot)
                # 2 marks a present draft point, not a confidence-derived occlusion judgement.
                if active and valid:
                    row.extend((f"{x:.8f}", f"{y:.8f}", "2"))
                else:
                    row.extend(("0", "0", "0"))
            rows.append(" ".join(row))
            detections.append({"label_row": index + 1, "class_id": int(cls), "class_name": schema["names"][cls],
                "box_xywhn": box.tolist(), "box_confidence": float(conf),
                "keypoints_xy_confidence_pixels": points.tolist(), "low_confidence_slots": low,
                "invalid_coordinate_slots": invalid, "duplicate_class": counts[cls] > 1})
        (label_dir / f"{image.stem}.txt").write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
        report.append({"image": image.name, "detections": detections,
                       "missing_classes": [schema["names"][c] for c in schema["names"] if c not in counts],
                       "no_detections": not bool(detections)})
        print(f"{image.name}: {len(detections)} objects", flush=True)

    validate_labels(images, label_dir, schema)
    # Reproduce the inspected CVAT export structure and image-list prefix.
    reference["path"] = "."
    reference["train"] = "train.txt"
    (output / "data.yaml").write_text(yaml.safe_dump(reference, sort_keys=False), encoding="utf-8")
    (output / "train.txt").write_text("".join(f"data/images/train/{p.name}\n" for p in images), encoding="utf-8")
    metadata = {"model": str(args.model), "imgsz": imgsz, "device": args.device,
                "box_conf": args.box_conf, "keypoint_review_conf": args.keypoint_review_conf,
                "iou": args.iou, "active_slots": {c: sorted(s) for c, s in slots.items()},
                "visibility_policy": "Present draft=2, absent/invalid/unused=0. Confidence stored separately.",
                "duplicate_policy": "Class-aware NMS; retain all surviving detections and flag repeated classes",
                "keypoint_names": "Not in YOLO export. Reuse the original CVAT project skeleton.",
                "images": report}
    (output / "predictions.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    with (output / "review.csv").open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "objects", "no_detections", "missing_classes", "duplicate_classes", "low_confidence_points"])
        for item in report:
            writer.writerow([item["image"], len(item["detections"]), item["no_detections"],
                             ";".join(item["missing_classes"]),
                             ";".join(sorted({d["class_name"] for d in item["detections"] if d["duplicate_class"]})),
                             sum(len(d["low_confidence_slots"]) for d in item["detections"])])
    annotation_zip = output / "cvat_annotations.zip"
    with ZipFile(annotation_zip, "x", ZIP_DEFLATED) as archive:
        for path in [output / "data.yaml", output / "train.txt", *sorted(label_dir.glob("*.txt"))]:
            archive.write(path, path.relative_to(output).as_posix())
    with ZipFile(output / "cvat_images.zip", "x", ZIP_DEFLATED) as archive:
        for path in images:
            archive.write(path, path.name)
    with ZipFile(annotation_zip) as archive:
        expected = {"data.yaml", "train.txt"} | {f"labels/train/{p.stem}.txt" for p in images}
        if set(archive.namelist()) != expected or archive.testzip():
            raise ValueError("Annotation ZIP verification failed")
    print(f"Validated {len(images)} image/label pairs. CVAT drafts: {annotation_zip}")


if __name__ == "__main__":
    main()
