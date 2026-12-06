"""Extract review frames without modifying the existing dataset or its split."""

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from scripts.prepare_pose_dataset import IMAGE_EXTS, ROOT, get_video_number
from scripts.extract_hard_frames import RANGES


def frame_number(stem, fps):
    match = re.search(r"_f(\d+)(?:_|$)", stem)
    if match:
        return int(match[1])
    match = re.search(r"_(\d+)s$", stem)
    if match:
        return round(float(match[1]) * fps)
    raise ValueError(f"Cannot recover source frame from {stem}")


def select_frames(candidates, count, spacing, focus, fraction):
    """Deterministic temporal spread with a reserved share for known hard ranges."""
    packed = []
    for frame in candidates:
        if not packed or frame - packed[-1] >= spacing:
            packed.append(frame)
    if count > len(packed):
        raise ValueError(f"Only {len(packed)}/{count} frames fit the requested spacing")
    hard = [f for f in packed if any(lo <= f <= hi for lo, hi in focus)]
    hard_count = min(len(hard), round(count * fraction))
    selected = [hard[i] for i in np.linspace(0, len(hard) - 1, hard_count, dtype=int)]
    selected_set = set(selected)
    remaining = [f for f in packed if f not in selected_set]
    selected.extend(remaining[i] for i in np.linspace(0, len(remaining) - 1, count - hard_count, dtype=int))
    return sorted(selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-spacing", type=float, default=0.5, help="Seconds between new frames")
    parser.add_argument("--existing-gap", type=float, default=0.5, help="Seconds around existing images")
    parser.add_argument("--val-gap", type=float, default=2.0, help="Seconds around held-out intervals")
    parser.add_argument("--focus-fraction", type=float, default=0.3)
    parser.add_argument("--counts", type=int, nargs=6, help="Explicit counts for videos 4..9")
    parser.add_argument("--plan-only", action="store_true", help="Check quotas and exclusions without writing files")
    args = parser.parse_args()
    if args.count <= 0 or any(not math.isfinite(v) or v < 0 for v in
                             (args.min_spacing, args.existing_gap, args.val_gap)):
        parser.error("Count must be positive and time gaps finite and nonnegative")
    if not 0 <= args.focus_fraction <= 1:
        parser.error("focus-fraction must be between 0 and 1")
    if args.counts and (min(args.counts) < 0 or sum(args.counts) != args.count):
        parser.error("counts must be nonnegative and sum to count")
    if args.output.exists():
        parser.error("Output already exists. Choose a new review directory.")

    dataset = ROOT / "datasets/cat_pose_v2"
    with (dataset / "manifest.csv").open(encoding="utf-8-sig", newline="") as handle:
        existing = list(csv.DictReader(handle))
    images = [p for p in (dataset / "images").rglob("*") if p.suffix.lower() in IMAGE_EXTS]
    if len(existing) != len(images) or {r["stem"] for r in existing} != {p.stem for p in images}:
        raise ValueError("Existing manifest and dataset images disagree")
    print(f"Existing samples: {len(existing)}. Split is preserved.")
    # Also avoid extracted-but-not-yet-used images, including other review batches.
    prior_stems = {p.stem for folder in (ROOT / "img_dataset", ROOT / "datasets/auto_review")
                   for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS}
    prior_stems.update(p.stem for p in images)
    plans = {}
    summaries = {}
    for video in range(4, 10):
        source = ROOT / f"clean_videos/clean_video_{video}.mp4"
        cap = cv2.VideoCapture(str(source))
        try:
            if not cap.isOpened():
                raise ValueError(f"Cannot open {source}")
            fps = cap.get(cv2.CAP_PROP_FPS)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        finally:
            cap.release()
        if not math.isfinite(fps) or fps <= 0 or total <= 0:
            raise ValueError(f"Invalid video metadata: {source}")
        old_frames = {frame_number(s, fps) for s in prior_stems if get_video_number(s) == video}
        intervals = []
        groups = defaultdict(list)
        for row in existing:
            if row["video"] == f"video{video}" and row["split"] == "val":
                groups[row["source"]].append(frame_number(row["stem"], fps))
        for frames in groups.values():
            # The old split reserves the tail of each source. Preserve that entire tail.
            intervals.append((min(frames) - args.val_gap * fps, total - 1))
        allowed = []
        reasons = Counter()
        for frame in range(total):
            if frame in old_frames:
                reasons["exact_existing_frame"] += 1
            elif any(lo <= frame <= hi for lo, hi in intervals):
                reasons["validation_interval"] += 1
            elif any(abs(frame - old) <= args.existing_gap * fps for old in old_frames):
                reasons["near_existing_frame"] += 1
            else:
                allowed.append(frame)
        spacing = max(1, math.ceil(args.min_spacing * fps))
        # A greedy packing gives a feasible capacity for default quota allocation.
        packed = []
        for frame in allowed:
            if not packed or frame - packed[-1] >= spacing:
                packed.append(frame)
        plans[video] = (source, fps, width, height, allowed, spacing, len(packed))
        summaries[video] = {"fps": fps, "total_frames": total, "eligible_frames": len(allowed),
                            "exclusions": dict(reasons), "validation_intervals_frames": intervals}

    capacities = {v: p[-1] for v, p in plans.items()}
    counts = dict(zip(range(4, 10), args.counts)) if args.counts else dict.fromkeys(plans, 0)
    if not args.counts:
        if sum(capacities.values()) < args.count:
            raise ValueError("Not enough eligible frames. Review gaps or reduce count.")
        # Allocate roughly equally across videos, redistributing when a short video fills up.
        for _ in range(args.count):
            video = min((v for v in plans if counts[v] < capacities[v]), key=lambda v: (counts[v], v))
            counts[video] += 1
    selections = {}
    for video, (source, fps, width, height, allowed, spacing, _) in plans.items():
        focus = [(round(lo * fps), round(hi * fps)) for lo, hi, _ in RANGES.get(source.name, [])]
        selections[video] = select_frames(allowed, counts[video], spacing, focus, args.focus_fraction)
        summaries[video]["requested"] = counts[video]

    if args.plan_only:
        print(json.dumps(summaries, indent=2))
        print(f"Plan validated: {sum(map(len, selections.values()))} frames. No files written.")
        return

    output_images = args.output / "images/train"
    output_images.mkdir(parents=True)
    fields = ["image", "video", "source", "frame", "timestamp_seconds", "fps", "width", "height", "known_hard_range"]
    with (args.output / "manifest.csv").open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for video, frames in selections.items():
            source, fps, width, height, *_ = plans[video]
            cap = cv2.VideoCapture(str(source))
            try:
                for frame in frames:
                    if not cap.set(cv2.CAP_PROP_POS_FRAMES, frame):
                        raise RuntimeError(f"Seek failed: {source}, frame {frame}")
                    ok, image = cap.read()
                    if not ok or image.shape[:2] != (height, width):
                        raise RuntimeError(f"Decode failed or resolution changed: {source}, frame {frame}")
                    name = f"{source.stem}_f{frame:06d}.jpg"
                    if not cv2.imwrite(str(output_images / name), image, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                        raise OSError(f"Cannot write {name}")
                    writer.writerow(dict(zip(fields, [f"images/train/{name}", video, str(source), frame,
                        frame / fps, fps, width, height,
                        any(lo <= frame / fps <= hi for lo, hi, _ in RANGES.get(source.name, []))])))
                    handle.flush()
            finally:
                cap.release()
            print(f"Video {video}: saved {len(frames)}, exclusions={summaries[video]['exclusions']}")
    summary = {"settings": vars(args) | {"output": str(args.output)}, "videos": summaries,
               "saved": sum(map(len, selections.values())),
               "selection": "Temporal coverage plus known hard ranges; no model confidence or pose-diversity guarantee"}
    (args.output / "extraction.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {summary['saved']} images to {args.output}")


if __name__ == "__main__":
    main()
