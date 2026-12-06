from pathlib import Path
import csv
import re
import shutil


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_ROOT = ROOT / "datasets" / "cat_pose_v2"

TRAIN_RATIO = 0.8

IMAGE_EXTS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


SOURCES = [
    {
        "name": "reviewed_193",
        "image_root": ROOT / "img_dataset" / "image",
        "label_root": (
            ROOT
            / "datasets"
            / "cvat_exports"
            / "pose_reviewed_193"
            / "labels"
        ),
    },
    {
        "name": "extra_208",
        "image_root": ROOT / "img_dataset" / "image_v2",
        "label_root": (
            ROOT
            / "datasets"
            / "cvat_exports"
            / "pose_extra_208"
            / "labels"
        ),
    },
]


def get_video_number(stem: str):
    """
    Examples:
      video4_00050s
      clean_video_4_...
      video7_r1_...
    """

    match = re.search(
        r"(?:clean_)?video_?(\d+)",
        stem,
        re.IGNORECASE,
    )

    if match:
        return int(match.group(1))

    return None


def get_time_key(stem: str):
    """
    시간 순 정렬용.

    새 데이터:
      ..._f003206
      -> 실제 frame number 사용

    기존 데이터:
      video4_00050s
      -> 50초 사용
    """

    # 새 데이터: frame 번호가 가장 정확함
    match = re.search(r"_f(\d+)", stem)

    if match:
        frame = int(match.group(1))

        # 30fps 기준 time-equivalent 값
        return frame / 30.0

    # 기존 데이터: video4_00050s
    match = re.search(r"_(\d+)s$", stem)

    if match:
        return float(match.group(1))

    # 예외
    numbers = re.findall(r"\d+", stem)

    if numbers:
        return float(numbers[-1])

    return 0.0


def scan_images(root: Path):
    result = {}

    for path in root.rglob("*"):
        if (
            path.is_file()
            and path.suffix.lower() in IMAGE_EXTS
        ):
            stem = path.stem

            if stem in result:
                raise RuntimeError(
                    f"Duplicate image stem in {root}: "
                    f"{stem}"
                )

            result[stem] = path

    return result


def scan_labels(root: Path):
    result = {}

    for path in root.rglob("*.txt"):
        # 빈 label은 제외
        if path.stat().st_size == 0:
            continue

        stem = path.stem

        if stem in result:
            raise RuntimeError(
                f"Duplicate label stem in {root}: "
                f"{stem}"
            )

        result[stem] = path

    return result


def prepare_output():
    if OUTPUT_ROOT.exists():
        print(
            f"Removing existing dataset: "
            f"{OUTPUT_ROOT}"
        )

        shutil.rmtree(OUTPUT_ROOT)

    for split in ["train", "val"]:
        (
            OUTPUT_ROOT
            / "images"
            / split
        ).mkdir(
            parents=True,
            exist_ok=True,
        )

        (
            OUTPUT_ROOT
            / "labels"
            / split
        ).mkdir(
            parents=True,
            exist_ok=True,
        )


def copy_sample(sample, split):
    image = sample["image"]
    label = sample["label"]

    image_dst = (
        OUTPUT_ROOT
        / "images"
        / split
        / image.name
    )

    label_dst = (
        OUTPUT_ROOT
        / "labels"
        / split
        / label.name
    )

    # 서로 다른 source에 같은 파일명이 있으면
    # 실수로 overwrite되는 것을 막음
    if image_dst.exists():
        raise RuntimeError(
            f"Image filename collision: "
            f"{image.name}"
        )

    if label_dst.exists():
        raise RuntimeError(
            f"Label filename collision: "
            f"{label.name}"
        )

    shutil.copy2(
        image,
        image_dst,
    )

    shutil.copy2(
        label,
        label_dst,
    )


def main():
    all_samples = []

    print("Scanning sources...\n")

    # ---------------------------
    # 1. source별 image/label 매칭
    # ---------------------------

    for source in SOURCES:
        name = source["name"]

        image_root = source["image_root"]
        label_root = source["label_root"]

        if not image_root.exists():
            raise RuntimeError(
                f"Image folder not found:\n"
                f"{image_root}"
            )

        if not label_root.exists():
            raise RuntimeError(
                f"Label folder not found:\n"
                f"{label_root}"
            )

        images = scan_images(image_root)
        labels = scan_labels(label_root)

        print(f"[{name}]")
        print(f"images: {len(images)}")
        print(f"labels: {len(labels)}")

        missing_images = []

        matched = 0

        for stem, label_path in labels.items():
            image_path = images.get(stem)

            if image_path is None:
                missing_images.append(stem)
                continue

            video = get_video_number(stem)

            if video is None:
                raise RuntimeError(
                    f"Cannot determine video: "
                    f"{stem}"
                )

            all_samples.append(
                {
                    "stem": stem,
                    "source": name,
                    "video": video,
                    "time": get_time_key(stem),
                    "image": image_path,
                    "label": label_path,
                }
            )

            matched += 1

        print(f"matched: {matched}")

        if missing_images:
            print(
                f"WARNING: "
                f"{len(missing_images)} labels "
                f"without image"
            )

            for stem in missing_images[:10]:
                print("  ", stem)

            raise RuntimeError(
                "Some labels have no matching images."
            )

        print()

    print(
        f"Total usable samples: "
        f"{len(all_samples)}"
    )

    if len(all_samples) != 401:
        print(
            "WARNING: expected 401 samples, "
            f"but found {len(all_samples)}"
        )

    # ---------------------------
    # 2. source + video별 grouping
    #
    # 기존 193장과 새 208장이
    # 둘 다 train/val에 들어가도록 분리
    # ---------------------------

    groups = {}

    for sample in all_samples:
        key = (
            sample["source"],
            sample["video"],
        )

        groups.setdefault(
            key,
            [],
        ).append(sample)

    prepare_output()

    manifest = []

    train_total = 0
    val_total = 0

    print("\nSplit:")

    # ---------------------------
    # 3. 각 source/video에서
    #    시간 순 80/20 split
    # ---------------------------

    for key in sorted(groups):
        source, video = key

        samples = groups[key]

        samples.sort(
            key=lambda x: x["time"]
        )

        total = len(samples)

        # round 사용:
        # 기존 193장 split도
        # 154 / 39 그대로 재현
        split_idx = round(
            total * TRAIN_RATIO
        )

        if total >= 2:
            split_idx = max(
                1,
                min(
                    split_idx,
                    total - 1,
                ),
            )

        train_samples = (
            samples[:split_idx]
        )

        val_samples = (
            samples[split_idx:]
        )

        print(
            f"{source:15s} "
            f"video{video}: "
            f"total={total:3d}, "
            f"train={len(train_samples):3d}, "
            f"val={len(val_samples):3d}"
        )

        for split, split_samples in [
            ("train", train_samples),
            ("val", val_samples),
        ]:
            for sample in split_samples:
                copy_sample(
                    sample,
                    split,
                )

                manifest.append(
                    {
                        "stem": sample["stem"],
                        "source": sample["source"],
                        "video": (
                            f"video"
                            f"{sample['video']}"
                        ),
                        "time": (
                            sample["time"]
                        ),
                        "split": split,
                        "image_source": str(
                            sample["image"]
                        ),
                        "label_source": str(
                            sample["label"]
                        ),
                    }
                )

        train_total += len(
            train_samples
        )

        val_total += len(
            val_samples
        )

    # ---------------------------
    # 4. data.yaml
    # ---------------------------

    yaml_text = f"""path: {OUTPUT_ROOT.resolve().as_posix()}

train: images/train
val: images/val

kpt_shape: [6, 3]

flip_idx: [0, 2, 1, 4, 3, 5]

names:
  0: reo
  1: oz
  2: toy
"""

    (
        OUTPUT_ROOT
        / "data.yaml"
    ).write_text(
        yaml_text,
        encoding="utf-8",
    )

    # ---------------------------
    # 5. manifest.csv
    # ---------------------------

    manifest_path = (
        OUTPUT_ROOT
        / "manifest.csv"
    )

    with manifest_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "stem",
                "source",
                "video",
                "time",
                "split",
                "image_source",
                "label_source",
            ],
        )

        writer.writeheader()
        writer.writerows(manifest)

    # ---------------------------
    # 6. summary
    # ---------------------------

    print()
    print("============================")
    print("Dataset preparation complete")
    print("============================")

    print(
        f"Train: {train_total}"
    )

    print(
        f"Val:   {val_total}"
    )

    print(
        f"Total: "
        f"{train_total + val_total}"
    )

    print()
    print(
        f"Output:\n"
        f"{OUTPUT_ROOT}"
    )

    print()
    print(
        f"data.yaml:\n"
        f"{OUTPUT_ROOT / 'data.yaml'}"
    )

    print()
    print(
        f"manifest.csv:\n"
        f"{manifest_path}"
    )


if __name__ == "__main__":
    main()