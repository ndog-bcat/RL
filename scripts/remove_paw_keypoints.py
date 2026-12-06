from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]

SRC = ROOT / "datasets" / "cat_pose"
DST = ROOT / "datasets" / "cat_pose_4kpt"

KEEP_KPTS = [0, 1, 2, 5]


def convert_label(src_path: Path, dst_path: Path):
    new_lines = []

    for line in src_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue

        parts = line.split()

        # YOLO pose:
        # class x y w h  kpt1_x kpt1_y v  ... kpt6_x kpt6_y v
        base = parts[:5]
        kp_values = parts[5:]

        if len(kp_values) != 6 * 3:
            raise ValueError(
                f"{src_path}: expected 18 keypoint values, got {len(kp_values)}"
            )

        keypoints = [
            kp_values[i:i + 3]
            for i in range(0, len(kp_values), 3)
        ]

        new_keypoints = [keypoints[i] for i in KEEP_KPTS]

        new_parts = base
        for kp in new_keypoints:
            new_parts.extend(kp)

        new_lines.append(" ".join(new_parts))

    dst_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def main():
    if DST.exists():
        shutil.rmtree(DST)

    # 이미지 복사
    shutil.copytree(SRC / "images", DST / "images")

    # 라벨 변환
    for split in ["train", "val"]:
        src_dir = SRC / "labels" / split
        dst_dir = DST / "labels" / split
        dst_dir.mkdir(parents=True, exist_ok=True)

        for src_label in src_dir.glob("*.txt"):
            convert_label(src_label, dst_dir / src_label.name)

    # 새 data.yaml
    yaml_text = f"""path: {DST.as_posix()}

train: images/train
val: images/val

kpt_shape: [4, 3]
flip_idx: [0, 2, 1, 3]

names:
  0: reo
  1: oz
  2: toy
"""

    (DST / "data.yaml").write_text(yaml_text, encoding="utf-8")

    print("Done.")
    print(f"New dataset: {DST}")
    print("Keypoints:")
    print("0 nose")
    print("1 left_ear")
    print("2 right_ear")
    print("3 tail_base")


if __name__ == "__main__":
    main()