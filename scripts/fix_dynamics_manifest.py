from pathlib import Path
import csv
import json
import cv2

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "datasets/auto_review/new_camera100"

VIDEO = (
    ROOT / "datasets/dynamics/raw"
    / "20261205_211928_594808/raw.avi"
)

MANIFEST = INPUT / "manifest.csv"


def main():
    # 실제 영상 FPS 확인
    cap = cv2.VideoCapture(str(VIDEO))

    if not cap.isOpened():
        raise RuntimeError("Cannot open video")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    cap.release()

    if fps <= 0:
        raise RuntimeError("Invalid FPS")

    # 기존 manifest 읽기
    with MANIFEST.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        old_rows = list(csv.DictReader(f))

    rows = []

    for row in old_rows:
        filename = row["filename"]
        frame = int(row["frame"])

        image_path = INPUT / "images/train" / filename

        if not image_path.is_file():
            raise RuntimeError(f"Missing: {image_path}")

        rows.append({
            "image": f"images/train/{filename}",
            "video": "dynamics_20261205_211928_594808",
            "source": str(VIDEO),
            "frame": frame,
            "timestamp_seconds": frame / fps,
            "fps": fps,
            "width": int(row["width"]),
            "height": int(row["height"]),
            "known_hard_range": False,
        })

    # 실제 이미지 목록과 비교
    actual = {
        p.name
        for p in (INPUT / "images/train").glob("*.jpg")
    }

    expected = {
        Path(row["image"]).name
        for row in rows
    }

    if actual != expected or len(expected) != len(rows):
        raise RuntimeError("Image/manifest mismatch")

    # 기존 manifest 백업
    backup = INPUT / "manifest_original.csv"

    if backup.exists():
        raise RuntimeError("Backup already exists")

    MANIFEST.rename(backup)

    # 기존 파이프라인 형식으로 저장
    with MANIFEST.open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image",
                "video",
                "source",
                "frame",
                "timestamp_seconds",
                "fps",
                "width",
                "height",
                "known_hard_range",
            ],
        )

        writer.writeheader()
        writer.writerows(rows)

    # auto_annotate.py에서 요구하는 extraction.json
    extraction = {
        "settings": {
            "count": len(rows),
            "output": str(INPUT),
            "source": str(VIDEO),
            "plan_only": False,
        },
        "videos": {
            "dynamics_20261205_211928_594808": {
                "fps": fps,
                "total_frames": total_frames,
                "requested": len(rows),
            }
        },
        "saved": len(rows),
        "selection": "Uniform temporal sampling",
    }

    (INPUT / "extraction.json").write_text(
        json.dumps(extraction, indent=2),
        encoding="utf-8",
    )

    print(f"Images: {len(rows)}")
    print(f"FPS: {fps}")
    print("manifest.csv fixed")
    print("extraction.json created")
    print("Ready for auto annotation")


if __name__ == "__main__":
    main()