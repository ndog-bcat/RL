from pathlib import Path
import csv
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

VIDEO_PATH = (
    ROOT / "datasets/dynamics/raw"
    / "20261205_211928_594808/raw.avi"
)

OUTPUT_ROOT = ROOT / "datasets/auto_review/new_camera100"
IMAGE_DIR = OUTPUT_ROOT / "images/train"

COUNT = 300


def main():
    if OUTPUT_ROOT.exists():
        raise RuntimeError(f"Already exists: {OUTPUT_ROOT}")

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open: {VIDEO_PATH}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0 or total < COUNT:
        cap.release()
        raise RuntimeError("Invalid FPS or insufficient frames")

    IMAGE_DIR.mkdir(parents=True)

    frame_indices = np.linspace(
        0, total - 1, COUNT, dtype=int
    )

    print(f"FPS: {fps}")
    print(f"Total frames: {total}")
    print(f"Duration: {total / fps:.2f}s")

    rows = []

    for i, frame_idx in enumerate(frame_indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))

        ok, frame = cap.read()

        if not ok:
            print(f"Failed: frame {frame_idx}")
            continue

        filename = (
            f"dynamics_20261205"
            f"_f{frame_idx:08d}.jpg"
        )

        path = IMAGE_DIR / filename

        saved = cv2.imwrite(
            str(path),
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, 95]
        )

        if not saved:
            raise RuntimeError(f"Cannot save: {path}")

        h, w = frame.shape[:2]

        rows.append({
            "filename": filename,
            "video": str(VIDEO_PATH),
            "frame": int(frame_idx),
            "time_sec": frame_idx / fps,
            "width": w,
            "height": h,
        })

        print(f"{i + 1}/{COUNT}: {filename}")

    cap.release()

    with (OUTPUT_ROOT / "manifest.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "filename", "video", "frame",
                "time_sec", "width", "height"
            ]
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {len(rows)} images")
    print(f"Output: {IMAGE_DIR}")


if __name__ == "__main__":
    main()