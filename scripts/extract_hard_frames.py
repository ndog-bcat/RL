from pathlib import Path
import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]

VIDEO_DIR = ROOT / "clean_videos"
OUTPUT_DIR = ROOT / "img_dataset" / "hard_examples"

# (start_sec, end_sec, number_of_images)
RANGES = {
    "clean_video_4.mp4": [
        (0, 20, 6),
        (39, 42, 3),
        (1 * 60 + 45, 1 * 60 + 57, 12),
        (2 * 60 + 33, 2 * 60 + 42, 9),
        (2 * 60 + 55, 3 * 60 + 0, 3),
        (3 * 60 + 12, 3 * 60 + 26, 5),
        (3 * 60 + 54, 3 * 60 + 58, 5),
    ],

    "clean_video_5.mp4": [
        (2 * 60 + 12, 2 * 60 + 22, 10),
        (3 * 60 + 53, 3 * 60 + 57, 5),
        (4 * 60 + 25, 4 * 60 + 29, 3),
        (4 * 60 + 35, 4 * 60 + 39, 4),
        (4 * 60 + 43, 4 * 60 + 47, 5),
    ],

    "clean_video_6.mp4": [
        (45, 50, 3),
        (50, 1 * 60 + 5, 15),
        (1 * 60 + 7, 1 * 60 + 26, 19),
    ],

    "clean_video_7.mp4": [
        (24, 32, 9),
        (40, 47, 4),
        (1 * 60 + 25, 1 * 60 + 28, 3),
        (2 * 60 + 9, 2 * 60 + 12, 3),
        (2 * 60 + 19, 2 * 60 + 20, 2),
    ],

    "clean_video_8.mp4": [
        (29, 34, 6),
    ],
}


def format_time(seconds: float) -> str:
    minutes = int(seconds // 60)
    secs = seconds % 60
    return f"{minutes:02d}m{secs:05.2f}s".replace(".", "_")


def extract_range(
    cap,
    video_stem: str,
    fps: float,
    start_sec: float,
    end_sec: float,
    count: int,
):
    # 양 끝 바로 경계보다는 구간 내부에 균등 배치
    if count == 1:
        times = [(start_sec + end_sec) / 2]
    else:
        times = np.linspace(
            start_sec,
            end_sec,
            count + 2,
        )[1:-1]

    saved = 0

    for t in times:
        frame_num = round(t * fps)

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ok, frame = cap.read()

        if not ok:
            print(
                f"[WARNING] failed: "
                f"{video_stem}, t={t:.2f}s, frame={frame_num}"
            )
            continue

        filename = (
            f"{video_stem}"
            f"_{format_time(t)}"
            f"_f{frame_num:06d}.jpg"
        )

        output_path = OUTPUT_DIR / filename

        cv2.imwrite(
            str(output_path),
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, 95],
        )

        saved += 1

    return saved


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    total_requested = 0
    total_saved = 0

    for video_name, ranges in RANGES.items():
        video_path = VIDEO_DIR / video_name

        if not video_path.exists():
            print(f"[ERROR] Video not found: {video_path}")
            continue

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            print(f"[ERROR] Cannot open: {video_path}")
            continue

        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frame_count / fps

        video_stem = Path(video_name).stem

        print()
        print(f"===== {video_name} =====")
        print(f"fps={fps:.2f}")
        print(f"frames={frame_count}")
        print(f"duration={duration:.2f}s")

        video_requested = 0
        video_saved = 0

        for start_sec, end_sec, count in ranges:
            if start_sec >= duration:
                print(
                    f"[WARNING] range starts after video end: "
                    f"{start_sec:.2f}s"
                )
                continue

            # 혹시 영상 끝을 조금 넘어가면 자동 제한
            actual_end = min(end_sec, duration - 0.01)

            print(
                f"{start_sec:7.2f}s ~ "
                f"{actual_end:7.2f}s : "
                f"{count} images"
            )

            saved = extract_range(
                cap,
                video_stem,
                fps,
                start_sec,
                actual_end,
                count,
            )

            video_requested += count
            video_saved += saved

        cap.release()

        print(
            f"{video_name}: "
            f"requested={video_requested}, "
            f"saved={video_saved}"
        )

        total_requested += video_requested
        total_saved += video_saved

    print()
    print("============================")
    print(f"Requested total: {total_requested}")
    print(f"Saved total:     {total_saved}")
    print(f"Output: {OUTPUT_DIR}")
    print("============================")


if __name__ == "__main__":
    main()