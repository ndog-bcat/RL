from pathlib import Path
import argparse
from ultralytics import YOLO


def main():
    ROOT = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Save pose predictions from cat_pose_huge")
    parser.add_argument("--videos", type=int, nargs="+", choices=range(4, 10), default=list(range(4, 10)))
    args = parser.parse_args()

    model = YOLO(
        ROOT / "runs" / "pose" / "cat_pose_huge" / "weights" / "best.pt"
    )

    videos = [f"clean_video_{number}.mp4" for number in args.videos]

    for video in videos:
        results = model.predict(
            source=ROOT / "clean_videos" / video,
            imgsz=1280,
            conf=0.25,
            device=0,
            save=True,
            stream=True,
            project=ROOT / "runs" / "predict",
            name=f"cat_pose_huge_{Path(video).stem}",
        )

        # stream=True면 반드시 순회해야 실제 추론이 진행됨
        for _ in results:
            pass


if __name__ == "__main__":
    main()
