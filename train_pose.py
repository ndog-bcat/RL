from pathlib import Path
import argparse
from ultralytics import YOLO


def main():
    ROOT = Path(__file__).resolve().parent

    parser = argparse.ArgumentParser(description="Train a YOLO pose dataset")
    parser.add_argument("--dataset", choices=("cat_pose_v2", "cat_pose_huge"), default="cat_pose_v2")
    parser.add_argument("--weights", default="yolo11n-pose.pt")
    args = parser.parse_args()
    data = ROOT / "datasets" / args.dataset / "data.yaml"
    if not data.is_file():
        parser.error(f"Dataset not prepared: {data}")
    if (ROOT / "runs" / "pose" / args.dataset).exists():
        parser.error(f"Run already exists: {args.dataset}. Preserve or rename that run before training.")
    model = YOLO(args.weights)

    model.train(
        data=str(data),
        epochs=100,
        imgsz=1280,
        batch=-1,
        device=0,
        project=str(ROOT / "runs" / "pose"),
        name=args.dataset,
        workers=8,
    )


if __name__ == "__main__":
    main()
