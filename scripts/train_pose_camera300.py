"""Fine-tune on old and new camera data; run only when explicitly launched."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch', type=int, default=-1)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    data = ROOT / 'datasets/cat_pose_camera300/data.yaml'
    weights = ROOT / 'runs/pose/cat_pose_huge/weights/best.pt'
    name = 'cat_pose_camera300_ft'
    if not data.is_file() or not weights.is_file():
        parser.error('Prepared dataset or base weights are missing')
    if (ROOT/'runs/pose'/name).exists():
        parser.error('Training run already exists; preserve it before starting another run')
    from ultralytics import YOLO
    model = YOLO(str(weights))
    model.train(data=str(data), epochs=args.epochs, imgsz=1280,
                batch=args.batch, device=0, workers=args.workers,
                project=str(ROOT/'runs/pose'), name=name, exist_ok=False,
                resume=False, optimizer='AdamW', lr0=0.0001,
                patience=15, close_mosaic=10)


if __name__ == '__main__':
    main()
