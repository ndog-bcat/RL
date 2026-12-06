from pathlib import Path
from ultralytics import YOLO


def main():
    ROOT = Path(__file__).resolve().parent

    model = YOLO(
        ROOT / "runs" / "pose" / "cat_pose_4kpt_v1" / "weights" / "best.pt"
    )

    metrics = model.val(
        data=ROOT / "datasets" / "cat_pose_4kpt" / "data.yaml",
        imgsz=1280,
        device=0,
        plots=True,
    )

    print("\n===== BOX =====")
    print("mAP50-95 :", metrics.box.map)
    print("mAP50    :", metrics.box.map50)
    print("mAP75    :", metrics.box.map75)
    print("per class:", metrics.box.maps)

    print("\n===== POSE =====")
    print("mAP50-95 :", metrics.pose.map)
    print("mAP50    :", metrics.pose.map50)
    print("mAP75    :", metrics.pose.map75)
    print("per class:", metrics.pose.maps)


if __name__ == "__main__":
    main()