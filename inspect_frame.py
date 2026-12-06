from pathlib import Path

import cv2
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent

MODEL_PATH = (
    ROOT
    / "runs"
    / "pose"
    / "cat_pose_reviewed_v1"
    / "weights"
    / "best.pt"
)

VIDEO_PATH = ROOT / "clean_videos" / "clean_video_4.mp4"

KEYPOINT_NAMES = [
    "nose",
    "left_ear",
    "right_ear",
    "left_fr_paw",
    "right_fr_paw",
    "tail_base",
]

# 보고 싶은 프레임 번호
FRAME_NUMBERS = [100, 500, 1000]


def main():
    model = YOLO(MODEL_PATH)

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    for frame_num in FRAME_NUMBERS:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)

        ok, frame = cap.read()

        if not ok:
            print(f"Cannot read frame {frame_num}")
            continue

        result = model.predict(
            frame,
            imgsz=1280,
            conf=0.25,
            device=0,
            verbose=False,
        )[0]

        output = frame.copy()

        print(f"\n========== FRAME {frame_num} ==========")

        for obj_idx in range(len(result.boxes)):
            class_id = int(result.boxes.cls[obj_idx])
            class_name = result.names[class_id]
            box_conf = float(result.boxes.conf[obj_idx])

            print(
                f"\nobject {obj_idx}: "
                f"{class_name}, box_conf={box_conf:.3f}"
            )

            keypoints = result.keypoints.data[obj_idx]

            for kp_idx, kp in enumerate(keypoints):
                x = float(kp[0])
                y = float(kp[1])
                conf = float(kp[2])

                name = KEYPOINT_NAMES[kp_idx]

                print(
                    f"{name:15s} "
                    f"x={x:7.1f}, y={y:7.1f}, "
                    f"conf={conf:.3f}"
                )

                # confidence 낮은 점은 화면에 표시하지 않음
                if conf < 0.25:
                    continue

                px = int(x)
                py = int(y)

                cv2.circle(
                    output,
                    (px, py),
                    6,
                    (0, 255, 0),
                    -1,
                )

                cv2.putText(
                    output,
                    f"{class_name}:{name} {conf:.2f}",
                    (px + 8, py - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

        out_path = ROOT / f"frame_{frame_num}_inspect.jpg"
        cv2.imwrite(str(out_path), output)

        print(f"saved: {out_path}")

    cap.release()


if __name__ == "__main__":
    main()