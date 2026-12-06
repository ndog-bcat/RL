from pathlib import Path

import cv2
from ultralytics import YOLO


# 고양이 keypoint 순서
CAT_KEYPOINT_NAMES = [
    "nose",
    "left_ear",
    "right_ear",
    "left_fr_paw",
    "right_fr_paw",
    "tail_base",
]

# keypoint별 사용 threshold
KPT_THRESHOLDS = {
    "nose": 0.65,
    "left_ear": 0.60,
    "right_ear": 0.60,
    "left_fr_paw": 0.60,
    "right_fr_paw": 0.60,
    "tail_base": 0.60,
}


def main():
    ROOT = Path(__file__).resolve().parent

    model = YOLO(
        ROOT / "runs" / "pose" / "cat_pose_reviewed_v1" / "weights" / "best.pt"
    )

    videos = [
        "clean_video_4.mp4",
        "clean_video_5.mp4",
        "clean_video_6.mp4",
        "clean_video_7.mp4",
        "clean_video_8.mp4",
        # "clean_video_9.mp4",
    ]

    output_root = ROOT / "runs" / "predict_filtered"
    output_root.mkdir(parents=True, exist_ok=True)

    for video in videos:
        video_path = ROOT / "clean_videos" / video

        # 원본 FPS 확인
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()

        results = model.predict(
            source=video_path,
            imgsz=1280,
            conf=0.25,       # 객체 detection threshold
            device=0,
            stream=True,
            verbose=False,
        )

        output_path = output_root / f"{Path(video).stem}_filtered.mp4"

        writer = None

        for frame_idx, result in enumerate(results):
            # 원본 프레임
            frame = result.orig_img.copy()

            if writer is None:
                h, w = frame.shape[:2]

                writer = cv2.VideoWriter(
                    str(output_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    (w, h),
                )

            # 객체별 처리
            for obj_idx in range(len(result.boxes)):
                class_id = int(result.boxes.cls[obj_idx])
                class_name = result.names[class_id]
                box_conf = float(result.boxes.conf[obj_idx])

                # bbox
                x1, y1, x2, y2 = map(
                    int,
                    result.boxes.xyxy[obj_idx].tolist()
                )

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (255, 255, 255),
                    2,
                )

                cv2.putText(
                    frame,
                    f"{class_name} {box_conf:.2f}",
                    (x1, max(25, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

                keypoints = result.keypoints.data[obj_idx]

                # -------------------------
                # reo / oz
                # -------------------------
                if class_name in ("reo", "oz"):

                    for kp_idx, kp in enumerate(keypoints):
                        if kp_idx >= len(CAT_KEYPOINT_NAMES):
                            continue

                        name = CAT_KEYPOINT_NAMES[kp_idx]

                        x = float(kp[0])
                        y = float(kp[1])
                        kp_conf = float(kp[2])

                        threshold = KPT_THRESHOLDS[name]

                        # 핵심:
                        # confidence 낮으면 아예 사용/표시 안 함
                        if kp_conf < threshold:
                            continue

                        px = int(x)
                        py = int(y)

                        cv2.circle(
                            frame,
                            (px, py),
                            6,
                            (0, 255, 0),
                            -1,
                        )

                        cv2.putText(
                            frame,
                            f"{name} {kp_conf:.2f}",
                            (px + 8, py - 8),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (0, 255, 0),
                            1,
                            cv2.LINE_AA,
                        )

                # -------------------------
                # toy
                # -------------------------
                elif class_name == "toy":
                    # toy는 일단 confidence 높은 점만 표시
                    # 이름은 잘못 붙이지 않고 번호만 표시
                    for kp_idx, kp in enumerate(keypoints):
                        x = float(kp[0])
                        y = float(kp[1])
                        kp_conf = float(kp[2])

                        if kp_conf < 0.60:
                            continue

                        px = int(x)
                        py = int(y)

                        cv2.circle(
                            frame,
                            (px, py),
                            6,
                            (0, 255, 255),
                            -1,
                        )

                        cv2.putText(
                            frame,
                            f"toy_kpt{kp_idx} {kp_conf:.2f}",
                            (px + 8, py - 8),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (0, 255, 255),
                            1,
                            cv2.LINE_AA,
                        )

            writer.write(frame)

            if frame_idx % 300 == 0:
                print(f"{video}: frame {frame_idx}")

        if writer is not None:
            writer.release()

        print(f"saved: {output_path}")


if __name__ == "__main__":
    main()