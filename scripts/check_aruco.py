"""Live camera / printed ArUco check. No calibration or physical size needed."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np


def detectors(dictionary):
    # The 1000-code dictionaries also contain the smaller 50/100/250 sets.
    names = ([f"DICT_{n}X{n}_1000" for n in range(4, 8)]
             + ["DICT_ARUCO_ORIGINAL", "DICT_ARUCO_MIP_36h12"])
    if dictionary != "auto":
        names = [dictionary]
    result = []
    for name in names:
        if not hasattr(cv2.aruco, name):
            if dictionary != "auto":
                raise ValueError(f"Unknown dictionary: {name}")
            continue
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        # Try additional local threshold scales for small printed markers under uneven light.
        params.adaptiveThreshWinSizeMax = 63
        params.adaptiveThreshWinSizeStep = 10
        result.append((name, cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name)), params)))
    return result


def detect(frame, candidates):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    found = []
    for name, detector in candidates:
        corners, ids, _ = detector.detectMarkers(gray)
        if ids is None:
            continue
        cv2.aruco.drawDetectedMarkers(frame, corners, ids)
        for points, marker_id in zip(corners, ids.flatten()):
            points = points.reshape(4, 2)
            center = points.mean(axis=0)
            side = np.linalg.norm(points - np.roll(points, -1, axis=0), axis=1).mean()
            label = f"{name.replace('DICT_', '')} ID={marker_id} {side:.0f}px"
            x, y = points.min(axis=0).astype(int)
            cv2.putText(frame, label, (max(0, x), max(65, y - 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 255, 0), 2)
            found.append({"dictionary": name, "id": int(marker_id),
                          "center_px": center.tolist(), "side_px": float(side)})
    return found


def open_camera(index, width, height, backend_name="auto"):
    indices = [index] if index is not None else range(5)
    for camera in indices:
        backends = {"auto": (cv2.CAP_DSHOW, cv2.CAP_MSMF),
                    "dshow": (cv2.CAP_DSHOW,), "msmf": (cv2.CAP_MSMF,)}[backend_name]
        for backend in backends:
            print(f"Trying camera {camera}, backend {backend}", flush=True)
            cap = cv2.VideoCapture(camera, backend)
            if not cap.isOpened():
                cap.release()
                continue
            # Virtual cameras may deliver black frames after unsupported resolution changes.
            if width and height:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            for _ in range(5):
                ok, frame = cap.read()
                if ok and frame is not None and frame.max() > 5:
                    print(f"Camera {camera}: {frame.shape[1]}x{frame.shape[0]}", flush=True)
                    return cap, frame
            print(f"Camera {camera}: no usable image (empty or black)", flush=True)
            cap.release()
    raise RuntimeError("No readable camera. Connect USB camera, close other camera apps, "
                       "and allow desktop camera access in Windows Settings.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, help="Camera index; default: try 0..4")
    parser.add_argument("--dictionary", default="auto")
    parser.add_argument("--width", type=int, default=0, help="0: use camera native resolution")
    parser.add_argument("--height", type=int, default=0)
    parser.add_argument("--backend", choices=["auto", "dshow", "msmf"], default="auto")
    parser.add_argument("--seconds", type=float, default=0, help="0: run until Q / Esc")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--image", type=Path, help="Check a still image instead of camera")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "runs/aruco")
    args = parser.parse_args()
    candidates = detectors(args.dictionary)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.image:
        frame = cv2.imread(str(args.image))
        if frame is None:
            raise RuntimeError(f"Cannot read {args.image}")
        print(json.dumps(detect(frame, candidates)), flush=True)
        cv2.imwrite(str(args.output / "image_result.jpg"), frame)
        return
    cap, frame = open_camera(args.camera, args.width, args.height, args.backend)
    title = "ArUco camera check - Q/Esc: quit | S: snapshot"
    started = time.monotonic()
    last_save = 0.0
    previous = None
    seen = set()
    frames = 0
    try:
        if not args.headless:
            cv2.namedWindow(title, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(title, 1280, 720)
        while True:
            found = detect(frame, candidates)
            frames += 1
            signature = tuple(sorted((x["dictionary"], x["id"]) for x in found))
            seen.update(signature)
            if signature != previous:
                print("Detected: " + str(signature or "none"), flush=True)
                previous = signature
            now = time.monotonic()
            cv2.putText(frame, f"Markers: {len(found)} | FPS: {frames / max(now-started, .01):.1f}",
                        (15, 27), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 255, 0), 2)
            cv2.putText(frame, "5cm / 6cm: detection only (no distance estimate)",
                        (15, 54), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 220, 255), 1)
            if now - last_save >= 1:
                cv2.imwrite(str(args.output / "latest.jpg"), frame)
                (args.output / "status.json").write_text(json.dumps({
                    "frames": frames, "elapsed_seconds": now-started,
                    "resolution": [frame.shape[1], frame.shape[0]],
                    "dictionary": args.dictionary, "detections": found,
                    "seen": sorted(seen)}, indent=2), encoding="utf-8")
                last_save = now
            if not args.headless:
                cv2.imshow(title, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == ord("s"):
                    path = args.output / f"snapshot_{time.time_ns()}.jpg"
                    cv2.imwrite(str(path), frame)
                    print(f"Saved: {path}", flush=True)
            if args.seconds and now-started >= args.seconds:
                break
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError("Camera stopped returning frames")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
