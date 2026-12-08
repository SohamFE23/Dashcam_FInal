#!/usr/bin/env python3
"""Standalone live ANPR test using CSI Picamera2 or a USB UVC camera.

Run from the Dashcam project root:
    ./venv/bin/python -m number_plate.test_number_plate_live_camera

Default mode tries CSI first, then falls back to the known USB camera at
/dev/video1. Both backends deliver OpenCV BGR frames to NumberPlateRecognizer.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
from .number_plate_module import NumberPlateRecognizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Live number-plate detection + EasyOCR camera test"
    )
    parser.add_argument(
        "--camera", choices=("auto", "csi", "usb"), default="auto",
        help="auto tries CSI then USB; csi forces Picamera2; usb forces UVC",
    )
    parser.add_argument(
        "--device", default="/dev/video1",
        help="USB webcam device (default: /dev/video1)",
    )
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--interval", type=int, default=15)
    parser.add_argument("--seconds", type=int, default=120)
    parser.add_argument("--headless", action="store_true")
    return parser.parse_args()


def open_csi(width: int, height: int):
    from picamera2 import Picamera2

    camera = Picamera2()
    config = camera.create_preview_configuration(
        main={"size": (width, height), "format": "RGB888"}
    )
    camera.configure(config)
    camera.start()
    time.sleep(2.0)
    print("Camera backend: CSI / Picamera2")
    return camera


def open_usb(device: str, width: int, height: int):
    # Prefer the explicit V4L2 path, which avoids OpenCV camera-index ambiguity.
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open USB camera {device}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    # Some UVC devices need a moment after opening before returning frames.
    time.sleep(1.0)
    ok, frame = cap.read()
    if not ok or frame is None or frame.size == 0:
        cap.release()
        raise RuntimeError(f"USB camera {device} opened but returned no frames")

    h, w = frame.shape[:2]
    print(f"Camera backend: USB UVC ({device}), actual frame {w}x{h}")
    return cap


def main() -> int:
    args = parse_args()
    package_dir = Path(__file__).resolve().parent
    weights = package_dir / "weights" / "numberplate_best.pt"
    if not weights.is_file():
        print(f"ERROR: number-plate weights not found: {weights}")
        return 2

    print("Initialising YOLO and EasyOCR on CPU...")
    recognizer = NumberPlateRecognizer(
        model_path=weights,
        confidence=0.15,
        imgsz=args.imgsz,
        frame_interval=args.interval,
        use_tiling=False,
        max_plates_per_frame=2,
        device="cpu",
    )
    print("YOLO classes:", getattr(recognizer.model, "names", "unknown"))

    camera = None
    cap = None
    backend = None

    if args.camera in ("auto", "csi"):
        try:
            print("Trying CSI camera through Picamera2...")
            camera = open_csi(args.width, args.height)
            backend = "csi"
        except Exception as exc:
            if args.camera == "csi":
                print(f"ERROR: CSI camera unavailable: {exc}")
                print("Note: Picamera2 detects CSI cameras, not USB webcams.")
                return 3
            print(f"CSI camera unavailable ({exc}); trying USB webcam instead.")

    if backend is None and args.camera in ("auto", "usb"):
        try:
            cap = open_usb(args.device, args.width, args.height)
            backend = "usb"
        except Exception as exc:
            print(f"ERROR: USB camera unavailable: {exc}")
            print("Try --device /dev/video2 if your webcam's capture node differs.")
            return 4

    display_enabled = (
        not args.headless
        and bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    )
    print(f"Live ANPR test running for up to {args.seconds}s.")
    print("Aim the camera at a stationary vehicle with a clear visible plate.")
    if display_enabled:
        print("Press Q to quit, S to save a frame.")
    else:
        print("Running headless; test will stop automatically.")

    frame_count = 0
    start_time = time.monotonic()
    stats_start = start_time
    stats_frames = 0
    last_frame = None

    try:
        while time.monotonic() - start_time < args.seconds:
            if backend == "csi":
                # Picamera2 RGB888 output is BGR-ordered for this OpenCV pipeline.
                frame = camera.capture_array()
            else:
                ok, frame = cap.read()
                if not ok:
                    print("WARNING: USB webcam failed to return a frame")
                    time.sleep(0.05)
                    continue

            if frame is None or frame.size == 0:
                print("WARNING: camera returned an empty frame")
                continue

            frame_count += 1
            stats_frames += 1
            events = recognizer.process_frame(frame, frame_count)
            recognizer.draw(frame, recognizer.last_results)
            cv2.putText(
                frame,
                f"ANPR {backend.upper()} | frame {frame_count} | "
                f"infer {recognizer.last_inference_seconds * 1000:.0f} ms",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 0), 2, cv2.LINE_AA,
            )
            last_frame = frame.copy()

            for plate in events:
                print(
                    f"Plate: {plate.get('text') or '<unreadable>'} | "
                    f"det={plate['detection_confidence']:.2f} | "
                    f"ocr={plate['ocr_confidence']:.2f} | "
                    f"stable={plate.get('stable', False)} | "
                    f"votes={plate.get('votes', 0)} | "
                    f"box={plate['bbox']}"
                )

            if display_enabled:
                try:
                    cv2.imshow("Dashcam - Number Plate Live Test", frame)
                    key = cv2.waitKey(1) & 0xFF
                except cv2.error as exc:
                    print(f"OpenCV display unavailable, continuing headless: {exc}")
                    display_enabled = False
                    key = 255
                if key in (ord("q"), ord("Q")):
                    break
                if key in (ord("s"), ord("S")):
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    out = package_dir.parent / f"number_plate_live_{stamp}.jpg"
                    cv2.imwrite(str(out), frame)
                    print("Saved:", out)

            now = time.monotonic()
            if now - stats_start >= 5.0:
                elapsed = now - stats_start
                print(
                    f"Camera: {stats_frames / elapsed:.1f} FPS | "
                    f"last plate-inference cycle: "
                    f"{recognizer.last_inference_seconds * 1000:.0f} ms"
                )
                stats_start = now
                stats_frames = 0

    except KeyboardInterrupt:
        print("Stopped by Ctrl+C")
    finally:
        if camera is not None:
            camera.stop()
        if cap is not None:
            cap.release()
        if display_enabled:
            cv2.destroyAllWindows()

    if last_frame is not None:
        out = package_dir.parent / "number_plate_live_last.jpg"
        cv2.imwrite(str(out), last_frame)
        print("Saved final annotated frame:", out)

    print("Camera backend used:", backend)
    print("Frames captured:", frame_count)
    print("Plate inference interval:", args.interval)
    print("Latest plate summaries:", recognizer.get_recent_plates())
    print("Standalone live camera test finished.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
