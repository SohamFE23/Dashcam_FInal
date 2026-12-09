#!/usr/bin/env python3
"""Standalone CSI-only live ANPR test for the Raspberry Pi Dashcam."""
from __future__ import annotations

import os
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

# Package-relative import: run with `python -m number_plate.test_number_plate_csi_camera`
from .number_plate_module import NumberPlateRecognizer


def main() -> int:
    package_dir = Path(__file__).resolve().parent
    project_dir = package_dir.parent
    weights = package_dir / "weights" / "numberplate_best.pt"

    if not weights.is_file():
        print(f"ERROR: number-plate weights not found: {weights}")
        return 2

    # Open CSI camera first, so a missing sensor fails before loading YOLO/EasyOCR.
    try:
        from picamera2 import Picamera2
        camera = Picamera2()
        config = camera.create_preview_configuration(
            main={"size": (640, 480), "format": "RGB888"}
        )
        camera.configure(config)
        camera.start()
        time.sleep(2.0)
    except Exception as exc:
        print(f"ERROR: Raspberry Pi CSI camera is not available: {exc}")
        print("The CSI sensor must appear in `rpicam-hello --list-cameras` first.")
        print("Power off the Pi before reseating the ribbon cable.")
        return 3

    recognizer = None
    display_enabled = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    frame_count = 0
    last_frame = None
    start = time.monotonic()
    stats_start = start
    stats_frames = 0

    try:
        print("Initialising YOLO and EasyOCR on CPU...")
        recognizer = NumberPlateRecognizer(
            model_path=weights,
            confidence=0.15,
            imgsz=640,
            frame_interval=15,
            use_tiling=False,
            max_plates_per_frame=2,
            device="cpu",
        )
        print("YOLO classes:", getattr(recognizer.model, "names", "unknown"))
        print("CSI camera running. Aim at a stationary vehicle with a clearly visible plate.")
        print("Press Q to quit; S to save a frame; Ctrl+C also stops the test.")

        while time.monotonic() - start < 120:
            # Picamera2 RGB888 output is BGR-ordered for the OpenCV pipeline.
            frame = camera.capture_array()
            if frame is None or frame.size == 0:
                print("WARNING: CSI camera returned an empty frame")
                continue

            frame_count += 1
            stats_frames += 1
            events = recognizer.process_frame(frame, frame_count)
            recognizer.draw(frame, recognizer.last_results)
            cv2.putText(
                frame,
                f"CSI ANPR | frame {frame_count} | OCR cycle "
                f"{recognizer.last_inference_seconds * 1000:.0f} ms",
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
                    f"votes={plate.get('votes', 0)} | box={plate['bbox']}"
                )

            if display_enabled:
                try:
                    cv2.imshow("Dashcam - CSI Number Plate Test", frame)
                    key = cv2.waitKey(1) & 0xFF
                except cv2.error as exc:
                    print(f"OpenCV display unavailable; continuing headless: {exc}")
                    display_enabled = False
                    key = 255
                if key in (ord("q"), ord("Q")):
                    break
                if key in (ord("s"), ord("S")):
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    output = project_dir / f"number_plate_csi_{stamp}.jpg"
                    cv2.imwrite(str(output), frame)
                    print("Saved:", output)

            now = time.monotonic()
            if now - stats_start >= 5.0:
                elapsed = now - stats_start
                print(
                    f"Camera: {stats_frames / elapsed:.1f} FPS | "
                    f"last YOLO+OCR cycle: {recognizer.last_inference_seconds * 1000:.0f} ms"
                )
                stats_start = now
                stats_frames = 0

    except KeyboardInterrupt:
        print("Stopped by Ctrl+C")
    finally:
        camera.stop()
        if display_enabled:
            cv2.destroyAllWindows()

    if last_frame is not None:
        output = project_dir / "number_plate_csi_live_last.jpg"
        cv2.imwrite(str(output), last_frame)
        print("Saved final annotated frame:", output)

    if recognizer is not None:
        print("Frames captured:", frame_count)
        print("Recent plate readings:", recognizer.get_recent_plates())
    print("CSI-only number-plate test finished.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
