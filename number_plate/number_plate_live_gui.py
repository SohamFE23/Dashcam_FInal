#!/usr/bin/env python3
"""Lightweight live number-plate GUI for the Raspberry Pi Dashcam.

Run from the Dashcam project root:
    QT_QPA_PLATFORM=xcb ./venv/bin/python -m number_plate.number_plate_live_gui --camera csi

The camera preview stays in the main thread. YOLO/EasyOCR run in one worker
thread on selected frames, so a slow inference cycle does not freeze the GUI.
"""
from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
import os
from pathlib import Path
import re
import sys
import time

import cv2

from .number_plate_module import (
    NumberPlateRecognizer,
    PLATE_CHARSET,
    correct_against_template,
)


class LightweightNumberPlateRecognizer(NumberPlateRecognizer):
    """Use one small grayscale OCR crop, with a time gap between OCR reads."""

    def __init__(self, *args, ocr_interval_seconds: float = 2.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.ocr_interval_seconds = max(0.0, float(ocr_interval_seconds))
        self._last_ocr_time = 0.0

    def _read_plate(self, crop):
        now = time.monotonic()
        if now - self._last_ocr_time < self.ocr_interval_seconds:
            return None, 0.0, [], False, []

        if crop is None or crop.size == 0:
            return None, 0.0, [], False, []

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape[:2]
        if height < 1 or width < 1:
            return None, 0.0, [], False, []

        # Upscale small plate crops, but cap the scale to limit CPU work.
        scale = max(1, min(4, 160 // height))
        if scale > 1:
            gray = cv2.resize(
                gray,
                (width * scale, height * scale),
                interpolation=cv2.INTER_CUBIC,
            )

        # Only one OCR call: no thresholded or sharpened duplicate crops.
        self._last_ocr_time = now
        raw_reads = self.reader.readtext(
            gray,
            allowlist=PLATE_CHARSET,
            detail=1,
            paragraph=False,
        )

        candidates = []
        for _box, raw_text, confidence in raw_reads:
            cleaned = re.sub(r"[^A-Z0-9]", "", raw_text.upper())
            if cleaned:
                candidates.append((cleaned, float(confidence), "gray"))

        if not candidates:
            return None, 0.0, [], False, []

        corrected_candidates = []
        for text, confidence, _variant in candidates:
            corrected, cost, unresolved = correct_against_template(text)
            if corrected:
                corrected_candidates.append(
                    (corrected, confidence, cost, unresolved)
                )

        if corrected_candidates:
            text, confidence, _cost, unresolved = min(
                corrected_candidates,
                key=lambda item: (item[2], -item[1]),
            )
            return text, confidence, unresolved, True, candidates

        text, confidence, _variant = max(
            candidates, key=lambda item: item[1]
        )
        return text, confidence, [], False, candidates


def parse_args():
    parser = argparse.ArgumentParser(
        description="Low-load live number-plate detection GUI"
    )
    parser.add_argument("--camera", choices=("csi", "usb"), default="csi")
    parser.add_argument("--device", default="/dev/video0")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument(
        "--interval", type=int, default=15,
        help="Run YOLO once every N captured frames (default: 15)",
    )
    parser.add_argument(
        "--ocr-seconds", type=float, default=2.0,
        help="Minimum seconds between OCR reads (default: 2.0)",
    )
    parser.add_argument(
        "--seconds", type=int, default=0,
        help="Stop after this many seconds; 0 means run until Q/Ctrl+C",
    )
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
    time.sleep(1.0)
    print("Camera backend: CSI / Picamera2")
    return camera


def open_usb(device: str, width: int, height: int):
    camera = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(f"Could not open USB camera: {device}")
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    print(f"Camera backend: USB ({device})")
    return camera


def run_inference(recognizer, frame):
    results = recognizer.process_frame(frame)
    elapsed_ms = recognizer.last_inference_seconds * 1000.0
    return results, elapsed_ms


def main() -> int:
    args = parse_args()
    if args.interval < 1:
        print("ERROR: --interval must be at least 1")
        return 2

    package_dir = Path(__file__).resolve().parent
    weights = package_dir / "weights" / "numberplate_best.pt"
    if not weights.is_file():
        print(f"ERROR: number-plate weights not found: {weights}")
        return 2

    # Keep PyTorch/OpenCV from occupying every CPU core on the Pi 4.
    cv2.setNumThreads(1)
    try:
        import torch
        torch.set_num_threads(2)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
    except Exception as exc:
        print(f"CPU thread limit not applied: {exc}")

    print("Loading YOLO and EasyOCR on CPU...")
    recognizer = LightweightNumberPlateRecognizer(
        model_path=weights,
        confidence=0.15,
        imgsz=args.imgsz,
        frame_interval=1,  # outer loop schedules inference
        use_tiling=False,
        max_plates_per_frame=1,
        history_size=4,
        stable_votes=2,
        track_ttl_seconds=3.0,
        device="cpu",
        ocr_interval_seconds=args.ocr_seconds,
    )
    print("YOLO classes:", getattr(recognizer.model, "names", "unknown"))

    camera = None
    usb_camera = None
    backend = args.camera
    display_enabled = (
        not args.headless
        and bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    )
    if display_enabled:
        print("Live preview enabled. Press Q to quit; S saves a manual screenshot.")
    else:
        print("No desktop display detected. Running headless; Ctrl+C to stop.")

    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="plate-inference")
    pending: Future | None = None
    display_results = []
    last_positive_detection = 0.0
    last_inference_ms = 0.0
    frame_count = 0
    stats_start = time.monotonic()
    stats_frames = 0
    started = stats_start

    try:
        if backend == "csi":
            camera = open_csi(args.width, args.height)
        else:
            usb_camera = open_usb(args.device, args.width, args.height)

        while args.seconds <= 0 or time.monotonic() - started < args.seconds:
            if backend == "csi":
                # Picamera2 RGB888 is BGR-ordered in the OpenCV pipeline.
                frame = camera.capture_array()
            else:
                ok, frame = usb_camera.read()
                if not ok:
                    time.sleep(0.01)
                    continue

            if frame is None or frame.size == 0:
                continue

            frame_count += 1
            stats_frames += 1
            now = time.monotonic()

            # Collect the worker result without blocking the camera/GUI loop.
            if pending is not None and pending.done():
                try:
                    results, last_inference_ms = pending.result()
                    if results:
                        display_results = results
                        last_positive_detection = now
                except Exception as exc:
                    print(f"Inference error: {exc}")
                pending = None

            # Never queue multiple inference jobs. Drop stale frames if busy.
            if frame_count % args.interval == 0 and pending is None:
                pending = executor.submit(run_inference, recognizer, frame.copy())

            # Keep the last box/text visible briefly between detector updates.
            if (
                display_results
                and now - last_positive_detection > 2.5
            ):
                display_results = []

            NumberPlateRecognizer.draw(frame, display_results)
            cv2.putText(
                frame,
                f"ANPR {backend.upper()} | YOLO {last_inference_ms:.0f} ms | "
                f"OCR every {args.ocr_seconds:.1f}s",
                (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (255, 255, 0),
                1,
                cv2.LINE_AA,
            )

            if display_enabled:
                cv2.imshow("Dashcam - Live Number Plate", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q")):
                    break
                if key in (ord("s"), ord("S")):
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    output = package_dir.parent / f"number_plate_manual_{stamp}.jpg"
                    cv2.imwrite(str(output), frame)
                    print("Screenshot saved:", output)

            if now - stats_start >= 5.0:
                elapsed = now - stats_start
                print(
                    f"Camera: {stats_frames / elapsed:.1f} FPS | "
                    f"YOLO: {last_inference_ms:.0f} ms | "
                    f"plates on screen: {len(display_results)}"
                )
                stats_start = now
                stats_frames = 0

    except KeyboardInterrupt:
        print("Stopped by Ctrl+C")
    except Exception as exc:
        print(f"Camera/GUI error: {exc}")
        return 3
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
        if camera is not None:
            camera.stop()
        if usb_camera is not None:
            usb_camera.release()
        if display_enabled:
            cv2.destroyAllWindows()

    print("Frames captured:", frame_count)
    print("Recent plate readings:", recognizer.get_recent_plates())
    return 0


if __name__ == "__main__":
    sys.exit(main())
