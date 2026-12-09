#!/usr/bin/env python3
"""
Lightweight live parking-assist visual test for Raspberry Pi 4.

Uses the user's yolov8n.pt model and the trapezoid / four-zone layout from
the supplied parking notebooks. This is a visual proximity heuristic based
on the image position of detected objects, not a calibrated distance sensor.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

# Limit CPU thread contention on Raspberry Pi before importing torch/ultralytics.
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2
import numpy as np
from ultralytics import YOLO

try:
    import torch
    torch.set_num_threads(2)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
except Exception:
    torch = None


ZONE_INFO = {
    "FAR":      {"color": (0, 200, 0),   "label": "FAR"},
    "MID":      {"color": (0, 220, 255), "label": "MID"},
    "NEAR":     {"color": (0, 140, 255), "label": "NEAR"},
    "CRITICAL": {"color": (0, 0, 255),   "label": "CRITICAL"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Live YOLO parking-zone GUI for Raspberry Pi"
    )
    parser.add_argument(
        "--camera", choices=("csi", "usb"), default="csi",
        help="Camera source: CSI Picamera2 (default) or USB UVC",
    )
    parser.add_argument(
        "--device", default="/dev/video0",
        help="USB camera capture device (default: /dev/video0)",
    )
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument(
        "--infer-every", type=int, default=5,
        help="Run YOLO once every N camera frames; increase to 8 if CPU is busy",
    )
    parser.add_argument("--conf", type=float, default=0.40)
    parser.add_argument("--min-area", type=int, default=500)
    parser.add_argument(
        "--wall-check", action="store_true",
        help="Enable the notebook's Canny edge-density wall heuristic",
    )
    parser.add_argument(
        "--wall-threshold", type=int, default=8000,
        help="Edge-count threshold for optional wall heuristic",
    )
    return parser.parse_args()


def get_roi(width: int, height: int) -> np.ndarray:
    # Same trapezoid proportions as the supplied parking notebooks.
    return np.array(
        [
            [int(width * 0.30), int(height * 0.60)],
            [int(width * 0.70), int(height * 0.60)],
            [int(width * 0.95), height - 1],
            [int(width * 0.05), height - 1],
        ],
        dtype=np.int32,
    )


def point_in_roi(x: int, y: int, roi: np.ndarray) -> bool:
    return cv2.pointPolygonTest(roi, (float(x), float(y)), False) >= 0


def get_zone(bottom_y: int, height: int) -> str:
    # The boundaries match the four visual zones in Untitled.ipynb.
    if bottom_y < int(height * 0.70):
        return "FAR"
    if bottom_y < int(height * 0.78):
        return "MID"
    if bottom_y < int(height * 0.86):
        return "NEAR"
    return "CRITICAL"


def draw_parking_zones(frame: np.ndarray, roi: np.ndarray) -> None:
    """Draw translucent green/yellow/orange/red bands clipped to the ROI."""
    h, w = frame.shape[:2]
    overlay = frame.copy()
    y_levels = [
        int(h * 0.60),
        int(h * 0.70),
        int(h * 0.78),
        int(h * 0.86),
        h - 1,
    ]
    zone_colors = [
        ZONE_INFO["FAR"]["color"],
        ZONE_INFO["MID"]["color"],
        ZONE_INFO["NEAR"]["color"],
        ZONE_INFO["CRITICAL"]["color"],
    ]

    def left_x(y: int) -> int:
        ratio = (y - h * 0.60) / max(1.0, h * 0.40)
        return int(w * 0.30 + ratio * (w * 0.05 - w * 0.30))

    def right_x(y: int) -> int:
        ratio = (y - h * 0.60) / max(1.0, h * 0.40)
        return int(w * 0.70 + ratio * (w * 0.95 - w * 0.70))

    zone_names = ("FAR", "MID", "NEAR", "CRITICAL")
    for i in range(4):
        y1, y2 = y_levels[i], y_levels[i + 1]
        polygon = np.array(
            [
                [left_x(y1), y1],
                [right_x(y1), y1],
                [right_x(y2), y2],
                [left_x(y2), y2],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(overlay, [polygon], zone_colors[i])
        label_y = min(y2 - 5, y1 + 22)
        cv2.putText(
            overlay, zone_names[i], (max(4, left_x(label_y) + 8), label_y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA,
        )

    cv2.addWeighted(overlay, 0.12, frame, 0.88, 0, frame)
    cv2.polylines(frame, [roi], True, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.line(
        frame, (w // 2, int(h * 0.60)), (w // 2, h - 1),
        (230, 230, 230), 1, cv2.LINE_AA,
    )


def open_camera(args: argparse.Namespace):
    if args.camera == "csi":
        from picamera2 import Picamera2

        camera = Picamera2()
        config = camera.create_preview_configuration(
            main={
                "size": (args.width, args.height),
                "format": "RGB888",
            },
            buffer_count=3,
        )
        camera.configure(config)
        camera.start()
        time.sleep(1.0)
        print("Camera: CSI / Picamera2")
        return camera, None

    cap = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open USB camera: {args.device}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    time.sleep(0.5)
    print(f"Camera: USB UVC ({args.device})")
    return None, cap


def read_frame(camera, cap):
    if camera is not None:
        # Picamera2 RGB888 arrays are BGR-ordered for this OpenCV pipeline.
        return camera.capture_array()
    ok, frame = cap.read()
    return frame if ok else None


def run_yolo(model: YOLO, frame: np.ndarray, args: argparse.Namespace):
    results = model.predict(
        source=frame,
        imgsz=args.imgsz,
        conf=args.conf,
        max_det=20,
        device="cpu",
        verbose=False,
    )
    found = []
    if not results:
        return found

    result = results[0]
    if result.boxes is None:
        return found

    names = result.names
    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int).tolist()
        confidence = float(box.conf[0].item())
        class_id = int(box.cls[0].item())
        area = max(0, x2 - x1) * max(0, y2 - y1)
        if area < args.min_area:
            continue
        name = names.get(class_id, str(class_id)) if isinstance(names, dict) else names[class_id]
        found.append((x1, y1, x2, y2, confidence, class_id, str(name)))
    return found


def detect_possible_wall(
    frame: np.ndarray,
    roi: np.ndarray,
    detections: list[tuple],
    threshold: int,
) -> bool:
    """
    Optional heuristic copied in spirit from the notebook:
    count Canny edges in the lower ROI while masking detected objects.
    This is not a trained wall classifier and can produce false positives.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 80, 180)
    mask = np.zeros_like(gray)
    cv2.fillPoly(mask, [roi], 255)

    for x1, y1, x2, y2, *_ in detections:
        cv2.rectangle(mask, (x1, y1), (x2, y2), 0, -1)

    roi_edges = cv2.bitwise_and(edges, edges, mask=mask)
    lower_edges = roi_edges[int(frame.shape[0] * 0.75):, :]
    edge_count = int(np.count_nonzero(lower_edges))
    return edge_count > threshold


def main() -> int:
    args = parse_args()
    if args.infer_every < 1:
        print("ERROR: --infer-every must be at least 1")
        return 2

    model_path = Path(__file__).resolve().parent / "yolov8n.pt"
    if not model_path.is_file():
        print(f"ERROR: YOLO weights not found: {model_path}")
        print("Keep yolov8n.pt in the same parking folder as this script.")
        return 2

    print("Loading YOLOv8n on CPU...")
    model = YOLO(str(model_path))
    print("Model classes:", len(model.names), "COCO-style labels")

    camera = None
    cap = None
    frame_count = 0
    cached_detections: list[tuple] = []
    last_yolo_ms = 0.0
    fps_start = time.monotonic()
    fps_frames = 0
    fps_value = 0.0

    try:
        camera, cap = open_camera(args)
        print(
            f"Live parking GUI | imgsz={args.imgsz} | "
            f"YOLO every {args.infer_every} frames | CPU threads=2"
        )
        print("Press Q to quit. No images are saved automatically.")

        while True:
            frame = read_frame(camera, cap)
            if frame is None or frame.size == 0:
                print("ERROR: Camera returned no frame.")
                break

            frame_count += 1
            fps_frames += 1

            if not cached_detections or (frame_count - 1) % args.infer_every == 0:
                infer_start = time.perf_counter()
                cached_detections = run_yolo(model, frame, args)
                last_yolo_ms = (time.perf_counter() - infer_start) * 1000.0

            h, w = frame.shape[:2]
            roi = get_roi(w, h)
            output = frame.copy()
            draw_parking_zones(output, roi)

            objects_in_roi = []
            for det in cached_detections:
                x1, y1, x2, y2, confidence, class_id, name = det
                # Use the bottom-centre of the box as the contact point.
                cx = (x1 + x2) // 2
                bottom_y = min(h - 1, y2)
                if not point_in_roi(cx, bottom_y, roi):
                    continue

                zone = get_zone(bottom_y, h)
                color = ZONE_INFO[zone]["color"]
                objects_in_roi.append((det, zone, bottom_y))

                cv2.rectangle(output, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
                cv2.circle(output, (cx, bottom_y), 4, color, -1, cv2.LINE_AA)
                label = f"{name} {confidence:.2f} | {zone}"
                text_y = max(18, y1 - 8)
                cv2.putText(
                    output, label, (x1, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.43, color, 2, cv2.LINE_AA,
                )

            closest_zone = None
            if objects_in_roi:
                closest = max(objects_in_roi, key=lambda item: item[2])
                closest_zone = closest[1]

            wall_present = False
            if args.wall_check and not objects_in_roi:
                wall_present = detect_possible_wall(
                    frame, roi, cached_detections, args.wall_threshold
                )

            if wall_present:
                status, status_color = "POSSIBLE WALL (EDGE HEURISTIC)", (0, 0, 255)
            elif closest_zone:
                status = f"OBJECT IN ROI: {closest_zone}"
                status_color = ZONE_INFO[closest_zone]["color"]
            else:
                status, status_color = "CLEAR - NO DETECTED OBJECT IN ROI", (0, 200, 0)

            cv2.rectangle(output, (0, 0), (w, 48), (20, 20, 20), -1)
            cv2.putText(
                output, status, (10, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, status_color, 2, cv2.LINE_AA,
            )
            cv2.putText(
                output,
                f"YOLO {last_yolo_ms:.0f} ms | camera {fps_value:.1f} FPS | "
                f"frame {frame_count}",
                (10, 42), cv2.FONT_HERSHEY_SIMPLEX,
                0.38, (230, 230, 230), 1, cv2.LINE_AA,
            )

            cv2.imshow("Dashcam - Live Parking Assist", output)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break

            now = time.monotonic()
            if now - fps_start >= 1.0:
                fps_value = fps_frames / (now - fps_start)
                fps_frames = 0
                fps_start = now

    except KeyboardInterrupt:
        print("\nStopped.")
    except Exception as exc:
        print(f"\nERROR: {type(exc).__name__}: {exc}")
        return 3
    finally:
        if camera is not None:
            try:
                camera.stop()
            except Exception:
                pass
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    sys.exit(main())
