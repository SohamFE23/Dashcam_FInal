#!/usr/bin/env python3
"""Pi 4 drowsiness prototype; USB UVC webcam and ONNX Face Mesh.

Requires upstream https://github.com/yakhyo/mediapipe-face-mesh-onnx
installed as a local folder 'face_mesh_onnx' next to this script,
with two downloaded ONNX weights in face_mesh_onnx/weights/.
No torch or mediapipe package is imported.
"""
import argparse
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
BACKEND = HERE / 'face_mesh_onnx'
if not (BACKEND / 'models' / '__init__.py').is_file():
    sys.exit('Missing ONNX backend. Run: git clone https://github.com/yakhyo/mediapipe-face-mesh-onnx.git face_mesh_onnx')
sys.path.insert(0, str(BACKEND))
from models import BlazeFace, FaceMesh  # noqa: E402

# Standard MediaPipe Face Mesh 468 indices.
# Each group: horizontal corners, upper lid, lower lid, another upper/lower pair.
LEFT_EYE = (33, 133, 160, 144, 158, 153)
RIGHT_EYE = (362, 263, 387, 373, 385, 380)


def eye_ratio(points, eye):
    a, b, u1, d1, u2, d2 = (points[i, :2] for i in eye)
    horizontal = float(np.linalg.norm(a - b))
    if horizontal < 1e-5:
        return None
    return float((np.linalg.norm(u1-d1) + np.linalg.norm(u2-d2)) / (2.0 * horizontal))


def annotate(frame, points, ear, state, blinks, fps, infer_fps, closed, threshold, alarm):
    for eye in (LEFT_EYE, RIGHT_EYE):
        for index in eye:
            x, y = points[index, :2]
            cv2.circle(frame, (int(x), int(y)), 2, (0, 255, 255), -1)
    color = (0, 0, 255) if alarm else (0, 220, 0)
    cv2.putText(frame, f'{state}  EAR:{ear:.3f} (threshold {threshold:.2f})', (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX, .59, color, 2)
    cv2.putText(frame, f'Blinks:{blinks} Closed:{closed}  Camera:{fps:.1f} Model:{infer_fps:.1f}',
                (12, 58), cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1)


def main():
    parser = argparse.ArgumentParser(description='USB webcam ONNX EAR drowsiness prototype')
    parser.add_argument('--camera-index', type=int, default=1)
    parser.add_argument('--gui', action='store_true', help='Show preview on Pi desktop')
    parser.add_argument('--threshold', type=float, default=0.22)
    parser.add_argument('--closed-frames', type=int, default=20)
    parser.add_argument('--reset-frames', type=int, default=15)
    parser.add_argument('--face-threshold', type=float, default=0.5)
    parser.add_argument('--width', type=int, default=640)
    parser.add_argument('--height', type=int, default=480)
    args = parser.parse_args()

    det_path = BACKEND / 'weights' / 'face_detection_short_range.onnx'
    mesh_path = BACKEND / 'weights' / 'face_mesh_Nx3x192x192.onnx'
    for model in (det_path, mesh_path):
        if not model.is_file() or model.stat().st_size < 100000:
            sys.exit(f'Missing or incomplete ONNX model: {model}')

    print('Initializing ONNX models (CPU)...', flush=True)
    detector = BlazeFace(str(det_path))
    mesher = FaceMesh(str(mesh_path))

    cap = cv2.VideoCapture(args.camera_index, cv2.CAP_V4L2)
    if not cap.isOpened():
        sys.exit(f'USB webcam /dev/video{args.camera_index} cannot open')
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, 25)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    frames = 0
    model_calls = 0
    last_log_frames = 0
    last_log_calls = 0
    log_at = time.monotonic()
    elapsed_fps = 0.0
    model_fps = 0.0
    closed = 0
    open_count = 0
    blinks = 0
    eye_was_closed = False
    alert = False
    state = 'NO FACE'
    ear = None
    try:
        print('Running; Ctrl+C to stop. Use --gui to show the camera.', flush=True)
        while True:
            ok, frame = cap.read()
            if not ok:
                print('USB webcam frame read failed. Check /dev/video1.', flush=True)
                break
            frames += 1
            bboxes, keypoints, _ = detector.detect(frame)
            model_calls += 1
            good_ear = None
            points = None
            if len(bboxes):
                landmarks, scores = mesher.predict(frame, bboxes[:1], margin=0.25, keypoints=keypoints[:1])
                if len(scores) and float(scores[0]) >= args.face_threshold:
                    points = landmarks[0]
                    l = eye_ratio(points, LEFT_EYE)
                    r = eye_ratio(points, RIGHT_EYE)
                    if l is not None and r is not None:
                        good_ear = (l+r)/2.0
            if good_ear is None:
                # Do not treat missing face as open or closed; prevent stale alarms.
                closed = 0
                open_count = 0
                eye_was_closed = False
                alert = False
                state = 'NO FACE'
                ear = None
            else:
                ear = good_ear
                if ear < args.threshold:
                    closed += 1
                    open_count = 0
                    eye_was_closed = True
                    if closed >= args.closed_frames:
                        if not alert:
                            print('!!! DROWSINESS ALERT !!!', flush=True)
                        alert = True
                    state = 'DROWSY' if alert else 'EYES CLOSED'
                else:
                    open_count += 1
                    if eye_was_closed:
                        if not alert and 1 <= closed < args.closed_frames:
                            blinks += 1
                        eye_was_closed = False
                    closed = 0
                    if alert and open_count >= args.reset_frames:
                        alert = False
                    state = 'DROWSY' if alert else 'AWAKE'

            now = time.monotonic()
            if now - log_at >= 2.0:
                dt = now - log_at
                elapsed_fps = (frames - last_log_frames) / dt
                model_fps = (model_calls - last_log_calls) / dt
                print(f'cam={elapsed_fps:.1f} fps | inference={model_fps:.1f} fps | '
                      f'EAR={ear:.3f}' if ear is not None else
                      f'cam={elapsed_fps:.1f} fps | inference={model_fps:.1f} fps | EAR=missing', end='')
                print(f' | {state} | blinks={blinks} | alert={alert}', flush=True)
                last_log_frames = frames
                last_log_calls = model_calls
                log_at = now
            if args.gui:
                if points is not None and ear is not None:
                    annotate(frame, points, ear, state, blinks, elapsed_fps,
                             model_fps, closed, args.threshold, alert)
                else:
                    cv2.putText(frame, 'NO FACE - face camera directly', (12,30),
                                cv2.FONT_HERSHEY_SIMPLEX, .65, (0,0,255), 2)
                cv2.imshow('Pi 4 Drowsiness - USB ONNX', frame)
                if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                    break
    except KeyboardInterrupt:
        print('\nStopping...', flush=True)
    finally:
        cap.release()
        if args.gui:
            cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
