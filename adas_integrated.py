#!/usr/bin/env python3
"""Integrated four-module ADAS runner for Raspberry Pi 4.

Road-facing CSI camera:
  - YOLO11n-seg NCNN: lane masks + vehicle/person boxes
  - Traffic-light YOLO ONNX
  - Number-plate YOLO + lightweight EasyOCR

Driver-facing USB camera:
  - BlazeFace + Face Mesh ONNX drowsiness estimation

The parking model is deliberately not imported or run.

Run from the Dashcam project root:
  QT_QPA_PLATFORM=xcb ./venv/bin/python adas_integrated.py

Keys: q = quit, s = save one annotated screenshot.
"""
from __future__ import annotations

import argparse
import importlib
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

# Limit unrelated numerical-library thread pools before importing ML libraries.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_THREAD_LIMIT", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent

SEGMENTATION_DIR = ROOT / "best_ncnn_model"
TRAFFIC_MODEL = ROOT / "Traffic_SIGN" / "best.onnx"
PLATE_MODEL = ROOT / "number_plate" / "weights" / "numberplate_best.pt"
DMS_BACKEND = ROOT / "drowsiness_detection" / "face_mesh_onnx"
DMS_DETECT_MODEL = DMS_BACKEND / "weights" / "face_detection_short_range.onnx"
DMS_MESH_MODEL = DMS_BACKEND / "weights" / "face_mesh_Nx3x192x192.onnx"

DMS_LEFT_EYE = (33, 133, 160, 144, 158, 153)
DMS_RIGHT_EYE = (362, 263, 387, 373, 385, 380)


class SharedState:
    """Small lock-protected latest-frame/result stores; stale frames are dropped."""

    def __init__(self) -> None:
        self.frame_lock = threading.Lock()
        self.frame: np.ndarray | None = None
        self.frame_seq = 0

        self.result_lock = threading.Lock()
        self.results: dict[str, Any] = {
            "seg": [],
            "traffic": [],
            "plates": [],
            "seg_ms": 0.0,
            "traffic_ms": 0.0,
            "plate_ms": 0.0,
            "errors": {},
            "last_update": {},
        }

        self.driver_lock = threading.Lock()
        self.driver: dict[str, Any] = {
            "frame": None,
            "state": "STARTING",
            "ear": None,
            "alert": False,
            "error": None,
            "fps": 0.0,
        }

    def publish_frame(self, frame: np.ndarray) -> int:
        with self.frame_lock:
            self.frame = frame.copy()
            self.frame_seq += 1
            return self.frame_seq

    def get_frame(self) -> tuple[int, np.ndarray | None]:
        with self.frame_lock:
            if self.frame is None:
                return self.frame_seq, None
            return self.frame_seq, self.frame.copy()

    def update_result(self, key: str, value: Any, elapsed_ms: float | None = None) -> None:
        with self.result_lock:
            self.results[key] = value
            if elapsed_ms is not None:
                self.results[f"{key[:-1] if key == 'plates' else key}_ms"] = elapsed_ms
            self.results["last_update"][key] = time.monotonic()
            error_key = "plate" if key == "plates" else key
            self.results["errors"].pop(error_key, None)

    def set_error(self, key: str, message: str) -> None:
        with self.result_lock:
            self.results["errors"][key] = message

    def snapshot_results(self) -> dict[str, Any]:
        with self.result_lock:
            return {
                "seg": list(self.results["seg"]),
                "traffic": list(self.results["traffic"]),
                "plates": list(self.results["plates"]),
                "seg_ms": float(self.results["seg_ms"]),
                "traffic_ms": float(self.results["traffic_ms"]),
                "plate_ms": float(self.results["plate_ms"]),
                "errors": dict(self.results["errors"]),
                "last_update": dict(self.results["last_update"]),
            }


class RoadInferenceWorker(threading.Thread):
    """One sequential road-model worker to prevent four CPU-heavy jobs racing."""

    def __init__(
        self,
        state: SharedState,
        stop_event: threading.Event,
        seg_period: float,
        traffic_period: float,
        plate_period: float,
        enable_seg: bool,
        enable_traffic: bool,
        enable_plate: bool,
    ) -> None:
        super().__init__(name="road-model-worker", daemon=True)
        self.state = state
        self.stop_event = stop_event
        self.seg_period = max(0.05, seg_period)
        self.traffic_period = max(0.1, traffic_period)
        self.plate_period = max(0.25, plate_period)
        self.enable_seg = enable_seg
        self.enable_traffic = enable_traffic
        self.enable_plate = enable_plate

        self.seg_net = None
        self.seg_core = None
        self.traffic_detector = None
        self.traffic_draw = None
        self.plate_recognizer = None
        self.plate_draw = None

    def _load_segmentation(self) -> None:
        if not self.enable_seg:
            return
        param_path = SEGMENTATION_DIR / "model.ncnn.param"
        bin_path = SEGMENTATION_DIR / "model.ncnn.bin"
        if not param_path.is_file() or not bin_path.is_file():
            raise FileNotFoundError(
                f"Segmentation NCNN files missing: expected {param_path} and {bin_path}"
            )

        import ncnn
        self.seg_core = importlib.import_module("adas_native_ncnn_optimized")
        self.seg_core.NCNN_DIR = str(SEGMENTATION_DIR)
        self.seg_core.ncnn = ncnn

        net = ncnn.Net()
        net.opt.use_vulkan_compute = False
        net.opt.num_threads = int(os.environ.get("ADAS_NCNN_THREADS", "3"))
        if hasattr(net.opt, "use_winograd_convolution"):
            net.opt.use_winograd_convolution = True

        ret = net.load_param(str(param_path))
        if ret != 0:
            raise RuntimeError(f"NCNN load_param failed: {ret}")
        ret = net.load_model(str(bin_path))
        if ret != 0:
            raise RuntimeError(f"NCNN load_model failed: {ret}")

        # Warm up once, so the first live frame is not unusually slow.
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        input_mat, _meta = self.seg_core.make_ncnn_input(dummy)
        extractor = net.create_extractor()
        extractor.input("in0", input_mat)
        code0, _ = extractor.extract("out0")
        code1, _ = extractor.extract("out1")
        if code0 != 0 or code1 != 0:
            raise RuntimeError(f"NCNN warmup failed: out0={code0}, out1={code1}")

        self.seg_net = net
        print(f"[READY] Lane/vehicle segmentation: {SEGMENTATION_DIR}", flush=True)

    def _load_traffic(self) -> None:
        if not self.enable_traffic:
            return
        if not TRAFFIC_MODEL.is_file():
            raise FileNotFoundError(f"Traffic-light ONNX model missing: {TRAFFIC_MODEL}")

        traffic_mod = importlib.import_module("Traffic_SIGN.traffic_sign_pi4_onnx_prod")
        self.traffic_detector = traffic_mod.Detector(TRAFFIC_MODEL)
        self.traffic_draw = traffic_mod.draw
        print(f"[READY] Traffic-light detector: {TRAFFIC_MODEL}", flush=True)

    def _load_plate(self) -> None:
        if not self.enable_plate:
            return
        if not PLATE_MODEL.is_file():
            raise FileNotFoundError(f"Number-plate YOLO weights missing: {PLATE_MODEL}")

        # PyTorch is restricted to one intra/inter-op thread on the Pi.
        import torch
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

        from number_plate.number_plate_live_gui import LightweightNumberPlateRecognizer
        from number_plate.number_plate_module import NumberPlateRecognizer

        self.plate_recognizer = LightweightNumberPlateRecognizer(
            model_path=PLATE_MODEL,
            confidence=0.15,
            imgsz=416,
            frame_interval=1,  # this worker applies a wall-clock interval
            use_tiling=False,
            max_plates_per_frame=1,
            history_size=4,
            stable_votes=2,
            track_ttl_seconds=3.0,
            device="cpu",
            ocr_interval_seconds=2.0,
        )
        self.plate_draw = NumberPlateRecognizer.draw
        print(f"[READY] Number-plate YOLO + lightweight OCR: {PLATE_MODEL}", flush=True)

    def _infer_segmentation(self, frame_bgr: np.ndarray) -> tuple[list, float]:
        started = time.perf_counter()
        input_mat, meta = self.seg_core.make_ncnn_input(frame_bgr)
        extractor = self.seg_net.create_extractor()
        extractor.input("in0", input_mat)
        ret0, out0 = extractor.extract("out0")
        ret1, out1 = extractor.extract("out1")
        if ret0 != 0 or ret1 != 0:
            raise RuntimeError(f"NCNN extraction failed: out0={ret0}, out1={ret1}")
        payload = self.seg_core.decode_yolo_segmentation_fast(
            out0, out1, frame_bgr.shape, meta
        )
        return payload, (time.perf_counter() - started) * 1000.0

    def run(self) -> None:
        # Initialise separately so one missing model does not disable the other road models.
        for key, loader in (
            ("seg", self._load_segmentation),
            ("traffic", self._load_traffic),
            ("plate", self._load_plate),
        ):
            try:
                loader()
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"
                self.state.set_error(key, message)
                print(f"[MODEL DISABLED] {key}: {message}", file=sys.stderr, flush=True)

        next_seg = next_traffic = next_plate = 0.0
        last_seq = -1
        while not self.stop_event.is_set():
            seq, frame = self.state.get_frame()
            if frame is None or seq == last_seq:
                time.sleep(0.003)
                continue
            last_seq = seq
            now = time.monotonic()

            # Run overdue models sequentially on the newest frame. There is no
            # unbounded queue and no concurrent CPU-heavy road inference.
            if self.seg_net is not None and now >= next_seg:
                try:
                    payload, elapsed = self._infer_segmentation(frame)
                    self.state.update_result("seg", payload, elapsed)
                except Exception as exc:
                    self.state.set_error("seg", f"{type(exc).__name__}: {exc}")
                next_seg = time.monotonic() + self.seg_period

            if self.traffic_detector is not None and now >= next_traffic:
                try:
                    # The supplied traffic detector expects RGB, while this app
                    # keeps the road frame in OpenCV BGR order.
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    dets, elapsed = self.traffic_detector.infer(rgb)
                    self.state.update_result("traffic", dets, elapsed)
                except Exception as exc:
                    self.state.set_error("traffic", f"{type(exc).__name__}: {exc}")
                next_traffic = time.monotonic() + self.traffic_period

            if self.plate_recognizer is not None and now >= next_plate:
                try:
                    detections = self.plate_recognizer.process_frame(frame)
                    self.state.update_result(
                        "plates", detections,
                        self.plate_recognizer.last_inference_seconds * 1000.0,
                    )
                except Exception as exc:
                    self.state.set_error("plate", f"{type(exc).__name__}: {exc}")
                next_plate = time.monotonic() + self.plate_period


class DriverDrowsinessWorker(threading.Thread):
    """USB driver-camera capture + ONNX EAR monitoring, kept off the road GUI loop."""

    def __init__(
        self,
        state: SharedState,
        stop_event: threading.Event,
        device: str,
        infer_period: float,
        width: int = 640,
        height: int = 480,
        threshold: float = 0.22,
        face_threshold: float = 0.5,
        closed_seconds: float = 0.8,
        reset_seconds: float = 0.6,
    ) -> None:
        super().__init__(name="driver-drowsiness-worker", daemon=True)
        self.state = state
        self.stop_event = stop_event
        self.device = device
        self.infer_period = max(0.1, infer_period)
        self.width = width
        self.height = height
        self.threshold = threshold
        self.face_threshold = face_threshold
        self.closed_seconds = closed_seconds
        self.reset_seconds = reset_seconds

    @staticmethod
    def _eye_ratio(points: np.ndarray, eye: tuple[int, ...]) -> float | None:
        a, b, u1, d1, u2, d2 = (points[i, :2] for i in eye)
        horizontal = float(np.linalg.norm(a - b))
        if horizontal < 1e-5:
            return None
        return float(
            (np.linalg.norm(u1 - d1) + np.linalg.norm(u2 - d2))
            / (2.0 * horizontal)
        )

    @staticmethod
    def _load_models():
        if not DMS_DETECT_MODEL.is_file() or DMS_DETECT_MODEL.stat().st_size < 100_000:
            raise FileNotFoundError(f"Missing/incomplete face detector: {DMS_DETECT_MODEL}")
        if not DMS_MESH_MODEL.is_file() or DMS_MESH_MODEL.stat().st_size < 100_000:
            raise FileNotFoundError(f"Missing/incomplete face mesh: {DMS_MESH_MODEL}")

        # Import the exact ONNX backend included by the supplied project.
        # Load this backend under a project-specific package name so another
        # unrelated top-level package called `models` cannot shadow it.
        package_name = "adas_dms_face_models"
        package_init = DMS_BACKEND / "models" / "__init__.py"
        if package_name not in sys.modules:
            from importlib.util import module_from_spec, spec_from_file_location
            spec = spec_from_file_location(
                package_name,
                package_init,
                submodule_search_locations=[str(DMS_BACKEND / "models")],
            )
            if spec is None or spec.loader is None:
                raise ImportError(f"Could not load ONNX face backend: {package_init}")
            package = module_from_spec(spec)
            sys.modules[package_name] = package
            spec.loader.exec_module(package)
        blazeface_mod = importlib.import_module(f"{package_name}.blazeface")
        onnx_model_mod = importlib.import_module(f"{package_name}.onnx_model")
        BlazeFace = blazeface_mod.BlazeFace
        _generate_face_anchors = blazeface_mod._generate_face_anchors
        FaceMesh = onnx_model_mod.FaceMesh
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.log_severity_level = 3

        detector = BlazeFace.__new__(BlazeFace)
        detector.session = ort.InferenceSession(
            str(DMS_DETECT_MODEL), sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        detector.input_name = detector.session.get_inputs()[0].name
        detector.anchors = _generate_face_anchors()

        mesher = FaceMesh.__new__(FaceMesh)
        mesher.session = ort.InferenceSession(
            str(DMS_MESH_MODEL), sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        input_meta = mesher.session.get_inputs()[0]
        mesher.input_name = input_meta.name
        mesher.input_size = int(input_meta.shape[2])
        mesher.num_landmarks = int(mesher.session.get_outputs()[0].shape[1])
        return detector, mesher

    def run(self) -> None:
        cap = None
        try:
            detector, mesher = self._load_models()
            cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
            if not cap.isOpened():
                raise RuntimeError(f"Driver camera could not open: {self.device}")
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, 15)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            print(f"[READY] Driver drowsiness camera: {self.device}", flush=True)
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            with self.state.driver_lock:
                self.state.driver["state"] = "DMS ERROR"
                self.state.driver["error"] = message
            print(f"[DMS DISABLED] {message}", file=sys.stderr, flush=True)
            if cap is not None:
                cap.release()
            return

        closed_since: float | None = None
        open_since: float | None = None
        alert = False
        blinks = 0
        state_text = "NO FACE"
        ear_value: float | None = None
        points = None
        bbox = None
        next_infer = 0.0
        last_report = time.monotonic()
        frame_count = 0
        infer_count = 0

        try:
            while not self.stop_event.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    time.sleep(0.02)
                    continue
                frame_count += 1
                now = time.monotonic()

                if now >= next_infer:
                    next_infer = now + self.infer_period
                    infer_count += 1
                    try:
                        bboxes, keypoints, _scores = detector.detect(
                            frame, threshold=self.face_threshold
                        )
                        points = None
                        bbox = None
                        current_ear = None
                        if len(bboxes):
                            bbox = bboxes[0].astype(np.int32)
                            landmarks, scores = mesher.predict(
                                frame, bboxes[:1], margin=0.25,
                                keypoints=keypoints[:1],
                            )
                            if len(scores) and float(scores[0]) >= self.face_threshold:
                                points = landmarks[0]
                                left = self._eye_ratio(points, DMS_LEFT_EYE)
                                right = self._eye_ratio(points, DMS_RIGHT_EYE)
                                if left is not None and right is not None:
                                    current_ear = (left + right) / 2.0

                        ear_value = current_ear
                        if current_ear is None:
                            closed_since = None
                            open_since = None
                            alert = False
                            state_text = "NO FACE"
                        elif current_ear < self.threshold:
                            if closed_since is None:
                                closed_since = now
                            open_since = None
                            alert = (now - closed_since) >= self.closed_seconds
                            state_text = "DROWSY" if alert else "EYES CLOSED"
                        else:
                            if closed_since is not None and not alert:
                                blinks += 1
                            closed_since = None
                            if alert:
                                if open_since is None:
                                    open_since = now
                                if now - open_since >= self.reset_seconds:
                                    alert = False
                            else:
                                open_since = None
                            state_text = "DROWSY" if alert else "AWAKE"
                    except Exception as exc:
                        state_text = "DMS INFERENCE ERROR"
                        with self.state.driver_lock:
                            self.state.driver["error"] = f"{type(exc).__name__}: {exc}"

                # Render the most recent landmark estimate onto the current
                # driver frame while the camera continues to be read.
                view = frame.copy()
                if bbox is not None:
                    x1, y1, x2, y2 = bbox.tolist()
                    cv2.rectangle(view, (x1, y1), (x2, y2), (255, 180, 0), 1)
                if points is not None:
                    for eye in (DMS_LEFT_EYE, DMS_RIGHT_EYE):
                        for index in eye:
                            x, y = points[index, :2]
                            cv2.circle(view, (int(x), int(y)), 2, (0, 255, 255), -1)
                color = (0, 0, 255) if alert else (0, 220, 0)
                ear_text = f"EAR {ear_value:.3f}" if ear_value is not None else "EAR --"
                cv2.putText(
                    view, f"DRIVER: {state_text}  {ear_text}", (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA,
                )

                if now - last_report >= 2.0:
                    fps = (infer_count / max(0.001, now - last_report))
                    with self.state.driver_lock:
                        self.state.driver["fps"] = fps
                    last_report = now
                    infer_count = 0

                with self.state.driver_lock:
                    self.state.driver["frame"] = view
                    self.state.driver["state"] = state_text
                    self.state.driver["ear"] = ear_value
                    self.state.driver["alert"] = alert
        finally:
            cap.release()


def draw_segmentation(frame: np.ndarray, payload: list) -> None:
    names = getattr(importlib.import_module("adas_native_ncnn_optimized"), "class_names", {})
    colors = getattr(importlib.import_module("adas_native_ncnn_optimized"), "class_colors", {})
    lane_classes = {2, 5}

    for cls, pts_raw, score in payload:
        pts = np.asarray(pts_raw, dtype=np.int32)
        if len(pts) < 3:
            continue
        cls_id = int(cls)
        color = colors.get(cls_id, (180, 180, 180))
        label = f"{names.get(cls_id, 'object')} {float(score):.2f}"
        if cls_id in lane_classes:
            cv2.polylines(frame, [pts], False, color, 2, cv2.LINE_AA)
        else:
            x1 = int(np.min(pts[:, 0]))
            y1 = int(np.min(pts[:, 1]))
            x2 = int(np.max(pts[:, 0]))
            y2 = int(np.max(pts[:, 1]))
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, max(16, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)


def draw_panel(frame: np.ndarray, state: SharedState, results: dict[str, Any]) -> None:
    h, w = frame.shape[:2]
    # The app keeps the road camera as the main view and places the driver's
    # camera as a small inset. Each model has its own status line.
    lines = [
        f"SEG {results['seg_ms']:.0f}ms" if "seg" not in results["errors"] else "SEG ERROR",
        f"TRAFFIC {results['traffic_ms']:.0f}ms" if "traffic" not in results["errors"] else "TRAFFIC ERROR",
        f"PLATE {results['plate_ms']:.0f}ms" if "plate" not in results["errors"] else "PLATE ERROR",
    ]
    panel_w = min(w - 20, 310)
    panel_h = 74
    x0, y0 = 10, h - panel_h - 8
    roi = frame[y0:y0 + panel_h, x0:x0 + panel_w]
    if roi.size:
        frame[y0:y0 + panel_h, x0:x0 + panel_w] = cv2.addWeighted(
            roi, 0.25, np.zeros_like(roi), 0.75, 0
        )
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (x0 + 8, y0 + 20 + i * 21),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    with state.driver_lock:
        driver_frame = None if state.driver["frame"] is None else state.driver["frame"].copy()
        driver_state = str(state.driver["state"])
        driver_error = state.driver["error"]
        driver_alert = bool(state.driver["alert"])

    inset_w, inset_h = 192, 144
    if driver_frame is not None:
        inset = cv2.resize(driver_frame, (inset_w, inset_h), interpolation=cv2.INTER_AREA)
    else:
        inset = np.zeros((inset_h, inset_w, 3), dtype=np.uint8)
        cv2.putText(inset, "DRIVER CAMERA", (12, 56),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(inset, "NOT READY", (12, 82),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1, cv2.LINE_AA)

    ix, iy = w - inset_w - 10, 10
    if ix >= 0 and iy + inset_h <= h:
        frame[iy:iy + inset_h, ix:ix + inset_w] = inset
        border = (0, 0, 255) if driver_alert else (0, 220, 0)
        cv2.rectangle(frame, (ix, iy), (ix + inset_w, iy + inset_h), border, 2)
        text = f"DMS: {driver_state}"
        cv2.putText(frame, text, (max(6, ix - 5), min(h - 5, iy + inset_h + 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.43, border, 1, cv2.LINE_AA)

    if driver_error:
        cv2.putText(frame, "DMS ERROR (check console)", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Integrated ADAS: segmentation + traffic lights + number plates + drowsiness"
    )
    parser.add_argument("--driver-device", default="/dev/video0",
                        help="Driver-facing USB camera node (default: /dev/video0)")
    parser.add_argument("--no-dms", action="store_true",
                        help="Disable the driver-facing drowsiness camera/model")
    parser.add_argument("--no-seg", action="store_true", help="Disable lane/vehicle NCNN segmentation")
    parser.add_argument("--no-traffic", action="store_true", help="Disable traffic-light ONNX detector")
    parser.add_argument("--no-plate", action="store_true", help="Disable number-plate YOLO/OCR")
    parser.add_argument("--seg-period", type=float, default=0.25,
                        help="Seconds between lane/vehicle inference runs")
    parser.add_argument("--traffic-period", type=float, default=0.8,
                        help="Seconds between traffic-light inference runs")
    parser.add_argument("--plate-period", type=float, default=2.5,
                        help="Seconds between number-plate inference runs")
    parser.add_argument("--dms-period", type=float, default=0.25,
                        help="Seconds between driver face/mesh inference runs")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--headless", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cv2.setNumThreads(1)

    enabled = [
        not args.no_seg,
        not args.no_traffic,
        not args.no_plate,
        not args.no_dms,
    ]
    if not any(enabled):
        print("Nothing enabled. Choose at least one model.", file=sys.stderr)
        return 2

    if not args.headless and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        print("No desktop display detected; use --headless over SSH.", flush=True)
        args.headless = True

    try:
        from picamera2 import Picamera2
    except Exception as exc:
        print(f"Cannot import Picamera2: {exc}", file=sys.stderr)
        return 3

    state = SharedState()
    stop_event = threading.Event()
    road_worker = RoadInferenceWorker(
        state, stop_event,
        seg_period=args.seg_period,
        traffic_period=args.traffic_period,
        plate_period=args.plate_period,
        enable_seg=not args.no_seg,
        enable_traffic=not args.no_traffic,
        enable_plate=not args.no_plate,
    )
    driver_worker = None
    if not args.no_dms:
        driver_worker = DriverDrowsinessWorker(
            state, stop_event, args.driver_device, args.dms_period
        )

    camera = Picamera2()
    config = camera.create_video_configuration(
        main={"size": (args.width, args.height), "format": "RGB888"},
        controls={"FrameRate": args.fps},
        buffer_count=4,
    )
    camera.configure(config)
    camera.start()
    time.sleep(1.0)

    road_worker.start()
    if driver_worker is not None:
        driver_worker.start()

    print("\nINTEGRATED ADAS RUNNING", flush=True)
    print("Road camera: CSI | Driver camera:", "disabled" if args.no_dms else args.driver_device, flush=True)
    print("Models: lane/vehicle segmentation + traffic light + number plate/OCR + drowsiness", flush=True)
    print("Parking model: NOT INCLUDED", flush=True)
    print("Press Q to quit; S saves a manual screenshot.\n", flush=True)

    frame_count = 0
    fps_times: list[float] = []
    last_report = time.monotonic()
    report_frames = 0
    try:
        while not stop_event.is_set():
            # Preserve the project's existing Picamera2 RGB888 -> OpenCV BGR
            # convention used by the standalone CSI ANPR and segmentation apps.
            raw = camera.capture_array("main")
            if raw is None or raw.size == 0:
                continue
            frame = raw.copy()
            frame_count += 1
            report_frames += 1
            state.publish_frame(frame)

            results = state.snapshot_results()
            output = frame.copy()

            draw_segmentation(output, results["seg"])
            if results["traffic"]:
                traffic_mod = sys.modules.get("Traffic_SIGN.traffic_sign_pi4_onnx_prod")
                if traffic_mod is not None:
                    traffic_mod.draw(output, results["traffic"])
            if results["plates"]:
                from number_plate.number_plate_module import NumberPlateRecognizer
                NumberPlateRecognizer.draw(output, results["plates"])

            draw_panel(output, state, results)

            now = time.monotonic()
            fps_times.append(now)
            while fps_times and now - fps_times[0] > 2.0:
                fps_times.pop(0)
            display_fps = len(fps_times) / max(0.001, now - fps_times[0]) if len(fps_times) > 1 else 0.0
            cv2.putText(output, f"CAM {display_fps:.1f} FPS | FRAME {frame_count}",
                        (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                        (255, 255, 255), 1, cv2.LINE_AA)

            if not args.headless:
                cv2.imshow("ADAS Integrated | 4 Models (Parking Excluded)", output)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                if key in (ord("s"), ord("S")):
                    stamp = time.strftime("%Y%m%d_%H%M%S")
                    out_path = ROOT / f"adas_integrated_{stamp}.jpg"
                    cv2.imwrite(str(out_path), output)
                    print(f"Screenshot saved: {out_path}", flush=True)
            else:
                time.sleep(0.001)

            if now - last_report >= 5.0:
                dt = now - last_report
                with state.driver_lock:
                    dms_state = state.driver["state"]
                errors = results["errors"]
                print(
                    f"camera={report_frames / dt:.1f} FPS | "
                    f"seg={results['seg_ms']:.0f}ms | "
                    f"traffic={results['traffic_ms']:.0f}ms | "
                    f"plate={results['plate_ms']:.0f}ms | DMS={dms_state} | "
                    f"errors={list(errors.keys())}",
                    flush=True,
                )
                last_report = now
                report_frames = 0

    except KeyboardInterrupt:
        print("Stopping integrated ADAS...", flush=True)
    finally:
        stop_event.set()
        try:
            camera.stop()
        except Exception:
            pass
        road_worker.join(timeout=3.0)
        if driver_worker is not None:
            driver_worker.join(timeout=3.0)
        if not args.headless:
            cv2.destroyAllWindows()

    print(f"Frames shown: {frame_count}", flush=True)
    print("Integrated ADAS stopped. Parking model was not loaded.", flush=True)
    return 0


if __name__ == "__main__":
    main()
