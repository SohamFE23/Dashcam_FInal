"""
Live number-plate detection + OCR module for the Raspberry Pi Dashcam.

Adapted from final.ipynb:
- Ultralytics YOLO plate detector
- EasyOCR (English, CPU)
- Three crop variants: grayscale, adaptive threshold, sharpened
- Indian registration-pattern correction with unresolved-character reporting
- Optional 2x2 overlapping tiles and global NMS for small/distant plates

This module DOES NOT open a camera. Pass the existing road-camera BGR frame
to process_frame(frame). That lets lane, traffic-light and number-plate
modules share the same road-camera capture.
"""

from __future__ import annotations

from collections import Counter, deque
from pathlib import Path
from typing import Any, Optional
import re
import time

import cv2
import numpy as np


PLATE_CHARSET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

DIGIT_TO_LETTER = {
    "0": "O", "1": "I", "5": "S", "8": "B", "6": "G",
    "2": "Z", "4": "A", "3": "B", "9": "G", "7": "T",
}
LETTER_TO_DIGIT = {
    "O": "0", "I": "1", "S": "5", "B": "8", "G": "6",
    "Z": "2", "D": "0", "A": "4", "T": "7", "Q": "0",
}


def preprocess_plate(plate_crop: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Create the same three OCR variants used by the final notebook cell."""
    if plate_crop is None or plate_crop.size == 0:
        return []

    gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if h <= 0 or w <= 0:
        return []

    # Notebook upscale target: approximately 300 pixels high.
    scale = max(1, 300 // h)
    gray = cv2.resize(
        gray, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC
    )

    variants: list[tuple[str, np.ndarray]] = [("gray", gray)]

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    denoised = cv2.bilateralFilter(enhanced, 9, 75, 75)
    threshold = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        15,
    )
    variants.append(("thresh", threshold))

    kernel = np.array(
        [[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32
    )
    sharpened = cv2.filter2D(enhanced, -1, kernel)
    variants.append(("sharpened", sharpened))
    return variants


def correct_against_template(text: str):
    """
    Fit text to the notebook's Indian plate template:
    LL D{1,2} LL{1,2} DDDD.

    Returns (corrected_text, correction_cost, unresolved_positions).
    An unresolved position is retained, not silently guessed.
    """
    text = re.sub(r"[^A-Z0-9]", "", text.upper())
    best_result, best_cost, best_unresolved = None, 999, []

    for rto_len in (1, 2):
        for series_len in (1, 2):
            total_len = 2 + rto_len + series_len + 4
            if len(text) != total_len:
                continue

            template = "L" * 2 + "D" * rto_len + "L" * series_len + "D" * 4
            corrected: list[str] = []
            cost = 0
            unresolved: list[int] = []

            for position, (char, expected) in enumerate(zip(text, template)):
                if expected == "L" and char.isdigit():
                    mapped = DIGIT_TO_LETTER.get(char)
                    if mapped:
                        corrected.append(mapped)
                        cost += 1
                    else:
                        corrected.append(char)
                        cost += 3
                        unresolved.append(position)
                elif expected == "D" and char.isalpha():
                    mapped = LETTER_TO_DIGIT.get(char)
                    if mapped:
                        corrected.append(mapped)
                        cost += 1
                    else:
                        corrected.append(char)
                        cost += 3
                        unresolved.append(position)
                else:
                    corrected.append(char)

            candidate = "".join(corrected)
            if len(candidate) == total_len and cost < best_cost:
                best_result = candidate
                best_cost = cost
                best_unresolved = unresolved

    return best_result, best_cost, best_unresolved


def _box_iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    intersection = iw * ih
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def _global_nms(detections: list[dict], iou_threshold: float):
    """Merge duplicate detections from the full-frame and tile passes."""
    ordered = sorted(
        detections,
        key=lambda item: item["detection_confidence"],
        reverse=True,
    )
    kept: list[dict] = []
    for candidate in ordered:
        if all(
            _box_iou(candidate["bbox"], accepted["bbox"]) < iou_threshold
            for accepted in kept
        ):
            kept.append(candidate)
    return kept


class NumberPlateRecognizer:
    """
    Number-plate detection/OCR for a shared road-camera stream.

    Typical use:
        plates = NumberPlateRecognizer(
            model_path="number_plate/weights/numberplate_best.pt"
        )
        ...
        plate_events = plates.process_frame(road_frame_bgr, frame_index)
        plates.draw(road_frame_bgr, plate_events)

    process_frame returns [] on frames skipped by frame_interval. It performs
    detector inference and OCR only on scheduled frames to limit Pi 4 CPU use.
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        confidence: float = 0.15,
        imgsz: int = 960,
        iou: float = 0.45,
        frame_interval: int = 15,
        use_tiling: bool = False,
        max_plates_per_frame: int = 2,
        history_size: int = 4,
        stable_votes: int = 2,
        track_ttl_seconds: float = 4.0,
        device: str = "cpu",
        yolo_model=None,
        ocr_reader=None,
        verbose: bool = False,
    ):
        if frame_interval < 1:
            raise ValueError("frame_interval must be >= 1")
        if max_plates_per_frame < 1:
            raise ValueError("max_plates_per_frame must be >= 1")
        if not (0.0 <= confidence <= 1.0):
            raise ValueError("confidence must be between 0 and 1")

        self.model_path = Path(model_path).expanduser()
        self.confidence = float(confidence)
        self.imgsz = int(imgsz)
        self.iou = float(iou)
        self.frame_interval = int(frame_interval)
        self.use_tiling = bool(use_tiling)
        self.max_plates_per_frame = int(max_plates_per_frame)
        self.history_size = int(history_size)
        self.stable_votes = int(stable_votes)
        self.track_ttl_seconds = float(track_ttl_seconds)
        self.device = device
        self.verbose = verbose

        if yolo_model is None:
            if not self.model_path.is_file():
                raise FileNotFoundError(
                    f"Number-plate weights not found: {self.model_path}"
                )
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise RuntimeError(
                    "Ultralytics is required for number-plate detection. "
                    "Install it in the Dashcam venv."
                ) from exc
            self.model = YOLO(str(self.model_path))
        else:
            self.model = yolo_model

        if ocr_reader is None:
            try:
                import easyocr
            except ImportError as exc:
                raise RuntimeError(
                    "EasyOCR is missing. Install EasyOCR in the Dashcam venv; "
                    "its English recognition weights are downloaded on first use."
                ) from exc
            self.reader = easyocr.Reader(["en"], gpu=False)
        else:
            self.reader = ocr_reader

        self._frame_counter = 0
        self._track_counter = 0
        self._tracks: dict[int, dict[str, Any]] = {}
        self.last_results: list[dict[str, Any]] = []
        self.last_inference_seconds = 0.0

    def _predict_region(self, image: np.ndarray, offset_x: int, offset_y: int):
        result = self.model.predict(
            source=image,
            conf=self.confidence,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )[0]

        detections: list[dict[str, Any]] = []
        if result.boxes is None:
            return detections

        height, width = image.shape[:2]
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            x1 = max(0, min(width, int(x1)))
            y1 = max(0, min(height, int(y1)))
            x2 = max(0, min(width, int(x2)))
            y2 = max(0, min(height, int(y2)))
            if x2 <= x1 or y2 <= y1:
                continue

            detections.append({
                "bbox": (
                    x1 + offset_x,
                    y1 + offset_y,
                    x2 + offset_x,
                    y2 + offset_y,
                ),
                "detection_confidence": float(box.conf[0]),
            })
        return detections

    def _detect(self, frame: np.ndarray):
        height, width = frame.shape[:2]
        detections = self._predict_region(frame, 0, 0)

        if self.use_tiling:
            # Same 2x2 grid with 20% overlap used by the notebook's final cell.
            overlap = 0.20
            tile_h = max(1, int((height / 2) * (1 + overlap)))
            tile_w = max(1, int((width / 2) * (1 + overlap)))

            for row in range(2):
                for col in range(2):
                    y0 = int(row * height / 2)
                    x0 = int(col * width / 2)
                    tile = frame[
                        y0:min(y0 + tile_h, height),
                        x0:min(x0 + tile_w, width),
                    ]
                    if tile.size:
                        detections.extend(self._predict_region(tile, x0, y0))

        return _global_nms(detections, self.iou)

    def _read_plate(self, crop: np.ndarray):
        candidates: list[tuple[str, float, str]] = []

        for variant_name, variant_image in preprocess_plate(crop):
            results = self.reader.readtext(
                variant_image,
                allowlist=PLATE_CHARSET,
                detail=1,
                paragraph=False,
            )
            for _bbox, text, confidence in results:
                cleaned = re.sub(r"[^A-Z0-9]", "", text.upper())
                if cleaned:
                    candidates.append(
                        (cleaned, float(confidence), variant_name)
                    )

        if not candidates:
            return None, 0.0, [], False, []

        scored = []
        for text, confidence, variant in candidates:
            corrected, cost, unresolved = correct_against_template(text)
            if corrected:
                scored.append(
                    (corrected, confidence, cost, unresolved, variant)
                )

        if scored:
            best = min(scored, key=lambda item: (item[2], -item[1]))
            text, confidence, _cost, unresolved, _variant = best
            return text, confidence, unresolved, True, candidates

        # Preserve the notebook fallback: return the strongest raw OCR read
        # when no candidate matches the expected Indian plate length/template.
        text, confidence, _variant = max(candidates, key=lambda item: item[1])
        return text, confidence, [], False, candidates

    @staticmethod
    def _center_distance(a, b) -> float:
        acx, acy = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
        bcx, bcy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        diagonal = max(
            1.0,
            (((a[2] - a[0]) ** 2 + (a[3] - a[1]) ** 2) ** 0.5),
            (((b[2] - b[0]) ** 2 + (b[3] - b[1]) ** 2) ** 0.5),
        )
        return (((acx - bcx) ** 2 + (acy - bcy) ** 2) ** 0.5) / diagonal

    def _match_track(self, bbox, now: float):
        best_id, best_score = None, -1.0
        for track_id, track in self._tracks.items():
            if now - track["last_seen"] > self.track_ttl_seconds:
                continue
            old_box = track["bbox"]
            overlap = _box_iou(bbox, old_box)
            proximity = self._center_distance(bbox, old_box)
            # IoU is preferred; centre distance handles small box movement.
            if overlap >= 0.10:
                score = overlap
            elif proximity <= 0.65:
                score = 0.10 - proximity * 0.10
            else:
                score = -1.0
            if score > best_score:
                best_id, best_score = track_id, score

        if best_id is not None and best_score >= 0:
            return best_id

        self._track_counter += 1
        track_id = self._track_counter
        self._tracks[track_id] = {
            "bbox": bbox,
            "last_seen": now,
            "reads": deque(maxlen=self.history_size),
        }
        return track_id

    def _update_track(self, detection: dict, now: float):
        bbox = detection["bbox"]
        track_id = self._match_track(bbox, now)
        track = self._tracks[track_id]
        track["bbox"] = bbox
        track["last_seen"] = now

        text = detection.get("text")
        if text:
            track["reads"].append({
                "text": text,
                "confidence": detection["ocr_confidence"],
                "format_matched": detection["format_matched"],
                "unresolved": detection["unresolved"],
            })

        if track["reads"]:
            counts = Counter(read["text"] for read in track["reads"])
            voted_text, votes = counts.most_common(1)[0]
            matching = [r for r in track["reads"] if r["text"] == voted_text]
            best_read = max(matching, key=lambda r: r["confidence"])
            detection["text"] = voted_text
            detection["ocr_confidence"] = best_read["confidence"]
            detection["format_matched"] = best_read["format_matched"]
            detection["unresolved"] = best_read["unresolved"]
            detection["track_id"] = track_id
            detection["stable"] = votes >= self.stable_votes
            detection["votes"] = votes
        else:
            detection["track_id"] = track_id
            detection["stable"] = False
            detection["votes"] = 0

        return detection

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        frame_index: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        """
        Process a BGR road-camera frame.

        Returns detections only on frames where inference runs. On skipped
        frames it returns []. Read this as an event stream, not as a full
        frame-by-frame detection list.
        """
        if frame_bgr is None or not isinstance(frame_bgr, np.ndarray):
            raise ValueError("frame_bgr must be a valid OpenCV BGR image")
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("frame_bgr must have shape (height, width, 3)")

        if frame_index is None:
            self._frame_counter += 1
            current_index = self._frame_counter
        else:
            current_index = int(frame_index)
            self._frame_counter = max(self._frame_counter, current_index)

        if current_index % self.frame_interval != 0:
            return []

        start = time.perf_counter()
        detections = self._detect(frame_bgr)
        detections.sort(
            key=lambda item: item["detection_confidence"], reverse=True
        )
        detections = detections[:self.max_plates_per_frame]

        now = time.monotonic()
        frame_h, frame_w = frame_bgr.shape[:2]
        results: list[dict[str, Any]] = []

        for detection in detections:
            x1, y1, x2, y2 = detection["bbox"]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(frame_w, x2), min(frame_h, y2)
            crop = frame_bgr[y1:y2, x1:x2]

            # Skip tiny crops that cannot contain readable plate characters.
            if crop.size == 0 or crop.shape[0] < 8 or crop.shape[1] < 24:
                detection.update({
                    "text": None,
                    "ocr_confidence": 0.0,
                    "unresolved": [],
                    "format_matched": False,
                    "ocr_skipped": True,
                })
            else:
                text, ocr_conf, unresolved, format_matched, candidates = (
                    self._read_plate(crop)
                )
                detection.update({
                    "text": text,
                    "ocr_confidence": ocr_conf,
                    "unresolved": unresolved,
                    "format_matched": format_matched,
                    "ocr_skipped": False,
                    "candidate_count": len(candidates),
                })

            detection["frame_index"] = current_index
            results.append(self._update_track(detection, now))

        # Expire old tracks to bound memory.
        expired = [
            track_id for track_id, track in self._tracks.items()
            if now - track["last_seen"] > self.track_ttl_seconds
        ]
        for track_id in expired:
            del self._tracks[track_id]

        self.last_inference_seconds = time.perf_counter() - start
        self.last_results = results
        return results

    @staticmethod
    def draw(frame_bgr: np.ndarray, results: list[dict[str, Any]]):
        """Draw fresh plate detections on the caller's existing frame."""
        for item in results:
            x1, y1, x2, y2 = item["bbox"]
            text = item.get("text") or "plate unreadable"
            if item.get("unresolved"):
                text += " (?)"
            if item.get("stable"):
                text += f" [{item['votes']}]"

            color = (0, 200, 0) if item.get("stable") else (0, 165, 255)
            cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame_bgr,
                text,
                (x1, max(22, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )
        return frame_bgr

    def get_recent_plates(self) -> list[dict[str, Any]]:
        """Return latest vote summary for currently active plate tracks."""
        now = time.monotonic()
        recent = []
        for track_id, track in self._tracks.items():
            if now - track["last_seen"] > self.track_ttl_seconds:
                continue
            reads = list(track["reads"])
            if not reads:
                continue
            counts = Counter(read["text"] for read in reads)
            text, votes = counts.most_common(1)[0]
            recent.append({
                "track_id": track_id,
                "text": text,
                "votes": votes,
                "stable": votes >= self.stable_votes,
                "bbox": track["bbox"],
            })
        return recent
