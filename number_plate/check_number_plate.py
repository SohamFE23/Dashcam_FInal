from pathlib import Path
import cv2
import numpy as np

from number_plate.number_plate_module import NumberPlateRecognizer

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "weights" / "numberplate_best.pt"

recognizer = NumberPlateRecognizer(
    model_path=MODEL,
    confidence=0.15,
    imgsz=640,
    frame_interval=1,
    use_tiling=False,
    max_plates_per_frame=1,
)

# A blank frame verifies that both the detector and OCR reader initialize
# and that the complete module can run once. It is not an accuracy test.
frame = np.zeros((480, 640, 3), dtype=np.uint8)
results = recognizer.process_frame(frame, frame_index=1)

print("YOLO task:", getattr(recognizer.model, "task", "unknown"))
print("YOLO classes:", getattr(recognizer.model, "names", "unknown"))
print("One dummy-frame cycle completed.")
print("Detections on blank frame:", len(results))
print("Number-plate module smoke test: PASS")
