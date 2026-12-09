# Number-plate module for the Raspberry Pi Dashcam

This package is adapted from the uploaded `final.ipynb` and its YOLO checkpoint.

## Files

- `number_plate_module.py`: live-frame detector and OCR module.
- `weights/numberplate_best.pt`: uploaded YOLOv8 plate detector.

## Notebook logic retained

- YOLO plate detector with confidence threshold 0.15 and NMS IoU 0.45 by default.
- Optional 2x2 overlapping tiling (disabled by default for Raspberry Pi 4 CPU load).
- EasyOCR English reader, CPU mode.
- Three plate-crop variants: grayscale, adaptive threshold, and sharpened.
- The notebook's Indian plate-template correction and unresolved-position reporting.
- PaddleOCR and EDSR super-resolution are not enabled because the final notebook cell sets both flags to false.

## Install

Use the existing Dashcam virtual environment. First check whether EasyOCR is already present:

```bash
cd ~/Dashcam
./venv/bin/python -m pip show easyocr
```

If it is not installed, install it in that environment:

```bash
./venv/bin/python -m pip install easyocr
```

EasyOCR may download its English recognition model the first time the reader is created. Do that once while the Pi has internet access; subsequent inference can use the cached model offline.

After installation, run the package smoke test:

```bash
./venv/bin/python number_plate/check_number_plate.py
```

This verifies loading and a dummy-frame cycle; it does not measure recognition accuracy.

## Shared-camera integration

The module deliberately does not open `/dev/video*` or create a second Picamera2 instance. Call it with the BGR frame already captured by the road-facing camera.

```python
from number_plate.number_plate_module import NumberPlateRecognizer

plate_reader = NumberPlateRecognizer(
    model_path="number_plate/weights/numberplate_best.pt",
    confidence=0.15,
    imgsz=960,
    frame_interval=15,
    use_tiling=False,
    max_plates_per_frame=2,
)

# Inside the existing road-camera loop:
plate_events = plate_reader.process_frame(road_frame_bgr, frame_index)
plate_reader.draw(road_frame_bgr, plate_events)

for plate in plate_events:
    if plate["text"]:
        print(
            plate["text"],
            "stable=", plate["stable"],
            "det=", round(plate["detection_confidence"], 2),
            "ocr=", round(plate["ocr_confidence"], 2),
        )
```

`road_frame_bgr` must be the same OpenCV BGR frame used by the other road-facing modules.

## Raspberry Pi tuning

Start with the defaults above: one whole-frame detector pass every 15 frames, 960-pixel inference size, at most two OCR crops per selected frame. These are conservative starting settings, not benchmarked performance claims.

If distant plates are missed, test `imgsz=1280` and/or `use_tiling=True` on recorded frames first. Tiling performs up to five detector passes on each selected frame and is likely to cost substantially more CPU time.

The module returns `[]` on frames where it skips detection. It returns fresh detection/OCR results on scheduled frames. It does not make decisions, store plate logs, or claim a plate is legally verified. The `stable` flag means the same OCR text was observed repeatedly for an associated box; it is not proof that the text is correct.
