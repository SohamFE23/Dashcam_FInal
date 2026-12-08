# Integrated ADAS runner (parking excluded)

This runner combines the four requested modules while keeping the original standalone scripts unchanged.

## Modules used

1. **Lane and vehicle segmentation:** the existing native NCNN YOLO11n-seg model in `best_ncnn_model/`. It draws lane contours and object boxes from the same model pass.
2. **Traffic-light detection:** `Traffic_SIGN/traffic_sign_pi4_onnx_prod.py` with `Traffic_SIGN/best.onnx`.
3. **Number-plate detection/OCR:** `number_plate/number_plate_module.py` and the lightweight recognizer from `number_plate/number_plate_live_gui.py`, using `number_plate/weights/numberplate_best.pt`.
4. **Driver drowsiness:** the existing BlazeFace and Face Mesh ONNX models under `drowsiness_detection/face_mesh_onnx/weights/`.

The **parking model is not imported or started**.

## Camera arrangement

- Road-facing CSI camera: one `Picamera2` instance, shared by segmentation, traffic-light detection and number-plate detection.
- Driver-facing USB camera: used only for drowsiness detection. Default device is `/dev/video0`.

The driver camera must be pointed at the driver's face. A rear-facing or road-facing USB camera will not provide a meaningful drowsiness estimate.

## Expected local model files

These files are intentionally not included in the source bundle; the runner expects the model files you already installed in your project:

```text
best_ncnn_model/model.ncnn.param
best_ncnn_model/model.ncnn.bin
Traffic_SIGN/best.onnx
number_plate/weights/numberplate_best.pt
drowsiness_detection/face_mesh_onnx/weights/face_detection_short_range.onnx
drowsiness_detection/face_mesh_onnx/weights/face_mesh_Nx3x192x192.onnx
```

## Run from `~/Dashcam`

```bash
cd ~/Dashcam
QT_QPA_PLATFORM=xcb ./venv/bin/python adas_integrated.py
```

Keys: `Q` or `Esc` quits; `S` saves a manually requested screenshot.

If the driver camera is not connected, run the road models without DMS:

```bash
QT_QPA_PLATFORM=xcb ./venv/bin/python adas_integrated.py --no-dms
```

If the driver camera is a different V4L2 node:

```bash
QT_QPA_PLATFORM=xcb ./venv/bin/python adas_integrated.py --driver-device /dev/video2
```

For a first isolated check, the model branches can be disabled individually:

```bash
./venv/bin/python adas_integrated.py --no-traffic --no-plate --no-dms
./venv/bin/python adas_integrated.py --no-seg --no-plate --no-dms
```

## CPU scheduling

The road-facing models execute sequentially in one worker thread, using the newest available frame rather than building a backlog. This prevents NCNN, ONNX Runtime, PyTorch and EasyOCR from all launching road inference at the same instant. Initial intervals are intentionally modest for a Raspberry Pi 4:

- segmentation: 0.25 s
- traffic light: 0.8 s
- number plate: 2.5 s (one plate maximum; grayscale OCR is rate-limited to 2 s)
- drowsiness: 0.25 s on the separate USB camera

Tune only after recording the measured model times and checking temperatures/CPU load. For a lower-load run, increase the periods, for example `--seg-period 0.35 --traffic-period 1.2 --plate-period 3.0 --dms-period 0.35`.

## Important limitations

- The road-camera preview and model overlays are integrated, but this is not yet an ADAS decision/fusion layer. It does not calculate TTC or issue vehicle-control commands.
- Drowsiness uses an EAR threshold and time-based closed-eye persistence based on the existing ONNX face detector/mesh pipeline; camera placement and threshold still need live validation.
- Model files were excluded from the uploaded source archive. The script was syntax-checked, but actual inference and camera performance must be verified on the Pi with its local weights.
