Activate environment with .\.venv\Scripts\Activate.ps1.

Deactivate environment with deactivate.

## Detector
Uses YOLO26s fine-tuned on VisDrone (car/van/truck/bus), saved as `models/yolo26s_visdrone.pt` (not in git).
To recreate it: `python -m vision.detection.train_visdrone` (about 3.5 h on an RTX 3060), then copy
`runs/detect/visdrone_1024/weights/best.pt` to `models/yolo26s_visdrone.pt`.
Val mAP50: all 0.517, car 0.859, bus 0.673.