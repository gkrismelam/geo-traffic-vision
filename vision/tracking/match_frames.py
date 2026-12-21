from iou import iou
import cv2
from ultralytics import YOLO

video_path = "datasets/videos/TestDroneTraffic.mp4"
stream = cv2.VideoCapture(video_path)

if not stream.isOpened():
    raise RuntimeError(f"Error: Could not open video at '{video_path}'. Check the file path or codec.")

# Saves frame 300 and frame 301

gap = 1
start = 300
stream.set(cv2.CAP_PROP_POS_FRAMES, start)
ok_a, frame_a = stream.read()
for _ in range(gap - 1):
    stream.grab()
ok_b, frame_b = stream.read()

if not ok_a:
    raise RuntimeError(f"could not read frame {start}")
if not ok_b:
    raise RuntimeError(f"could not read frame {start + gap}")

stream.release()

# Loads model = YOLO("yolo26s.pt")

model = YOLO("yolo26s.pt")

# Finds all boxes

def detect(model, frame):
    result = model(frame, imgsz=1920, verbose=False)[0]
    # Array of [x1, y1, x2, y2] rows
    return result.boxes.xyxy.cpu().numpy()

boxes_a = detect(model, frame_a)
boxes_b = detect(model, frame_b)

for i, box_a in enumerate(boxes_a):
    best_iou = 0.0
    # -1 means "no partner found"
    best_j = -1
    for j, box_b in enumerate(boxes_b):
        v = iou(box_a, box_b)
        if v > best_iou:
            best_iou = v
            best_j = j
    print(f"A[{i}] -> B[{best_j}]  IoU = {best_iou:.3f}")