import cv2
from ultralytics import YOLO
from collections import Counter
import time

video_path = "datasets/videos/TestDroneTraffic.mp4"
stream = cv2.VideoCapture(video_path)

if not stream.isOpened():
    raise RuntimeError(f"Error: Could not open video at '{video_path}'. Check the file path or codec.")

# Jumps straight to frame 300, reads that one frame, and releases the video.

stream.set(cv2.CAP_PROP_POS_FRAMES, 300)

ok, frame = stream.read()
stream.release()
if not ok:
    raise RuntimeError("could not read frame 300")

# Loads model = YOLO("yolo26s.pt")

model = YOLO("yolo26s.pt")

# Explores result of YOLO at that frame

result = model(frame)[0]

print(model.names)
boxes = result.boxes
print(len(boxes))
print(boxes.xyxy)
print(boxes.conf)
print(boxes.cls)

# For each box, prints the class name, the confidence and the four corner coordinates

xyxy = boxes.xyxy.cpu().numpy()
conf = boxes.conf.cpu().numpy()
cls = boxes.cls.cpu().numpy().astype(int)

for (x1, y1, x2, y2), c, k in zip(xyxy, conf, cls):
    name = model.names[k]            # use model.names and k
    print(f"{name:10s} {c:.2f}  ({x1:.0f}, {y1:.0f}) -> ({x2:.0f}, {y2:.0f})")

# Counts the detections per class at the end

count_list = [model.names[k] for k in cls]
print(count_list)
print(Counter(count_list))

# Runs the same frame with imgsz=640, 1280 and 1920, and times each run with time.perf_counter()

for size in [640, 1280, 1920]:
    t0 = time.perf_counter()
    result = model(frame, imgsz=size)[0]
    elapsed = time.perf_counter() - t0
    print(f"took {elapsed:.2f} s")

# frame with boxes drawn, a NumPy array
vis = result.plot()
# 40% size, just for viewing
vis = cv2.resize(vis, None, fx=0.4, fy=0.4)
cv2.imshow("yolo", vis)
# wait until a key is pressed
cv2.waitKey(0)
cv2.destroyAllWindows()