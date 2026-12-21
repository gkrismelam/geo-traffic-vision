import cv2
from ultralytics import YOLO
import time

video_path = "datasets/videos/TestDroneTraffic.mp4"

stream = cv2.VideoCapture(video_path)

if not stream.isOpened():
    raise RuntimeError(f"Error: Could not open video at '{video_path}'. Check the file path or codec.")

width = int(stream.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(stream.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = float(stream.get(cv2.CAP_PROP_FPS))
frame_count = int(stream.get(cv2.CAP_PROP_FRAME_COUNT))
print("width: " + str(width))
print("height: " + str(height))
print("fps: " + str(fps))
print("frame_count: " + str(frame_count))

model = YOLO("yolo26s.pt")

# Color dictionary for classes
COLORS = {"car": (0, 255, 0), "person": (0, 0, 255)}

# (width, height), half of 4K to keep the file small
out_size = (1920, 1080)
writer = cv2.VideoWriter("output/annotated.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, out_size)

t0 = time.perf_counter()

frame_idx = 0
while True:
    ok, frame = stream.read()
    if not ok:
        break
    
    if frame_idx % 50 == 0:
        timestamp = stream.get(cv2.CAP_PROP_POS_MSEC)
        print(f"frame {frame_idx}: shape={frame.shape} dtype={frame.dtype} t={timestamp:.1f} ms")

    result = model(frame, imgsz=1920, verbose = False)[0]
    
    boxes = result.boxes
    xyxy = boxes.xyxy.cpu().numpy()
    conf = boxes.conf.cpu().numpy()
    cls = boxes.cls.cpu().numpy().astype(int)

    for (x1, y1, x2, y2), c, k in zip(xyxy, conf, cls):
        name = model.names[k]

        color = COLORS.get(name, (255, 255, 255))

        # Draws rectangle
        x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

        # Draws class name next to rectangle
        cv2.putText(frame, f"{name} {c:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

    small = cv2.resize(frame, out_size)
    writer.write(small)

    cv2.imshow("video", small)
    
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
    frame_idx += 1

elapsed = time.perf_counter() - t0
print(f"took {elapsed:.2f} s")
print(f"fps {frame_idx/elapsed:.2f}")

writer.release()
stream.release()
cv2.destroyAllWindows()