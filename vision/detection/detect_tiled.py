import cv2
from ultralytics import YOLO
import numpy as np

# Function that returns start positions along one axis

def tile_origins(length, tile, overlap):
    if length <= tile:
        return [0]

    step = int(tile * (1 - overlap))

    origins = []
    pos = 0

    while pos + tile < length:
        origins.append(pos)
        pos += step

    origins.append(length - tile)
    return origins

if __name__ == "__main__":
    # [0, 1024, 2048, 2560]
    print(tile_origins(3840, 1280, 0.2))
    # [0, 880]
    print(tile_origins(2160, 1280, 0.2))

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

# Cuts the tiles

# Shape is (height, width, 3); [:2] takes the first two
h, w = frame.shape[:2]
# Tile size
T = 1280

tiles, offsets = [], []
for y in tile_origins(h, T, 0.2):
    for x in tile_origins(w, T, 0.2):
        tiles.append(frame[y:y + T, x:x + T])
        offsets.append((x, y))

if __name__ == "__main__":
    # 8
    print(len(tiles), "tiles")
    # Every one should be (1280, 1280, 3)
    print([t.shape for t in tiles])
    # (x, y) of each tile's top-left corner
    print(offsets)

results = model(tiles, imgsz=T, classes=[2, 5, 7], conf=0.1, verbose=False)

all_boxes = []
all_confs = []

for result, (ox, oy) in zip(results, offsets):
    # Boxes in tile coordinates
    xyxy = result.boxes.xyxy.cpu().numpy()
    conf = result.boxes.conf.cpu().numpy()
    # x1 and x2 move right by the tile's x
    xyxy[:, [0, 2]] += ox
    # y1 and y2 move down by the tile's y
    xyxy[:, [1, 3]] += oy
    all_boxes.append(xyxy)
    all_confs.append(conf)

# Array (N, 4) for the whole frame
boxes = np.concatenate(all_boxes)
confs = np.concatenate(all_confs)

# Temporary copy of IOU function
def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:

    x_left = max(a[0], b[0])
    y_top = max(a[1], b[1])
    x_right = min(a[2], b[2])
    y_bottom = min(a[3], b[3])

    width = max(0, x_right - x_left)
    height = max(0, y_bottom - y_top)
    overlap_area = width * height

    rect_a_area = (a[2] - a[0]) * (a[3] - a[1])
    rect_b_area = (b[2] - b[0]) * (b[3] - b[1])

    union_area = float(rect_a_area + rect_b_area - overlap_area)
    return overlap_area / union_area

def nms(boxes, confs, iou_thresh = 0.5):
    order = list(np.argsort(-confs))
    keep = []
    while order:
        best = order.pop(0)
        keep.append(best)
        # Remove every remaining box that overlaps best too much (duplicate)
        order = [i for i in order if iou(boxes[best], boxes[i]) <= iou_thresh]
    
    return keep

if __name__ == "__main__":
    test_boxes = np.array([(100, 50, 140, 70), (101, 50, 141, 70), (500, 300, 540, 320)], dtype=float)
    test_confs = np.array([0.90, 0.80, 0.70])
    # [0, 2]
    print(nms(test_boxes, test_confs))

print("before NMS: ", len(boxes))
keep = nms(boxes, confs)
boxes, confs = boxes[keep], confs[keep]
print("after NMS", len(boxes))