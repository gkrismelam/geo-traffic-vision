import cv2
from ultralytics import YOLO
import numpy as np
import time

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

def detect_full(model, frame):
    r = model(frame, imgsz = 1920, classes = [2, 5, 7], conf = 0.1, verbose = False)[0]
    return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()

def detect_tiled(model, frame, T = 1280, overlap = 0.2):
    # Cuts the tiles
    # Shape is (height, width, 3); [:2] takes the first two
    h, w = frame.shape[:2]
    
    tiles, offsets = [], []
    for y in tile_origins(h, T, 0.2):
        for x in tile_origins(w, T, 0.2):
            tiles.append(frame[y:y + T, x:x + T])
            offsets.append((x, y))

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
    keep = nms(boxes, confs)
    return boxes[keep], confs[keep]
    
if __name__ == "__main__":
    # Tests
    # [0, 1024, 2048, 2560]
    print(tile_origins(3840, 1280, 0.2))
    # [0, 880]
    print(tile_origins(2160, 1280, 0.2))
    test_boxes = np.array([(100, 50, 140, 70), (101, 50, 141, 70), (500, 300, 540, 320)], dtype=float)
    # [0, 2]
    print(nms(test_boxes, np.array([0.90, 0.80, 0.70])))

    # Read frame 300 and load model
    stream = cv2.VideoCapture("datasets/videos/TestDroneTraffic.mp4")
    stream.set(cv2.CAP_PROP_POS_FRAMES, 300)
    ok, frame = stream.read()
    stream.release()
    if not ok:
        raise RuntimeError("could not read frame 300")
    model = YOLO("yolo26s.pt")

    # Comparison
    for name, fn in [("full 1920", detect_full), ("tiled 1280", detect_tiled)]:
        fn(model, frame)
        t0 = time.perf_counter()
        b, c = fn(model, frame)
        ms = (time.perf_counter() - t0) * 1000
        strong = c[c >= 0.5]
        print(f"{name:11s} all={len(c):3d}  strong={len(strong):3d}  "
              f"avg strong conf={strong.mean():.2f}  {ms:.0f} ms")

    # Drawing
    
    fb, fc = detect_full(model, frame)
    tb, tc = detect_tiled(model, frame)
    vis = frame.copy()
    for (x1, y1, x2, y2), c in zip(fb, fc):
        if c >= 0.5:
            # Green is full
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 6)
    for (x1, y1, x2, y2), c in zip(tb, tc):
        if c >= 0.5:
            # Red is tiled
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 3)
    cv2.imshow("green=full  red=tiled", cv2.resize(vis, None, fx=0.4, fy=0.4))
    cv2.waitKey(0)
    cv2.destroyAllWindows()