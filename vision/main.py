import cv2
from ultralytics import YOLO
import time
from vision.tracking.matching import update, MIN_HITS
from collections import Counter
from vision.detection.detect_tiled import detect_tiled
from vision.detection.detect import detect
import os

def main():
    os.makedirs("output", exist_ok=True)
    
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

    # (width, height), half of 4K to keep the file small
    out_size = (1920, 1080)
    writer = cv2.VideoWriter("output/annotated.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, out_size)

    t0 = time.perf_counter()

    tracks = {}
    next_id = 1
    finished = []

    HIGH = 0.5
    USE_TILES = False

    frame_idx = 0
    while True:
        ok, frame = stream.read()
        if not ok:
            break
        
        if frame_idx % 50 == 0:
            timestamp = stream.get(cv2.CAP_PROP_POS_MSEC)
            print(f"frame {frame_idx}: shape={frame.shape} dtype={frame.dtype} t={timestamp:.1f} ms")

        if USE_TILES:
            boxes, confs = detect_tiled(model, frame)
        else:
            boxes, confs = detect(model, frame)
        
        high_boxes = boxes[confs >= HIGH]
        low_boxes = boxes[confs < HIGH]
        
        next_id = update(tracks, next_id, high_boxes, low_boxes, finished)

        for tid, t in tracks.items():
            # Not seen this frame so don't draw a stale box
            if t["missed"] > 0 or t["hits"] < MIN_HITS:
                continue
            x1, y1, x2, y2 = map(int, t["box"])
            # Changes color for if car changes color so its ID also changes
            color = ((tid * 37) % 256, (tid * 91) % 256, (tid * 173) % 256)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
            cv2.putText(frame, f"#{tid}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

        small = cv2.resize(frame, out_size)
        writer.write(small)

        cv2.imshow("video", small)
        
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        frame_idx += 1

    elapsed = time.perf_counter() - t0
    print(f"took {elapsed:.2f} s")
    print(f"fps {frame_idx/elapsed:.2f}")
    print(next_id - 1)

    all_hits = finished + [t["hits"] for t in tracks.values()]
    short = sum(1 for h in all_hits if h <= 3)
    print(f"{len(all_hits)} tracks total, {short} lived 3 frames or less")

    counts = Counter(all_hits)
    for frames_alive in range(1, 11):
        print(f"lived {frames_alive:2d} frames: {counts[frames_alive]} tracks")
    print(f"lived over 100 frames: {sum(1 for h in all_hits if h > 100)} tracks")

    confirmed = [h for h in all_hits if h >= 3]
    print(f"confirmed tracks: {len(confirmed)}")

    writer.release()
    stream.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()