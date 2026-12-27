import cv2
from ultralytics import YOLO
import time
from vision.tracking.matching import update, visible
from collections import Counter
from vision.detection.detect_tiled import detect_tiled
from vision.detection.detect import detect, vehicle_class_ids
from vision.tracking.matching import MIN_HITS
import os
import csv
import argparse

def parse_args():
    p = argparse.ArgumentParser(description="Detect and track vehicles in drone video.")
    p.add_argument("--source", default="datasets/videos/TestDroneTraffic.mp4", help="input video")
    p.add_argument("--output", default="output", help="folder for annotated.mp4 and tracks.csv")
    p.add_argument("--weights", default="models/yolo26s_visdrone.pt", help="YOLO weights file")
    p.add_argument("--imgsz", type=int, default=1920, help="YOLO input size")
    p.add_argument("--high", type=float, default=0.5, help="confidence needed to START a track")
    p.add_argument("--tiles", action="store_true", help="use tiled detection")
    p.add_argument("--no-show", action="store_true", help="don't open a preview window")
    return p.parse_args()

def main(args):
    os.makedirs(args.output, exist_ok=True)
    
    video_path = args.source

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

    model = YOLO(args.weights)

    classes = vehicle_class_ids(model)
    print(f"vehicle classes: {[model.names[i] for i in classes]} -> {classes}")

    # (width, height), half of 4K to keep the file small
    out_size = (1920, 1080)
    writer = cv2.VideoWriter(os.path.join(args.output, "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, out_size)

    t0 = time.perf_counter()

    tracks = {}
    next_id = 1
    finished = []

    HIGH = args.high
    USE_TILES = args.tiles

    # Initializes csv writing
    csv_file = open(os.path.join(args.output, "tracks.csv"), "w", newline="")
    writer_csv = csv.writer(csv_file)
    writer_csv.writerow(["frame", "timestamp_ms", "track_id", "conf", "x1", "y1", "x2", "y2", "cx", "cy"])

    frame_idx = 0
    while True:
        ok, frame = stream.read()
        if not ok:
            break

        timestamp = stream.get(cv2.CAP_PROP_POS_MSEC)
        if frame_idx % 50 == 0:
            print(f"frame {frame_idx}: shape={frame.shape} dtype={frame.dtype} t={timestamp:.1f} ms")

        if USE_TILES:
            boxes, confs = detect_tiled(model, classes, frame)
        else:
            boxes, confs = detect(model, classes, args.imgsz, frame)
        
        high_boxes = boxes[confs >= HIGH]
        low_boxes = boxes[confs < HIGH]

        high_confs = confs[confs >= HIGH]
        low_confs = confs[confs < HIGH]
        
        next_id = update(tracks, next_id, high_boxes, low_boxes, high_confs, low_confs, finished)

        for tid, t in visible(tracks).items():
            
            # Writes to csv
            # Raw floats for CSV
            bx1, by1, bx2, by2 = t["box"]
            writer_csv.writerow([
                frame_idx, round(timestamp, 1), tid, round(float(t["conf"]), 3),
                # The four corners
                round(float(bx1), 1), round(float(by1), 1), round(float(bx2), 1), round(float(by2), 1),
                # The centre point
                round(float((bx1 + bx2) / 2), 1), round(float((by1 + by2) / 2), 1)
                ])

            # Ints for cv2
            x1, y1, x2, y2 = map(int, t["box"])
            
            # Changes color for if car changes color so its ID also changes
            color = ((tid * 37) % 256, (tid * 91) % 256, (tid * 173) % 256)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
            cv2.putText(frame, f"#{tid}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

        small = cv2.resize(frame, out_size)
        writer.write(small)

        if not args.no_show:
            cv2.imshow("video", small)
            
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        
        frame_idx += 1

    # Closes csv writing
    csv_file.close()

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

    confirmed = [h for h in all_hits if h >= MIN_HITS]
    print(f"confirmed tracks: {len(confirmed)}")

    writer.release()
    stream.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main(parse_args())