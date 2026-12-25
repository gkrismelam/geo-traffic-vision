from vision.tracking.iou import iou
import numpy as np
from vision.tracking.kalman_cv import KalmanCV

def match(track_boxes, det_boxes, min_iou=0.3):
    # track_boxes: dict  {track_id: box}
    # det_boxes:   list  [box, box, ...]

    # Score every pair keep only the good ones
    pairs = []
    for tid, tbox in track_boxes.items():
        for d, dbox in enumerate(det_boxes):
            v = iou(tbox, dbox)
            if v >= min_iou:
                pairs.append((v, tid, d))

    # Best pairs first
    pairs.sort(reverse=True)

    # Accept a pair only if neither side is taken yet
    matches = []
    used_tracks = set()
    used_dets = set()
    for v, tid, d in pairs:
        # Skip one side is already taken
        if tid in used_tracks or d in used_dets:
            continue
        matches.append((tid, d))
        used_tracks.add(tid)
        used_dets.add(d)

    # What was not used
    unmatched_tracks = [tid for tid in track_boxes if tid not in used_tracks]
    unmatched_dets = [d for d in range(len(det_boxes)) if d not in used_dets]
    return matches, unmatched_tracks, unmatched_dets

def to_cxcywh(box):
    x1, y1, x2, y2 = box
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1])

def to_xyxy(c):
    cx, cy, w, h = c
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h /2])

MAX_MISSED = 15
MIN_HITS = 3

def visible(tracks):
    # Not seen this frame so skips tracks that are missed or not yet confirmed
    return {tid: t for tid, t in tracks.items() if t["missed"] == 0 and t["hits"] >= MIN_HITS}

def update(tracks, next_id, high_boxes, low_boxes, high_confs, low_confs, finished):
    # tracks: {track_id: {"box": box, "missed": 0}}
    # returns the new next_id
    
    # Every track gets moved forward one frame
    for t in tracks.values():
        for kf in t["kfs"]:
            kf.predict()
            
    # Give match() the boxes in the shape it expects
    # Where the filter thinks each car is now
    track_boxes = {tid: to_xyxy([kf.x[0] for kf in t["kfs"]]) for tid, t in tracks.items()}
    # Compare with the detections
    matches1, left_tracks, new_dets = match(track_boxes, high_boxes)
    
    # Matched the object moved so remember its new position
    # Strong boxes vs all tracks
    for tid, d in matches1:
        t = tracks[tid]
        for kf, z in zip(t["kfs"], to_cxcywh(high_boxes[d])):
            kf.update(z)
        t["box"] = high_boxes[d]
        t["conf"] = high_confs[d]
        t["missed"] = 0
        t["hits"] += 1

    left_boxes = {tid: track_boxes[tid] for tid in left_tracks}
    # Weak boxes vs the tracks pass 1 couldn't match
    matches2, still_missing, _ = match(left_boxes, low_boxes, min_iou=0.5)
    for tid, d in matches2:
        t = tracks[tid]
        for kf, z in zip(t["kfs"], to_cxcywh(low_boxes[d])):
            kf.update(z)
        t["box"] = low_boxes[d]
        t["conf"] = low_confs[d]
        t["missed"] = 0
        t["hits"] += 1

    # Not seen this frame count it, give up after too many
    for tid in still_missing:
        tracks[tid]["missed"] += 1
        t = tracks[tid]
        tentative = t["hits"] < MIN_HITS
        if t["missed"] > MAX_MISSED or (tentative and t["missed"] > 0):
            finished.append(tracks[tid]["hits"])
            del tracks[tid]

    # New objects get new IDs
    for d in new_dets:
        # New tracks get filters
        tracks[next_id] = {"box": high_boxes[d],
                           "conf": high_confs[d], 
                           "missed": 0, 
                           "hits": 1, 
                           "kfs": [KalmanCV(z0=v, R=9.0, q=0.1) for v in to_cxcywh(high_boxes[d])]
                        }
        next_id += 1

    return next_id

# Tests

if __name__ == "__main__":

    def as_array(dets):
        return np.array(dets, dtype=float).reshape(-1, 4)

    def confs_for(boxes):
        return np.full(len(boxes), 0.9)
    
    # car 1 & car 2
    tracks = {1: (0, 0, 10, 10), 2: (100, 0, 110, 10)}
    # det 0: car 2 moved 1 px & det 1: car 1 moved 1 px & det 2: a brand-new car
    dets = [(101, 0, 111, 10), (1, 0, 11, 10), (500, 500, 510, 510)]
    print(match(tracks, dets))

    tracks = {1: (0, 0, 10, 10), 2: (4, 0, 14, 10)}
    dets = [(1, 0, 11, 10)]
    print(match(tracks, dets))

    tracks = {}
    next_id = 1
    finished = []
    # frame 1 two cars appear & frame 2 car 2 not detected (flicker) & frame 3 car 2 is back
    frames = [[(0, 0, 10, 10), (100, 0, 110, 10)], [(2, 0, 12, 10)], [(4, 0, 14, 10), (102, 0, 112, 10)]]
    for i, dets in enumerate(frames, start=1):
        next_id = update(tracks, next_id, as_array(dets), as_array([]), confs_for(dets), confs_for([]), finished)
        print(f"ids = {list(tracks)}")

    # moving car missed for 2 frames

    tracks, next_id, finished = {}, 1, []
    frames = [[(0, 0, 10, 10)], [(4, 0, 14, 10)], [(8, 0, 18, 10)], [], [], [(20, 0, 30, 10)]]
    for i, dets in enumerate(frames, start=1):
        next_id = update(tracks, next_id, as_array(dets), as_array([]), confs_for(dets), confs_for([]), finished)
        print(f"moving frame {i}: ids={list(tracks)}")
    
    tracks, next_id, finished = {}, 1, []
    high = [[(0, 0, 10, 10)], [(4, 0, 14, 10)], [(8, 0, 18, 10)], [], []]
    low  = [[], [], [], [(12, 0, 22, 10), (300, 300, 310, 310)], [(16, 0, 26, 10)]]
    for i, (h, l) in enumerate(zip(high, low), start=1):
        next_id = update(tracks, next_id, as_array(dets), as_array([]), confs_for(dets), confs_for([]), finished)
        print(f"bytetrack frame {i}: ids={list(tracks)} missed={[t['missed'] for t in tracks.values()]}")