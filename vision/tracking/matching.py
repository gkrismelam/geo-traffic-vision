from iou import iou
import numpy as np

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

MAX_MISSED = 15
MIN_HITS = 3
ALPHA = 0.3

def predict(t):
    steps = t["missed"] + 1
    return t["box"] + t["vel"] * steps

def update(tracks, next_id, det_boxes, finished):
    # tracks: {track_id: {"box": box, "missed": 0}}  <- changed in place
    # returns the new next_id

    # Give match() the boxes in the shape it expects
    track_boxes = {tid: predict(t) for tid, t in tracks.items()}
    matches, unmatched_tracks, unmatched_dets = match(track_boxes, det_boxes)

    # Matched the object moved so remember its new position
    for tid, d in matches:
        measured = (det_boxes[d] - tracks[tid]["box"]) / (tracks[tid]["missed"] + 1)
        if tracks[tid]["hits"] < MIN_HITS:
            tracks[tid]["vel"] = measured
        else:
            tracks[tid]["vel"] = ALPHA * measured + (1 - ALPHA) * tracks[tid]["vel"]
        tracks[tid]["box"] = det_boxes[d]
        tracks[tid]["missed"] = 0
        tracks[tid]["hits"] += 1

    # Not seen this frame count it, give up after too many
    for tid in unmatched_tracks:
        tracks[tid]["missed"] += 1
        t = tracks[tid]
        tentative = t["hits"] < MIN_HITS
        if t["missed"] > MAX_MISSED or (tentative and t["missed"] > 0):
            finished.append(tracks[tid]["hits"])
            del tracks[tid]

    # New objects get new IDs
    for d in unmatched_dets:
        tracks[next_id] = {"box": det_boxes[d], "missed": 0, "hits": 1, "vel": np.zeros(4)}
        next_id += 1

    return next_id

# Tests

if __name__ == "__main__":

    def as_array(dets):
        return np.array(dets, dtype=float).reshape(-1, 4)
    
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
        next_id = update(tracks, next_id, as_array(dets), finished)
        print(f"frame {i}: {tracks}")

    # moving car missed for 2 frames

    tracks, next_id, finished = {}, 1, []
    frames = [[(0, 0, 10, 10)], [(4, 0, 14, 10)], [(8, 0, 18, 10)], [], [], [(20, 0, 30, 10)]]
    for i, dets in enumerate(frames, start=1):
        next_id = update(tracks, next_id, as_array(dets), finished)
        print(f"moving frame {i}: ids={list(tracks)}")