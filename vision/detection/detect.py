# Finds all boxes

def detect(model, frame):
    result = model(frame, classes=[2, 5, 7], conf= 0.1, imgsz=1920, verbose=False)[0]
    # Array of [x1, y1, x2, y2] rows
    boxes = result.boxes
    return boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy()