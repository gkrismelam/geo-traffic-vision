# Finds all boxes

# COCO: car, bus, truck
VEHICLE_CLASSES = [2, 5, 7]

def detect(model, imgsz, frame):
    result = model(frame, classes=VEHICLE_CLASSES, conf= 0.1, imgsz=imgsz, verbose=False)[0]
    # Array of [x1, y1, x2, y2] rows
    boxes = result.boxes
    return boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy()