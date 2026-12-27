# Finds all boxes

# Replaces VEHICLE_CLASSES
VEHICLE_NAMES = {"car", "van", "truck", "bus"}

def vehicle_class_ids(model):
    return [i for i, name in model.names.items() if name in VEHICLE_NAMES]

def detect(model, classes, imgsz, frame):
    result = model(frame, classes=classes, conf= 0.1, imgsz=imgsz, verbose=False)[0]
    # Array of [x1, y1, x2, y2] rows
    boxes = result.boxes
    return boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy()