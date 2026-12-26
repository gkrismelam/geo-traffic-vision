from ultralytics import YOLO

def main():
    # Start from the COCO weights
    model = YOLO("yolo26s.pt")
    model.train(
        data="VisDrone.yaml",
        # One full pass over the data
        epochs=1,
        # Only 10% of the training images to test
        fraction=0.1,
        imgsz=640,
        # Images per step
        batch=8,
        # Background processes that load images
        workers=2,
        name="sanity",
    )

if __name__ == "__main__":
    main()