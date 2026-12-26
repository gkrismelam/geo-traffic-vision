from ultralytics import YOLO

def main():
    # Start from the COCO weights
    model = YOLO("yolo26s.pt")
    '''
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
        name="check",
    )
    '''
    model.train(
        data="VisDrone.yaml",
        epochs=50,
        # Small objects need pixels
        imgsz=1024,
        batch=8,
        # I5 has 6 cores
        workers=4,
        # Stops early if val mAP has not improved in 10 epochs
        patience=10,
        # Fraction and project removed
        name="visdrone_1024",
    )

if __name__ == "__main__":
    main()