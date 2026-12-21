import cv2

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

frame_idx = 0
while True:
    ok, frame = stream.read()
    if not ok:
        break

    if frame_idx % 30 == 0:
        timestamp = stream.get(cv2.CAP_PROP_POS_MSEC)
        print(f"frame {frame_idx}: shape={frame.shape} dtype={frame.dtype} t={timestamp:.1f} ms")
        
    cv2.imshow("video", frame)
    
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
    frame_idx += 1

stream.release()
cv2.destroyAllWindows()