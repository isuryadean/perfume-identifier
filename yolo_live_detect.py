"""
yolo_live_detect.py

Live webcam YOLOv8 detection: draws bounding boxes + class names on frames.

Requirements:
    pip install ultralytics opencv-contrib-python numpy

Usage:
    - Set MODEL_PATH to the path of your trained .pt file
    - Run: python yolo_live_detect.py
    - Press 'q' to quit
"""

import time
import cv2
import numpy as np
from ultralytics import YOLO

# ----------------- USER SETTINGS -----------------
MODEL_PATH = "runs/train/perfume_detector/weights/best.pt"  # <-- put your .pt path here
WEBCAM_INDEX = 0           # usually 0 for default camera
CONF_THRESHOLD = 0.25      # min confidence to show detection
IMG_SIZE = 640             # YOLO input size (can be 640)
SHOW_FPS = True
# -------------------------------------------------

def main():
    # Load model
    print(f"[INFO] Loading model from: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)  # loads the model, names are available at model.names
    print(f"[INFO] Model loaded. Classes: {model.names}")

    # Open webcam
    cap = cv2.VideoCapture(WEBCAM_INDEX)
    if not cap.isOpened():
        print("[ERROR] Could not open webcam.")
        return

    prev_time = 0
    window_name = "YOLOv8 Live Perfume Detector (press 'q' to quit)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Frame not received, exiting.")
            break

        # Run YOLO model on the frame (returns a Results object list)
        # Using model.predict with the numpy frame is supported; model() also works
        results = model(frame, imgsz=IMG_SIZE, conf=CONF_THRESHOLD, verbose=False)

        # results is a list; use first result
        r = results[0]

        # Draw instructions banner
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, 0), (w, 40), (0, 0, 0), -1)
        cv2.putText(frame, "Press 'q' to quit", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)

        # If there are boxes, extract them and draw
        if hasattr(r, "boxes") and r.boxes is not None and len(r.boxes) > 0:
            # get xyxy, confidences, class indices (as numpy arrays)
            xyxy = r.boxes.xyxy.cpu().numpy()     # (n,4)
            confs = r.boxes.conf.cpu().numpy()    # (n,)
            clses = r.boxes.cls.cpu().numpy().astype(int)  # (n,)

            # draw each detected box
            for i, box in enumerate(xyxy):
                x1, y1, x2, y2 = map(int, box)
                conf = float(confs[i])
                cls_id = int(clses[i])
                label = model.names.get(cls_id, str(cls_id)) if isinstance(model.names, dict) else model.names[cls_id]

                # Format label text
                text = f"{label} {conf*100:.1f}%"

                # draw rectangle and label background
                color = (50, 200, 50)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                # label background
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 6, y1), color, -1)
                cv2.putText(frame, text, (x1 + 3, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        # Calculate and show FPS
        if SHOW_FPS:
            cur_time = time.time()
            fps = 1 / (cur_time - prev_time) if prev_time else 0.0
            prev_time = cur_time
            cv2.putText(frame, f"FPS: {fps:.1f}", (w - 140, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,200), 2)

        # Show frame
        cv2.imshow(window_name, frame)

        # Quit on 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Exited cleanly.")

if __name__ == "__main__":
    main()
