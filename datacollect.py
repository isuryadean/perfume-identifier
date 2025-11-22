import cv2
import os
import numpy as np
import random
import time

# ---------------- CONFIG -----------------
perfumes = ["Fakhar Black Lattafa", "Antonio Banderas The Secret"]
current_class = 1  # start with first perfume
capture_interval = 0.5  # seconds between captures
num_images = 300  # number of images per class
jitter = 10  # max pixels to randomly shift bounding box

save_dir = "dataset"
img_dir = os.path.join(save_dir, "images", "train")
label_dir = os.path.join(save_dir, "labels", "train")
os.makedirs(img_dir, exist_ok=True)
os.makedirs(label_dir, exist_ok=True)

# ---------------- VARIABLES -----------------
cap = cv2.VideoCapture(0)
roi = None  # (x1, y1, x2, y2)
drawing = False
ix, iy = -1, -1

def get_next_index(class_idx):
    """Get next available index to avoid overwriting"""
    existing_files = [f for f in os.listdir(img_dir) if f.startswith(f"{class_idx}_")]
    if not existing_files:
        return 0
    indices = [int(f.split("_")[1].split(".")[0]) for f in existing_files]
    return max(indices) + 1

def select_roi(frame):
    """Let user draw a ROI with the mouse"""
    global roi, drawing, ix, iy

    def draw_rect(event, x, y, flags, param):
        global ix, iy, drawing, roi
        if event == cv2.EVENT_LBUTTONDOWN:
            drawing = True
            ix, iy = x, y
        elif event == cv2.EVENT_MOUSEMOVE:
            if drawing:
                roi = (ix, iy, x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            drawing = False
            roi = (ix, iy, x, y)

    clone = frame.copy()
    cv2.namedWindow("Select ROI")
    cv2.setMouseCallback("Select ROI", draw_rect)

    while True:
        temp = clone.copy()
        if roi:
            x1, y1, x2, y2 = roi
            cv2.rectangle(temp, (x1, y1), (x2, y2), (0,255,0), 2)
        cv2.imshow("Select ROI", temp)
        key = cv2.waitKey(1) & 0xFF
        if key == 13:  # ENTER to confirm
            break
        if key == 27:  # ESC to cancel
            roi = None
            break
    cv2.destroyWindow("Select ROI")
    return roi

# ---------------- MAIN -----------------
img_count = get_next_index(current_class)
print("Webcam dataset collection started.")
print("Press 'n' to switch perfume class, 'q' to quit")

# First, select ROI for current class
ret, frame = cap.read()
if not ret:
    raise Exception("Failed to read from webcam")
roi = select_roi(frame)
if roi is None:
    raise Exception("No ROI selected. Exiting.")

last_capture_time = 0

while img_count < num_images:
    ret, frame = cap.read()
    if not ret:
        break

    display_frame = frame.copy()

    # Apply jitter to ROI for variation
    x1, y1, x2, y2 = roi
    dx = random.randint(-jitter, jitter)
    dy = random.randint(-jitter, jitter)
    nx1 = max(0, x1 + dx)
    ny1 = max(0, y1 + dy)
    nx2 = min(frame.shape[1]-1, x2 + dx)
    ny2 = min(frame.shape[0]-1, y2 + dy)

    cv2.rectangle(display_frame, (nx1, ny1), (nx2, ny2), (0,255,0), 2)
    cv2.putText(display_frame, f"Class: {perfumes[current_class]} ({img_count}/{num_images})",
                (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
    cv2.imshow("Dataset Capture", display_frame)
    key = cv2.waitKey(1) & 0xFF

    # Quit
    if key == ord("q"):
        break

    # Switch class
    if key == ord("n"):
        current_class = (current_class + 1) % len(perfumes)
        img_count = get_next_index(current_class)
        # Select ROI for new class
        ret, frame = cap.read()
        if not ret:
            break
        roi = select_roi(frame)
        if roi is None:
            print("No ROI selected. Continuing with previous ROI.")
        continue

    # Auto-save every interval
    if (time.time() - last_capture_time) > capture_interval:
        idx = img_count
        img_path = os.path.join(img_dir, f"{current_class}_{idx:04d}.jpg")
        cv2.imwrite(img_path, frame)

        # YOLO format
        x_center = (nx1 + nx2)/2 / frame.shape[1]
        y_center = (ny1 + ny2)/2 / frame.shape[0]
        bw = (nx2 - nx1)/frame.shape[1]
        bh = (ny2 - ny1)/frame.shape[0]

        label_path = os.path.join(label_dir, f"{current_class}_{idx:04d}.txt")
        with open(label_path, "w") as f:
            f.write(f"{current_class} {x_center} {y_center} {bw} {bh}\n")

        img_count += 1
        last_capture_time = time.time()
        print(f"Saved image {img_count} for {perfumes[current_class]}")

cap.release()
cv2.destroyAllWindows()
print("Dataset collection finished!")
