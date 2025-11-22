from ultralytics import YOLO
import cv2
from perfume_notes import perfume_notes  # import the notes dictionary

# Load YOLOv8 model
model = YOLO("runs/train/perfume_detector/weights/best.pt")

# Open camera
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    display_frame = frame.copy()
    results = model.predict(frame, verbose=False)

    for r in results:
        boxes = r.boxes
        for box in boxes:
            cls_id = int(box.cls[0])
            perfume_name = model.names[cls_id]

            # Bounding box
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(display_frame, perfume_name, (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            # Overlay perfume notes
            if perfume_name in perfume_notes:
                notes = ", ".join(perfume_notes[perfume_name])
                # Adjust position: below the box
                cv2.putText(display_frame, notes, (x1, y2 + 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    cv2.imshow("Perfume Detection + Notes", display_frame)

    # Exit on ESC
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
