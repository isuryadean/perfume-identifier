from ultralytics import YOLO
import os

# -------------------------
# CONFIG
# -------------------------

DATASET_PATH = "data.yaml"   # Update this if your dataset is elsewhere
MODEL_NAME = "yolov8n.pt"            # You can change to yolov8s.pt if you want better accuracy
EPOCHS = 50                           # Increase if needed
IMG_SIZE = 640                        # Standard YOLO input size
PROJECT_NAME = "perfume_detector"     # Folder name inside runs/train/

# -------------------------
# TRAINING
# -------------------------

def main():
    # Check dataset exists
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"data.yaml not found at: {DATASET_PATH}")

    print("🚀 Loading model...")
    model = YOLO(MODEL_NAME)

    print("🎯 Starting training...")
    results = model.train(
        data=DATASET_PATH,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=8,
        project="runs/train",
        name=PROJECT_NAME,
        pretrained=True,
        device="cpu",        # Change to "mps" for Mac or "cuda:0" for NVIDIA GPU
        workers=4
    )

    print("✅ Training complete!")
    print("📁 Weights saved in:", results.save_dir)

    # Optional: Run validation immediately after training
    print("🔍 Running validation...")
    model.val()

if __name__ == "__main__":
    main()
