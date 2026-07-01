from ultralytics import YOLO

# Load the pretrained YOLO11 Nano model
model = YOLO("yolo11n.pt")

# Train the model
results = model.train(
    data="../dataset.yaml",
    epochs=50,
    imgsz=640,
    project="../runs",
    name="baseline_yolo11n",
    device="mps"
)

print("\nTraining completed successfully!")
print(f"Results saved to: {results.save_dir}")