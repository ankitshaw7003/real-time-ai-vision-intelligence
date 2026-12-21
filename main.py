from ultralytics import YOLO


def main() -> None:
    print("=" * 60)
    print("REAL-TIME AI VISION INTELLIGENCE SYSTEM")
    print("=" * 60)

    print("Initializing YOLOv8 Nano model...")

    model = YOLO("yolov8n.pt")

    print("Model initialized successfully.")
    print(f"Model task: {model.task}")
    print("Project foundation is ready.")


if __name__ == "__main__":
    main()
