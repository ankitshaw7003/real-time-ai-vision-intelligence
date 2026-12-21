import argparse
from pathlib import Path

import cv2

from app.core.config import DetectionConfig
from app.services.detector_service import ObjectDetector
from app.utils.image_utils import draw_detections


def main() -> None:
    parser = argparse.ArgumentParser(
        description="YOLOv8 Real-Time AI Vision Intelligence System"
    )

    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Path to an image for object detection.",
    )

    parser.add_argument(
        "--output",
        type=str,
        default="outputs/detections/result.jpg",
        help="Path to save annotated image.",
    )

    parser.add_argument(
        "--confidence",
        type=float,
        default=0.45,
        help="Minimum confidence threshold between 0 and 1.",
    )

    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "mps", "cuda"],
        help="Inference device.",
    )

    args = parser.parse_args()

    config = DetectionConfig(
        confidence_threshold=args.confidence,
        device=args.device,
    )

    print("=" * 60)
    print("REAL-TIME AI VISION INTELLIGENCE SYSTEM")
    print("=" * 60)

    detector = ObjectDetector(config)

    print(f"Model: {config.model_path}")
    print(f"Device: {detector.device}")
    print(f"Confidence threshold: {config.confidence_threshold}")

    if args.image is None:
        print("Model initialization verified.")
        print("Use --image PATH to run object detection.")
        return

    image_path = Path(args.image)

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(
            f"Unable to read image: {image_path}"
        )

    result = detector.detect(image)

    annotated_image = draw_detections(image, result)

    output_path = Path(args.output)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not cv2.imwrite(str(output_path), annotated_image):
        raise RuntimeError(
            f"Unable to save output image: {output_path}"
        )

    print(f"Image dimensions: {result.image_width}x{result.image_height}")
    print(f"Detected objects: {result.detection_count}")
    print(f"Inference latency: {result.inference_latency_ms:.2f} ms")

    for detection in result.detections:
        box = detection.bounding_box

        print(
            f"{detection.class_name} | "
            f"Confidence: {detection.confidence:.3f} | "
            f"Box: ({box.x1:.1f}, {box.y1:.1f}, "
            f"{box.x2:.1f}, {box.y2:.1f})"
        )

    print(f"Annotated image saved to: {output_path}")


if __name__ == "__main__":
    main()
