import cv2
import numpy as np

from app.vision.models import DetectionResult
from app.vision.tracking_models import TrackingResult


def draw_detections(
    image: np.ndarray,
    result: DetectionResult,
) -> np.ndarray:
    output = image.copy()

    for detection in result.detections:
        box = detection.bounding_box

        x1, y1 = int(box.x1), int(box.y1)
        x2, y2 = int(box.x2), int(box.y2)

        label = (
            f"{detection.class_name} "
            f"{detection.confidence:.2f}"
        )

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2,
        )

        cv2.putText(
            output,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )

    return output


def draw_tracking(
    image: np.ndarray,
    result: TrackingResult,
) -> np.ndarray:
    output = image.copy()

    for detection in result.tracked_detections:
        box = detection.bounding_box

        x1, y1 = int(box.x1), int(box.y1)
        x2, y2 = int(box.x2), int(box.y2)

        if detection.track_id is None:
            identity = "ID: N/A"
        else:
            identity = f"ID: {detection.track_id}"

        label = (
            f"{detection.class_name} | {identity} | "
            f"{detection.confidence:.2f}"
        )

        color = (0, 255, 0)

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            color,
            2,
        )

        cv2.putText(
            output,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )

    return output
