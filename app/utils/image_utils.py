import cv2
import numpy as np

from app.vision.models import DetectionResult
from app.vision.tracking_models import TrackingResult

BOX_COLOR = (255, 190, 65)
LABEL_COLOR = (255, 190, 65)
TEXT_COLOR = (12, 20, 30)


def _draw_detection_box(
    image: np.ndarray,
    coordinates: tuple[float, float, float, float],
    label: str,
    color: tuple[int, int, int],
) -> None:
    height, width = image.shape[:2]

    x1, y1, x2, y2 = coordinates

    x1 = max(0, min(round(x1), width - 1))
    y1 = max(0, min(round(y1), height - 1))
    x2 = max(0, min(round(x2), width - 1))
    y2 = max(0, min(round(y2), height - 1))

    if x2 <= x1 or y2 <= y1:
        return

    thickness = max(2, round(min(width, height) / 360))

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        color,
        thickness,
        cv2.LINE_AA,
    )

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.48, min(width, height) / 1000)
    text_thickness = max(1, thickness - 1)

    (text_width, text_height), baseline = cv2.getTextSize(
        label,
        font,
        font_scale,
        text_thickness,
    )

    label_x = x1
    label_y = y1 - text_height - baseline - 8

    if label_y < 0:
        label_y = min(y1 + 3, height - text_height - baseline - 8)

    label_y = max(0, label_y)

    background_x2 = min(width - 1, label_x + text_width + 12)
    background_y2 = min(height - 1, label_y + text_height + baseline + 8)

    cv2.rectangle(
        image,
        (label_x, label_y),
        (background_x2, background_y2),
        LABEL_COLOR,
        -1,
        cv2.LINE_AA,
    )

    cv2.putText(
        image,
        label,
        (label_x + 6, label_y + text_height + 2),
        font,
        font_scale,
        TEXT_COLOR,
        text_thickness,
        cv2.LINE_AA,
    )


def draw_detections(
    image: np.ndarray,
    result: DetectionResult,
) -> np.ndarray:
    output = image.copy()

    for detection in result.detections:
        box = detection.bounding_box

        label = (
            f"{detection.class_name} "
            f"{detection.confidence * 100:.1f}%"
        )

        _draw_detection_box(
            output,
            (box.x1, box.y1, box.x2, box.y2),
            label,
            BOX_COLOR,
        )

    return output


def draw_tracking(
    image: np.ndarray,
    result: TrackingResult,
) -> np.ndarray:
    output = image.copy()

    for detection in result.tracked_detections:
        box = detection.bounding_box

        if detection.track_id is None:
            label = (
                f"{detection.class_name} "
                f"{detection.confidence * 100:.1f}%"
            )
        else:
            label = (
                f"{detection.class_name} "
                f"ID {detection.track_id} "
                f"{detection.confidence * 100:.1f}%"
            )

        _draw_detection_box(
            output,
            (box.x1, box.y1, box.x2, box.y2),
            label,
            BOX_COLOR,
        )

    return output
