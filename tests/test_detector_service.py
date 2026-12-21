from unittest.mock import MagicMock

import numpy as np
import pytest

from app.core.config import DetectionConfig
from app.services.detector_service import ObjectDetector
from app.vision.models import BoundingBox, Detection


def test_config_rejects_invalid_confidence() -> None:
    with pytest.raises(ValueError):
        DetectionConfig(confidence_threshold=1.5)


def test_config_rejects_invalid_image_size() -> None:
    with pytest.raises(ValueError):
        DetectionConfig(image_size=0)


def test_bounding_box_rejects_invalid_coordinates() -> None:
    with pytest.raises(ValueError):
        BoundingBox(
            x1=10,
            y1=10,
            x2=5,
            y2=20,
        )


def test_detection_rejects_invalid_confidence() -> None:
    with pytest.raises(ValueError):
        Detection(
            class_id=0,
            class_name="person",
            confidence=1.5,
            bounding_box=BoundingBox(0, 0, 10, 10),
        )


def test_detector_rejects_empty_image() -> None:
    detector = ObjectDetector.__new__(ObjectDetector)

    with pytest.raises(ValueError):
        detector.detect(np.array([]))


def test_detector_rejects_grayscale_image() -> None:
    detector = ObjectDetector.__new__(ObjectDetector)

    image = np.zeros((100, 100), dtype=np.uint8)

    with pytest.raises(ValueError):
        detector.detect(image)


def test_detector_rejects_wrong_channel_count() -> None:
    detector = ObjectDetector.__new__(ObjectDetector)

    image = np.zeros((100, 100, 4), dtype=np.uint8)

    with pytest.raises(ValueError):
        detector.detect(image)


def test_detector_rejects_non_uint8_image() -> None:
    detector = ObjectDetector.__new__(ObjectDetector)

    image = np.zeros((100, 100, 3), dtype=np.float32)

    with pytest.raises(ValueError):
        detector.detect(image)


def test_detector_returns_structured_results() -> None:
    detector = ObjectDetector.__new__(ObjectDetector)

    detector.config = DetectionConfig()
    detector.device = "cpu"

    fake_box = MagicMock()

    fake_box.cls.item.return_value = 0
    fake_box.conf.item.return_value = 0.95
    fake_box.xyxy.__getitem__.return_value.tolist.return_value = [
        10.0,
        20.0,
        80.0,
        90.0,
    ]

    fake_result = MagicMock()

    fake_result.boxes = [fake_box]
    fake_result.names = {0: "person"}

    detector.model = MagicMock()
    detector.model.predict.return_value = [fake_result]

    image = np.zeros((100, 120, 3), dtype=np.uint8)

    result = detector.detect(image)

    assert result.detection_count == 1
    assert result.image_width == 120
    assert result.image_height == 100

    detection = result.detections[0]

    assert detection.class_id == 0
    assert detection.class_name == "person"
    assert detection.confidence == 0.95

    assert detection.bounding_box.x1 == 10.0
    assert detection.bounding_box.y1 == 20.0
    assert detection.bounding_box.x2 == 80.0
    assert detection.bounding_box.y2 == 90.0

    detector.model.predict.assert_called_once()


def test_detector_handles_no_detections() -> None:
    detector = ObjectDetector.__new__(ObjectDetector)

    detector.config = DetectionConfig()
    detector.device = "cpu"

    fake_result = MagicMock()
    fake_result.boxes = []

    detector.model = MagicMock()
    detector.model.predict.return_value = [fake_result]

    image = np.zeros((100, 100, 3), dtype=np.uint8)

    result = detector.detect(image)

    assert result.detection_count == 0
    assert result.detections == ()


def test_detector_rejects_non_numpy_input() -> None:
    detector = ObjectDetector.__new__(ObjectDetector)

    with pytest.raises(TypeError):
        detector.detect("invalid image")


def test_detection_result_classes() -> None:
    from app.vision.models import DetectionResult

    result = DetectionResult(
        detections=(
            Detection(
                class_id=0,
                class_name="person",
                confidence=0.95,
                bounding_box=BoundingBox(0, 0, 10, 10),
            ),
            Detection(
                class_id=2,
                class_name="car",
                confidence=0.90,
                bounding_box=BoundingBox(20, 20, 50, 50),
            ),
        ),
        image_width=100,
        image_height=100,
        inference_latency_ms=20.0,
    )

    assert result.detection_count == 2
    assert result.detected_classes == ("person", "car")
