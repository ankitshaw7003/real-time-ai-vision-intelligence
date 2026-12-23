from unittest.mock import MagicMock

import numpy as np
import pytest

from app.core.config import DetectionConfig
from app.services.tracker_service import ObjectTracker
from app.vision.tracking_models import TrackedDetection, TrackingResult


def create_image() -> np.ndarray:
    return np.zeros((100, 120, 3), dtype=np.uint8)


def create_tracker() -> ObjectTracker:
    detector = MagicMock()
    detector.config = DetectionConfig()
    detector.device = "cpu"
    detector.model = MagicMock()

    return ObjectTracker(detector)


def create_box(
    track_id: int | None,
    class_id: int = 0,
    confidence: float = 0.95,
    coordinates: list[float] | None = None,
) -> MagicMock:
    box = MagicMock()

    box.cls.item.return_value = class_id
    box.conf.item.return_value = confidence
    box.xyxy.__getitem__.return_value.tolist.return_value = (
        coordinates or [10.0, 20.0, 80.0, 90.0]
    )

    if track_id is None:
        box.id = None
    else:
        box.id = None

    return box


def test_tracker_returns_structured_results() -> None:
    tracker = create_tracker()

    fake_box = create_box(7)

    fake_boxes = MagicMock()
    fake_boxes.id = [MagicMock()]
    fake_boxes.id[0].item.return_value = 7
    fake_boxes.__iter__.return_value = iter([fake_box])

    fake_result = MagicMock()
    fake_result.boxes = fake_boxes
    fake_result.names = {0: "person"}

    tracker.model.track.return_value = [fake_result]

    result = tracker.track(create_image())

    assert isinstance(result, TrackingResult)
    assert result.detection_count == 1
    assert result.active_track_count == 1
    assert result.tracked_detections[0].track_id == 7
    assert result.tracked_detections[0].class_name == "person"

    tracker.model.track.assert_called_once()

    kwargs = tracker.model.track.call_args.kwargs
    assert kwargs["persist"] is True
    assert kwargs["tracker"] == "bytetrack.yaml"
    assert kwargs["device"] == "cpu"


def test_tracker_handles_missing_track_ids() -> None:
    tracker = create_tracker()

    fake_box = create_box(None)

    fake_boxes = MagicMock()
    fake_boxes.id = None
    fake_boxes.__iter__.return_value = iter([fake_box])

    fake_result = MagicMock()
    fake_result.boxes = fake_boxes
    fake_result.names = {0: "person"}

    tracker.model.track.return_value = [fake_result]

    result = tracker.track(create_image())

    assert result.detection_count == 1
    assert result.active_track_count == 0
    assert result.tracked_detections[0].track_id is None


def test_tracker_handles_empty_result() -> None:
    tracker = create_tracker()

    fake_result = MagicMock()
    fake_result.boxes = []

    tracker.model.track.return_value = [fake_result]

    result = tracker.track(create_image())

    assert result.detection_count == 0
    assert result.active_track_count == 0


def test_tracker_rejects_invalid_image() -> None:
    tracker = create_tracker()

    with pytest.raises(ValueError):
        tracker.track(np.array([]))


def test_tracked_detection_rejects_invalid_track_id() -> None:
    with pytest.raises(ValueError):
        TrackedDetection(
            track_id=-1,
            class_id=0,
            class_name="person",
            confidence=0.95,
            bounding_box=MagicMock(),
        )
