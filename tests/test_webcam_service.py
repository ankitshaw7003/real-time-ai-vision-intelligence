from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app.services.webcam_service import run_webcam


def create_frame() -> np.ndarray:
    return np.zeros((480, 640, 3), dtype=np.uint8)


def create_detector() -> MagicMock:
    detector = MagicMock()
    detector.detect.return_value = MagicMock(
        detection_count=0,
        inference_latency_ms=10.0,
        detections=(),
    )
    return detector


def test_webcam_rejects_negative_camera_index() -> None:
    with pytest.raises(ValueError, match="cannot be negative"):
        run_webcam(create_detector(), camera_index=-1)


def test_webcam_raises_when_camera_cannot_open() -> None:
    camera = MagicMock()
    camera.isOpened.return_value = False

    with (
        patch(
            "app.services.webcam_service.cv2.VideoCapture",
            return_value=camera,
        ),
        pytest.raises(
            RuntimeError,
            match="Unable to open camera index",
        ),
    ):
        run_webcam(create_detector())

    camera.release.assert_called_once()


def test_webcam_processes_frame_and_exits_on_q() -> None:
    camera = MagicMock()
    camera.isOpened.return_value = True
    camera.read.return_value = (True, create_frame())

    detector = create_detector()

    with (
        patch(
            "app.services.webcam_service.cv2.VideoCapture",
            return_value=camera,
        ),
        patch(
            "app.services.webcam_service.cv2.imshow"
        ) as mock_imshow,
        patch(
            "app.services.webcam_service.cv2.waitKey",
            return_value=ord("q"),
        ),
        patch(
            "app.services.webcam_service.cv2.destroyAllWindows"
        ) as mock_destroy,
    ):
        run_webcam(detector)

    detector.detect.assert_called_once()
    mock_imshow.assert_called_once()
    camera.release.assert_called_once()
    mock_destroy.assert_called_once()


def test_webcam_raises_when_frame_read_fails() -> None:
    camera = MagicMock()
    camera.isOpened.return_value = True
    camera.read.return_value = (False, None)

    with (
        patch(
            "app.services.webcam_service.cv2.VideoCapture",
            return_value=camera,
        ),
        patch(
            "app.services.webcam_service.cv2.destroyAllWindows"
        ),
        pytest.raises(
            RuntimeError,
            match="opened but failed to provide a frame",
        ),
    ):
        run_webcam(create_detector())

    camera.release.assert_called_once()
