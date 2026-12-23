from time import perf_counter

import cv2

from app.services.detector_service import ObjectDetector
from app.utils.image_utils import draw_detections


def discover_cameras(max_index: int = 5) -> list[int]:
    if max_index < 0:
        raise ValueError("Maximum camera index cannot be negative.")

    available: list[int] = []

    for index in range(max_index + 1):
        camera = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)

        try:
            if camera.isOpened():
                success, frame = camera.read()

                if success and frame is not None:
                    available.append(index)
        finally:
            camera.release()

    return available


def run_webcam(
    detector: ObjectDetector,
    camera_index: int = 0,
    window_name: str = "Trainlyze AI Vision | Live Detection",
) -> None:
    if camera_index < 0:
        raise ValueError("Camera index cannot be negative.")

    camera = cv2.VideoCapture(
        camera_index,
        cv2.CAP_AVFOUNDATION,
    )

    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            f"Unable to open camera index {camera_index}. "
            "Run --list-cameras to discover available devices."
        )

    try:
        success, first_frame = camera.read()

        if not success or first_frame is None:
            raise RuntimeError(
                f"Camera index {camera_index} opened but failed "
                "to provide a frame."
            )

        previous_frame_time = perf_counter()
        fps = 0.0

        while True:
            success, frame = camera.read()

            if not success or frame is None:
                print(
                    f"Camera index {camera_index} stopped providing frames. "
                    "Exiting live detection."
                )
                break

            result = detector.detect(frame)
            annotated_frame = draw_detections(frame, result)

            current_time = perf_counter()
            frame_duration = current_time - previous_frame_time
            previous_frame_time = current_time

            if frame_duration > 0:
                instantaneous_fps = 1.0 / frame_duration

                if fps == 0.0:
                    fps = instantaneous_fps
                else:
                    fps = 0.85 * fps + 0.15 * instantaneous_fps

            height, width = annotated_frame.shape[:2]

            panel_width = min(width - 10, 420)
            panel_height = min(height - 10, 105)

            cv2.rectangle(
                annotated_frame,
                (10, 10),
                (panel_width, panel_height),
                (20, 20, 20),
                -1,
            )

            cv2.putText(
                annotated_frame,
                f"FPS: {fps:.1f}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2,
            )

            cv2.putText(
                annotated_frame,
                f"Inference: {result.inference_latency_ms:.1f} ms",
                (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
            )

            cv2.putText(
                annotated_frame,
                f"Objects: {result.detection_count}",
                (20, 85),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
            )

            cv2.imshow(window_name, annotated_frame)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()
