
from time import perf_counter

import cv2

from app.services.detector_service import ObjectDetector
from app.services.event_store import DetectionEventStore
from app.services.performance_monitor import PerformanceMonitor
from app.services.tracker_service import ObjectTracker
from app.utils.image_utils import draw_detections, draw_tracking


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
    tracker: ObjectTracker | None = None,
    event_store: DetectionEventStore | None = None,
    event_interval_seconds: float = 1.0,
) -> None:
    if camera_index < 0:
        raise ValueError("Camera index cannot be negative.")

    if event_interval_seconds <= 0:
        raise ValueError("Event interval must be positive.")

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

        fps = 0.0
        previous_frame_time = perf_counter()
        previous_event_time = previous_frame_time

        monitor = PerformanceMonitor(window_size=100)

        while True:
            success, frame = camera.read()

            if not success or frame is None:
                print(
                    f"Camera index {camera_index} stopped providing frames. "
                    "Exiting live detection."
                )
                break

            if tracker is not None:
                result = tracker.track(frame)
                annotated_frame = draw_tracking(frame, result)
                detection_count = result.detection_count
                active_tracks = result.active_track_count
                inference_latency_ms = result.inference_latency_ms
            else:
                result = detector.detect(frame)
                annotated_frame = draw_detections(frame, result)
                detection_count = result.detection_count
                active_tracks = 0
                inference_latency_ms = result.inference_latency_ms

            current_time = perf_counter()
            frame_duration = current_time - previous_frame_time
            previous_frame_time = current_time

            if frame_duration > 0:
                instantaneous_fps = 1.0 / frame_duration

                if fps == 0.0:
                    fps = instantaneous_fps
                else:
                    fps = 0.85 * fps + 0.15 * instantaneous_fps

            snapshot = monitor.update(
                inference_latency_ms=inference_latency_ms,
                active_tracks=active_tracks,
            )

            if (
                event_store is not None
                and current_time - previous_event_time
                >= event_interval_seconds
            ):
                event_store.record_result(
                    result=result,
                    fps=fps,
                    tracking_enabled=tracker is not None,
                )
                previous_event_time = current_time

            height, width = annotated_frame.shape[:2]
            panel_width = min(width - 10, 470)
            panel_height = min(height - 10, 165)

            cv2.rectangle(
                annotated_frame,
                (10, 10),
                (panel_width, panel_height),
                (20, 20, 20),
                -1,
            )

            lines = [
                f"FPS: {fps:.1f} | Average: {snapshot.average_fps:.1f}",
                f"Inference: {inference_latency_ms:.1f} ms",
                f"Average latency: {snapshot.average_inference_latency_ms:.1f} ms",
                f"P95 latency: {snapshot.p95_inference_latency_ms:.1f} ms",
                f"Objects: {detection_count} | Active tracks: {active_tracks}",
            ]

            for index, line in enumerate(lines):
                cv2.putText(
                    annotated_frame,
                    line,
                    (20, 35 + index * 27),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (0, 255, 255) if index == 0 else (255, 255, 255),
                    2,
                )

            cv2.imshow(window_name, annotated_frame)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()

