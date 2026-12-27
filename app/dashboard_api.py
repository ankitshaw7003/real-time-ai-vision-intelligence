from __future__ import annotations

import asyncio
import threading
from contextlib import asynccontextmanager
from time import perf_counter
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field

from app.core.config import DetectionConfig
from app.services.detector_service import ObjectDetector
from app.services.event_store import DetectionEventStore
from app.services.performance_monitor import PerformanceMonitor
from app.services.tracker_service import ObjectTracker
from app.utils.image_utils import draw_detections, draw_tracking


class CameraStartRequest(BaseModel):
    camera_index: int = Field(default=0, ge=0, le=10)
    tracking: bool = True
    confidence: float = Field(default=0.45, ge=0.0, le=1.0)
    device: str = "auto"
    image_size: int = Field(default=416, ge=320, le=1280)


class VisionRuntime:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.frame_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.capture_ready = threading.Event()
        self.capture_finished = threading.Event()

        self.worker: threading.Thread | None = None
        self.capture_worker: threading.Thread | None = None

        self.detector: ObjectDetector | None = None
        self.tracker: ObjectTracker | None = None
        self.event_store: DetectionEventStore | None = None

        self.camera_index: int | None = None
        self.tracking_enabled = False
        self.running = False
        self.status = "idle"
        self.error: str | None = None

        self.latest_frame: np.ndarray | None = None
        self.latest_jpeg: bytes | None = None
        self.latest_frame_id = 0
        self.processed_frame_id = -1

        self.metrics: dict[str, Any] = self._empty_metrics()

    @staticmethod
    def _empty_metrics() -> dict[str, Any]:
        return {
            "fps": 0.0,
            "average_fps": 0.0,
            "inference_latency_ms": 0.0,
            "average_inference_latency_ms": 0.0,
            "p95_inference_latency_ms": 0.0,
            "capture_fps": 0.0,
            "stream_fps": 0.0,
            "detection_count": 0,
            "active_tracks": 0,
            "tracking_enabled": False,
            "camera_index": None,
            "status": "idle",
        }

    def _thread_alive(self, thread: threading.Thread | None) -> bool:
        return thread is not None and thread.is_alive()

    def _session_threads_alive(self) -> bool:
        return (
            self._thread_alive(self.worker)
            or self._thread_alive(self.capture_worker)
        )

    def start(self, request: CameraStartRequest) -> dict[str, Any]:
        with self.lock:
            if self._session_threads_alive():
                raise RuntimeError(
                    "Camera session is still active or shutting down. "
                    "Wait for both worker threads to terminate before restarting."
                )

            config = DetectionConfig(
                confidence_threshold=request.confidence,
                image_size=request.image_size,
                device=request.device,
            )

            detector = ObjectDetector(config)
            tracker = ObjectTracker(detector) if request.tracking else None
            event_store = DetectionEventStore(
                "outputs/detections/vision_events.db"
            )

            self.detector = detector
            self.tracker = tracker
            self.event_store = event_store
            self.camera_index = request.camera_index
            self.tracking_enabled = request.tracking

            with self.frame_lock:
                self.latest_frame = None
                self.latest_jpeg = None
                self.latest_frame_id = 0
                self.processed_frame_id = -1

            self.stop_event.clear()
            self.capture_ready.clear()
            self.capture_finished.clear()

            self.running = True
            self.status = "starting"
            self.error = None
            self.metrics = self._empty_metrics()
            self.metrics.update(
                {
                    "tracking_enabled": request.tracking,
                    "camera_index": request.camera_index,
                    "status": "starting",
                }
            )

            self.capture_worker = threading.Thread(
                target=self._capture_loop,
                name="trainlyze-camera-capture",
                daemon=True,
            )

            self.worker = threading.Thread(
                target=self._inference_loop,
                name="trainlyze-inference",
                daemon=True,
            )

            try:
                self.capture_worker.start()
                self.worker.start()
            except Exception as exc:
                self.error = f"Unable to start camera workers: {exc}"
                self.status = "error"
                self.metrics["status"] = "error"
                self.stop_event.set()
                raise RuntimeError(self.error) from exc

            return self.get_status()

    def stop(self) -> dict[str, Any]:
        self.stop_event.set()

        worker = self.worker
        capture_worker = self.capture_worker

        current_thread = threading.current_thread()

        if worker is not None and worker is not current_thread:
            worker.join(timeout=8.0)

        if capture_worker is not None and capture_worker is not current_thread:
            capture_worker.join(timeout=8.0)

        with self.lock:
            if self._session_threads_alive():
                self.running = True
                self.status = "stopping"
                self.metrics["status"] = "stopping"
            else:
                self.running = False

                if self.status != "error":
                    self.status = "idle"

                self.metrics["status"] = self.status

            return self.get_status()

    @staticmethod
    def _enhance_low_light(frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean_luminance = float(np.mean(gray))

        if mean_luminance >= 75:
            return frame

        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        lightness, channel_a, channel_b = cv2.split(lab)

        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8),
        )
        enhanced_lightness = clahe.apply(lightness)

        enhanced_lab = cv2.merge(
            (enhanced_lightness, channel_a, channel_b)
        )
        enhanced = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)

        gamma = 0.75
        lookup = np.array(
            [
                min(255, round(((index / 255.0) ** gamma) * 255))
                for index in range(256)
            ],
            dtype=np.uint8,
        )

        return cv2.LUT(enhanced, lookup)

    def _capture_loop(self) -> None:
        camera: cv2.VideoCapture | None = None
        capture_times: list[float] = []
        previous_time = perf_counter()

        try:
            camera_index = self.camera_index

            if camera_index is None:
                raise RuntimeError("Camera index is not configured.")

            camera = cv2.VideoCapture(
                camera_index,
                cv2.CAP_AVFOUNDATION,
            )

            if not camera.isOpened():
                raise RuntimeError(
                    f"Unable to open camera index {camera_index}."
                )

            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            camera.set(cv2.CAP_PROP_FPS, 30)
            camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)

            self.capture_ready.set()

            with self.lock:
                if not self.stop_event.is_set():
                    self.status = "running"
                    self.metrics["status"] = "running"

            while not self.stop_event.is_set():
                success, frame = camera.read()

                current_time = perf_counter()

                if not success or frame is None:
                    if self.stop_event.wait(0.05):
                        break

                    continue

                elapsed = current_time - previous_time
                previous_time = current_time

                if elapsed > 0:
                    capture_times.append(1.0 / elapsed)

                    if len(capture_times) > 30:
                        capture_times.pop(0)

                with self.frame_lock:
                    self.latest_frame = frame.copy()
                    self.latest_frame_id += 1

                capture_fps = (
                    sum(capture_times) / len(capture_times)
                    if capture_times
                    else 0.0
                )

                with self.lock:
                    self.metrics["capture_fps"] = capture_fps

        except Exception as exc:  # noqa: BLE001
            with self.lock:
                self.error = f"Camera capture failed: {exc}"
                self.status = "error"
                self.metrics["status"] = "error"

            self.stop_event.set()

        finally:
            if camera is not None:
                try:
                    camera.release()
                except Exception as exc:  # noqa: BLE001
                    with self.lock:
                        if self.error is None:
                            self.error = f"Camera release failed: {exc}"
                            self.status = "error"
                            self.metrics["status"] = "error"

            self.capture_finished.set()

    def _inference_loop(self) -> None:
        try:
            detector = self.detector
            tracker = self.tracker
            event_store = self.event_store
            camera_index = self.camera_index

            if detector is None or event_store is None:
                raise RuntimeError("Inference runtime is not initialized.")

            if camera_index is None:
                raise RuntimeError("Camera index is not configured.")

            monitor = PerformanceMonitor(window_size=60)
            previous_event_time = perf_counter()
            previous_stream_time = perf_counter()
            stream_times: list[float] = []
            last_frame_id = -1

            while not self.stop_event.is_set():
                with self.frame_lock:
                    frame = (
                        self.latest_frame.copy()
                        if self.latest_frame is not None
                        else None
                    )
                    frame_id = self.latest_frame_id

                if frame is None or frame_id == last_frame_id:
                    if self.capture_finished.is_set():
                        if self.error is None:
                            with self.lock:
                                self.error = "Camera capture stopped unexpectedly."
                                self.status = "error"
                                self.metrics["status"] = "error"

                        self.stop_event.set()
                        break

                    self.stop_event.wait(0.005)
                    continue

                last_frame_id = frame_id
                processed_frame = self._enhance_low_light(frame)

                if tracker is not None:
                    result = tracker.track(processed_frame)
                    annotated = draw_tracking(processed_frame, result)
                    detection_count = result.detection_count
                    active_tracks = result.active_track_count
                else:
                    result = detector.detect(processed_frame)
                    annotated = draw_detections(processed_frame, result)
                    detection_count = result.detection_count
                    active_tracks = 0

                snapshot = monitor.update(
                    inference_latency_ms=result.inference_latency_ms,
                    active_tracks=active_tracks,
                )

                current_time = perf_counter()

                if current_time - previous_event_time >= 1.0:
                    event_store.record_result(
                        result=result,
                        fps=snapshot.fps,
                        tracking_enabled=tracker is not None,
                    )
                    previous_event_time = current_time

                cv2.putText(
                    annotated,
                    (
                        f"INFERENCE {snapshot.fps:.1f} FPS | "
                        f"{snapshot.inference_latency_ms:.1f} ms"
                    ),
                    (18, 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (40, 240, 255),
                    2,
                    cv2.LINE_AA,
                )

                encoded_success, encoded_frame = cv2.imencode(
                    ".jpg",
                    annotated,
                    [
                        cv2.IMWRITE_JPEG_QUALITY,
                        75,
                        cv2.IMWRITE_JPEG_OPTIMIZE,
                        1,
                    ],
                )

                if not encoded_success:
                    continue

                stream_elapsed = current_time - previous_stream_time
                previous_stream_time = current_time

                if stream_elapsed > 0:
                    stream_times.append(1.0 / stream_elapsed)

                    if len(stream_times) > 30:
                        stream_times.pop(0)

                stream_fps = (
                    sum(stream_times) / len(stream_times)
                    if stream_times
                    else 0.0
                )

                with self.lock:
                    self.latest_jpeg = encoded_frame.tobytes()
                    self.processed_frame_id = frame_id

                    self.metrics.update(
                        {
                            "fps": snapshot.fps,
                            "average_fps": snapshot.average_fps,
                            "inference_latency_ms": (
                                snapshot.inference_latency_ms
                            ),
                            "average_inference_latency_ms": (
                                snapshot.average_inference_latency_ms
                            ),
                            "p95_inference_latency_ms": (
                                snapshot.p95_inference_latency_ms
                            ),
                            "stream_fps": stream_fps,
                            "detection_count": detection_count,
                            "active_tracks": active_tracks,
                            "tracking_enabled": tracker is not None,
                            "camera_index": camera_index,
                            "status": "running",
                        }
                    )

        except Exception as exc:  # noqa: BLE001
            with self.lock:
                self.error = f"Inference failed: {exc}"
                self.status = "error"
                self.metrics["status"] = "error"

            self.stop_event.set()

        finally:
            self.stop_event.set()

            with self.lock:
                if self.error is not None:
                    self.status = "error"
                    self.metrics["status"] = "error"

                elif self.status != "stopping":
                    self.status = "idle"
                    self.metrics["status"] = "idle"

                self.running = self._session_threads_alive()

    def get_status(self) -> dict[str, Any]:
        with self.lock:
            metrics = dict(self.metrics)

            metrics.update(
                {
                    "running": self.running,
                    "status": self.status,
                    "error": self.error,
                    "latency_ms": metrics["inference_latency_ms"],
                    "p95_latency_ms": metrics["p95_inference_latency_ms"],
                    "detections": metrics["detection_count"],
                    "tracks": metrics["active_tracks"],
                    "tracking": metrics["tracking_enabled"],
                    "camera": metrics["camera_index"],
                }
            )

            return metrics

    def get_frame(self) -> bytes | None:
        with self.lock:
            return self.latest_jpeg


runtime = VisionRuntime()


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    runtime.stop()


app = FastAPI(
    title="Trainlyze AI Vision Dashboard API",
    version="1.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {
        "status": "healthy",
        "service": "trainlyze-vision-api",
    }


@app.get("/api/status")
def status() -> dict[str, Any]:
    return runtime.get_status()


@app.post("/api/camera/start")
def start_camera(request: CameraStartRequest) -> dict[str, Any]:
    try:
        return runtime.start(request)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/camera/stop")
def stop_camera() -> dict[str, Any]:
    return runtime.stop()


@app.get("/api/live/frame")
def live_frame() -> Response:
    frame = runtime.get_frame()

    if frame is None:
        raise HTTPException(
            status_code=404,
            detail="No live frame available. Start the camera first.",
        )

    return Response(
        content=frame,
        media_type="image/jpeg",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate",
            "Pragma": "no-cache",
        },
    )


@app.get("/api/history")
def history(limit: int = 50) -> list[dict[str, Any]]:
    if not 1 <= limit <= 500:
        raise HTTPException(
            status_code=422,
            detail="Limit must be between 1 and 500.",
        )

    store = DetectionEventStore(
        "outputs/detections/vision_events.db"
    )
    return store.get_history(limit=limit)


@app.websocket("/ws/metrics")
async def metrics_socket(websocket: WebSocket) -> None:
    await websocket.accept()

    try:
        while True:
            await websocket.send_json(runtime.get_status())
            await asyncio.sleep(0.25)
    except WebSocketDisconnect:
        return
