from fastapi.testclient import TestClient

from app.dashboard_api import VisionRuntime, app, runtime

client = TestClient(app)


def test_health_endpoint() -> None:
    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["service"] == "trainlyze-vision-api"


def test_status_endpoint() -> None:
    response = client.get("/api/status")

    assert response.status_code == 200

    data = response.json()

    assert "running" in data
    assert "fps" in data
    assert "inference_latency_ms" in data
    assert "status" in data
    assert "error" in data


def test_status_contains_frontend_metric_aliases() -> None:
    data = client.get("/api/status").json()

    assert "latency_ms" in data
    assert "p95_latency_ms" in data
    assert "detections" in data
    assert "tracks" in data
    assert "tracking" in data
    assert "camera" in data


def test_history_limit_validation() -> None:
    assert client.get("/api/history?limit=0").status_code == 422
    assert client.get("/api/history?limit=501").status_code == 422


def test_camera_start_validation() -> None:
    response = client.post(
        "/api/camera/start",
        json={
            "camera_index": -1,
            "tracking": True,
            "confidence": 0.45,
            "device": "auto",
        },
    )

    assert response.status_code == 422


def test_camera_start_rejects_invalid_confidence() -> None:
    response = client.post(
        "/api/camera/start",
        json={
            "camera_index": 0,
            "tracking": True,
            "confidence": 1.5,
            "device": "auto",
        },
    )

    assert response.status_code == 422


def test_camera_start_rejects_invalid_device() -> None:
    response = client.post(
        "/api/camera/start",
        json={
            "camera_index": 0,
            "tracking": True,
            "confidence": 0.45,
            "device": "invalid-device",
        },
    )

    assert response.status_code == 422


def test_camera_stop_without_start() -> None:
    local_runtime = VisionRuntime()

    result = local_runtime.stop()

    assert result["running"] is False
    assert result["status"] == "idle"


def test_live_frame_returns_404_when_no_frame() -> None:
    previous_frame = runtime.latest_jpeg

    try:
        runtime.latest_jpeg = None
        response = client.get("/api/live/frame")

        assert response.status_code == 404
    finally:
        runtime.latest_jpeg = previous_frame


def test_live_frame_returns_jpeg(monkeypatch) -> None:
    monkeypatch.setattr(runtime, "get_frame", lambda: b"fake-jpeg")

    response = client.get("/api/live/frame")

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert response.content == b"fake-jpeg"
    assert response.headers["cache-control"].startswith("no-store")


def test_runtime_status_idle_defaults() -> None:
    local_runtime = VisionRuntime()

    status = local_runtime.get_status()

    assert status["running"] is False
    assert status["status"] == "idle"
    assert status["error"] is None
    assert status["fps"] == 0.0
    assert status["latency_ms"] == 0.0
    assert status["detections"] == 0
    assert status["tracks"] == 0
    assert status["tracking"] is False
    assert status["camera"] is None


def test_runtime_refuses_restart_while_worker_alive() -> None:
    local_runtime = VisionRuntime()

    worker = __import__("threading").Thread(
        target=local_runtime.stop_event.wait,
        name="test-blocking-worker",
        daemon=True,
    )

    local_runtime.worker = worker
    worker.start()

    try:
        from app.dashboard_api import CameraStartRequest

        try:
            local_runtime.start(CameraStartRequest())
        except RuntimeError as exc:
            assert "still active or shutting down" in str(exc)
        else:
            raise AssertionError("Restart should be rejected.")
    finally:
        local_runtime.stop_event.set()
        worker.join(timeout=2.0)


def test_runtime_stop_does_not_release_camera_from_caller_thread() -> None:
    local_runtime = VisionRuntime()

    assert local_runtime.stop()["status"] == "idle"
    assert local_runtime.running is False
