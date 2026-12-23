import pytest

from app.services.performance_monitor import PerformanceMonitor


def test_monitor_returns_performance_snapshot() -> None:
    monitor = PerformanceMonitor(window_size=10)

    first = monitor.update(
        inference_latency_ms=20.0,
        active_tracks=2,
    )

    second = monitor.update(
        inference_latency_ms=30.0,
        active_tracks=3,
    )

    assert first.inference_latency_ms == 20.0
    assert second.inference_latency_ms == 30.0

    assert second.average_inference_latency_ms == 25.0
    assert second.p95_inference_latency_ms >= 20.0
    assert second.active_tracks == 3


def test_monitor_rejects_invalid_window_size() -> None:
    with pytest.raises(ValueError):
        PerformanceMonitor(window_size=0)


def test_monitor_handles_first_frame() -> None:
    monitor = PerformanceMonitor()

    snapshot = monitor.update(
        inference_latency_ms=10.0,
        active_tracks=0,
    )

    assert snapshot.fps == 0.0
    assert snapshot.average_fps == 0.0
