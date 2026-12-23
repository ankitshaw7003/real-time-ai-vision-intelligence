
import csv
import sqlite3

import pytest

from app.services.event_store import DetectionEventStore
from app.vision.models import (
    BoundingBox,
    Detection,
    DetectionResult,
)
from app.vision.tracking_models import (
    TrackedDetection,
    TrackingResult,
)


def create_detection_result() -> DetectionResult:
    detection = Detection(
        class_id=0,
        class_name="person",
        confidence=0.91,
        bounding_box=BoundingBox(
            x1=10.0,
            y1=20.0,
            x2=100.0,
            y2=150.0,
        ),
    )

    return DetectionResult(
        detections=(detection,),
        image_width=640,
        image_height=480,
        inference_latency_ms=22.5,
    )


def create_tracking_result() -> TrackingResult:
    detection = TrackedDetection(
        track_id=7,
        class_id=0,
        class_name="person",
        confidence=0.91,
        bounding_box=BoundingBox(
            x1=10.0,
            y1=20.0,
            x2=100.0,
            y2=150.0,
        ),
    )

    return TrackingResult(
        tracked_detections=(detection,),
        image_width=640,
        image_height=480,
        inference_latency_ms=22.5,
    )


def test_store_initializes_database(tmp_path) -> None:
    database_path = tmp_path / "history.db"

    DetectionEventStore(database_path)

    assert database_path.is_file()

    with sqlite3.connect(database_path) as connection:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }

    assert "detection_events" in tables
    assert "detections" in tables


def test_record_detection_result(tmp_path) -> None:
    store = DetectionEventStore(tmp_path / "history.db")

    event_id = store.record_result(
        result=create_detection_result(),
        fps=18.5,
        tracking_enabled=False,
        timestamp="2026-12-23T12:00:00+00:00",
    )

    history = store.get_history(limit=10)

    assert event_id == 1
    assert len(history) == 1
    assert history[0]["event_id"] == 1
    assert history[0]["class_name"] == "person"
    assert history[0]["confidence"] == pytest.approx(0.91)
    assert history[0]["tracking_enabled"] == 0
    assert history[0]["fps"] == pytest.approx(18.5)


def test_record_tracking_result_preserves_track_id(tmp_path) -> None:
    store = DetectionEventStore(tmp_path / "history.db")

    store.record_result(
        result=create_tracking_result(),
        fps=16.4,
        tracking_enabled=True,
    )

    history = store.get_history(limit=10)

    assert history[0]["track_id"] == 7
    assert history[0]["tracking_enabled"] == 1


def test_record_empty_detection_event(tmp_path) -> None:
    store = DetectionEventStore(tmp_path / "history.db")

    result = DetectionResult(
        detections=(),
        image_width=640,
        image_height=480,
        inference_latency_ms=15.0,
    )

    store.record_result(
        result=result,
        fps=20.0,
        tracking_enabled=False,
    )

    history = store.get_history(limit=10)

    assert len(history) == 1
    assert history[0]["detection_count"] == 0
    assert history[0]["class_name"] is None


def test_history_limit_validation(tmp_path) -> None:
    store = DetectionEventStore(tmp_path / "history.db")

    with pytest.raises(ValueError):
        store.get_history(limit=0)


def test_record_result_rejects_negative_fps(tmp_path) -> None:
    store = DetectionEventStore(tmp_path / "history.db")

    with pytest.raises(ValueError):
        store.record_result(
            result=create_detection_result(),
            fps=-1.0,
            tracking_enabled=False,
        )


def test_csv_export_contains_detection_fields(tmp_path) -> None:
    store = DetectionEventStore(tmp_path / "history.db")

    store.record_result(
        result=create_tracking_result(),
        fps=16.4,
        tracking_enabled=True,
        timestamp="2026-12-23T12:00:00+00:00",
    )

    output_path = tmp_path / "exports" / "detections.csv"
    exported_path = store.export_csv(output_path)

    assert exported_path.is_file()

    with output_path.open(
        newline="",
        encoding="utf-8",
    ) as csv_file:
        rows = list(csv.DictReader(csv_file))

    assert len(rows) == 1
    assert rows[0]["class_name"] == "person"
    assert rows[0]["track_id"] == "7"
    assert rows[0]["confidence"] == "0.91"

