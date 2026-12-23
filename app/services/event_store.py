
import csv
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.vision.models import DetectionResult
from app.vision.tracking_models import TrackingResult


class DetectionEventStore:
    def __init__(self, database_path: str | Path) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self.database_path,
            timeout=10.0,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def initialize(self) -> None:
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")

            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS detection_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    image_width INTEGER NOT NULL,
                    image_height INTEGER NOT NULL,
                    detection_count INTEGER NOT NULL,
                    inference_latency_ms REAL NOT NULL,
                    fps REAL NOT NULL,
                    tracking_enabled INTEGER NOT NULL
                )
                """
            )

            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS detections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id INTEGER NOT NULL,
                    track_id INTEGER,
                    class_id INTEGER NOT NULL,
                    class_name TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    x1 REAL NOT NULL,
                    y1 REAL NOT NULL,
                    x2 REAL NOT NULL,
                    y2 REAL NOT NULL,
                    FOREIGN KEY(event_id)
                        REFERENCES detection_events(id)
                        ON DELETE CASCADE
                )
                """
            )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS
                idx_detection_events_timestamp
                ON detection_events(timestamp)
                """
            )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS
                idx_detections_class_name
                ON detections(class_name)
                """
            )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS
                idx_detections_track_id
                ON detections(track_id)
                """
            )

    def record_result(
        self,
        result: DetectionResult | TrackingResult,
        fps: float,
        tracking_enabled: bool,
        timestamp: str | None = None,
    ) -> int:
        if fps < 0:
            raise ValueError("FPS cannot be negative.")

        if result.inference_latency_ms < 0:
            raise ValueError("Inference latency cannot be negative.")

        if timestamp is None:
            timestamp = datetime.now(UTC).isoformat()

        if tracking_enabled:
            detections = result.tracked_detections
        else:
            detections = result.detections

        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO detection_events (
                    timestamp,
                    image_width,
                    image_height,
                    detection_count,
                    inference_latency_ms,
                    fps,
                    tracking_enabled
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    timestamp,
                    result.image_width,
                    result.image_height,
                    result.detection_count,
                    result.inference_latency_ms,
                    fps,
                    int(tracking_enabled),
                ),
            )

            event_id = int(cursor.lastrowid)

            detection_rows = []

            for detection in detections:
                box = detection.bounding_box

                track_id = (
                    detection.track_id
                    if tracking_enabled
                    else None
                )

                detection_rows.append(
                    (
                        event_id,
                        track_id,
                        detection.class_id,
                        detection.class_name,
                        detection.confidence,
                        box.x1,
                        box.y1,
                        box.x2,
                        box.y2,
                    )
                )

            if detection_rows:
                connection.executemany(
                    """
                    INSERT INTO detections (
                        event_id,
                        track_id,
                        class_id,
                        class_name,
                        confidence,
                        x1,
                        y1,
                        x2,
                        y2
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    detection_rows,
                )

        return event_id

    def get_history(self, limit: int = 100) -> list[dict[str, Any]]:
        if limit <= 0:
            raise ValueError("History limit must be positive.")

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT
                    e.id AS event_id,
                    e.timestamp,
                    e.image_width,
                    e.image_height,
                    e.detection_count,
                    e.inference_latency_ms,
                    e.fps,
                    e.tracking_enabled,
                    d.id AS detection_id,
                    d.track_id,
                    d.class_id,
                    d.class_name,
                    d.confidence,
                    d.x1,
                    d.y1,
                    d.x2,
                    d.y2
                FROM detection_events AS e
                LEFT JOIN detections AS d
                    ON d.event_id = e.id
                ORDER BY e.id DESC, d.id ASC
                LIMIT ?
                """,
                (limit * 100,),
            ).fetchall()

        return [dict(row) for row in rows]

    def export_csv(self, output_path: str | Path) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT
                    e.id AS event_id,
                    e.timestamp,
                    e.image_width,
                    e.image_height,
                    e.detection_count,
                    e.inference_latency_ms,
                    e.fps,
                    e.tracking_enabled,
                    d.track_id,
                    d.class_id,
                    d.class_name,
                    d.confidence,
                    d.x1,
                    d.y1,
                    d.x2,
                    d.y2
                FROM detection_events AS e
                LEFT JOIN detections AS d
                    ON d.event_id = e.id
                ORDER BY e.id ASC, d.id ASC
                """
            ).fetchall()

        fieldnames = [
            "event_id",
            "timestamp",
            "image_width",
            "image_height",
            "detection_count",
            "inference_latency_ms",
            "fps",
            "tracking_enabled",
            "track_id",
            "class_id",
            "class_name",
            "confidence",
            "x1",
            "y1",
            "x2",
            "y2",
        ]

        with output_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=fieldnames,
            )
            writer.writeheader()
            writer.writerows(dict(row) for row in rows)

        return output_path

