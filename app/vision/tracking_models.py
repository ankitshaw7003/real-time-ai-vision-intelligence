from dataclasses import dataclass

from app.vision.models import BoundingBox


@dataclass(frozen=True)
class TrackedDetection:
    track_id: int | None
    class_id: int
    class_name: str
    confidence: float
    bounding_box: BoundingBox

    def __post_init__(self) -> None:
        if self.track_id is not None and self.track_id < 0:
            raise ValueError("Track ID cannot be negative.")

        if self.class_id < 0:
            raise ValueError("Class ID cannot be negative.")

        if not self.class_name.strip():
            raise ValueError("Class name cannot be empty.")

        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("Confidence must be between 0 and 1.")


@dataclass(frozen=True)
class TrackingResult:
    tracked_detections: tuple[TrackedDetection, ...]
    image_width: int
    image_height: int
    inference_latency_ms: float

    @property
    def detection_count(self) -> int:
        return len(self.tracked_detections)

    @property
    def active_track_count(self) -> int:
        return len(
            {
                detection.track_id
                for detection in self.tracked_detections
                if detection.track_id is not None
            }
        )

    @property
    def detected_classes(self) -> tuple[str, ...]:
        return tuple(
            detection.class_name
            for detection in self.tracked_detections
        )
