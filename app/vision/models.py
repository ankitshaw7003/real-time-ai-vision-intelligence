from dataclasses import dataclass


@dataclass(frozen=True)
class BoundingBox:
    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        if self.x2 < self.x1:
            raise ValueError("x2 must be greater than or equal to x1.")

        if self.y2 < self.y1:
            raise ValueError("y2 must be greater than or equal to y1.")


@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bounding_box: BoundingBox

    def __post_init__(self) -> None:
        if self.class_id < 0:
            raise ValueError("Class ID cannot be negative.")

        if not self.class_name.strip():
            raise ValueError("Class name cannot be empty.")

        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("Confidence must be between 0 and 1.")


@dataclass(frozen=True)
class DetectionResult:
    detections: tuple[Detection, ...]
    image_width: int
    image_height: int
    inference_latency_ms: float

    @property
    def detection_count(self) -> int:
        return len(self.detections)

    @property
    def detected_classes(self) -> tuple[str, ...]:
        return tuple(
            detection.class_name
            for detection in self.detections
        )
