from dataclasses import dataclass


@dataclass(frozen=True)
class DetectionConfig:
    model_path: str = "yolov8n.pt"
    confidence_threshold: float = 0.45
    image_size: int = 640
    device: str = "auto"

    def __post_init__(self) -> None:
        if not self.model_path.strip():
            raise ValueError("Model path cannot be empty.")

        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ValueError(
                "Confidence threshold must be between 0.0 and 1.0."
            )

        if self.image_size <= 0:
            raise ValueError("Image size must be positive.")

        if self.device not in {"auto", "cpu", "mps", "cuda"}:
            raise ValueError(
                "Device must be auto, cpu, mps, or cuda."
            )
