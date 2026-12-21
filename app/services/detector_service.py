from time import perf_counter

import numpy as np
from ultralytics import YOLO

from app.core.config import DetectionConfig
from app.vision.models import (
    BoundingBox,
    Detection,
    DetectionResult,
)


class ObjectDetector:
    def __init__(
        self,
        config: DetectionConfig | None = None,
    ) -> None:
        self.config = config or DetectionConfig()

        self.model = YOLO(self.config.model_path)

        self.device = self._resolve_device()

    def _resolve_device(self) -> str:
        if self.config.device != "auto":
            return self.config.device

        import torch

        if torch.cuda.is_available():
            return "cuda"

        if torch.backends.mps.is_available():
            return "mps"

        return "cpu"

    @staticmethod
    def _validate_image(image: np.ndarray) -> None:
        if not isinstance(image, np.ndarray):
            raise TypeError("Image must be a NumPy array.")

        if image.size == 0:
            raise ValueError("Image cannot be empty.")

        if image.ndim != 3:
            raise ValueError(
                "Image must have three dimensions: height, width, channels."
            )

        if image.shape[2] != 3:
            raise ValueError(
                "Image must contain three color channels (BGR)."
            )

        if image.dtype != np.uint8:
            raise ValueError("Image must use uint8 pixel values.")

    def detect(self, image: np.ndarray) -> DetectionResult:
        self._validate_image(image)

        image_height, image_width = image.shape[:2]

        start_time = perf_counter()

        results = self.model.predict(
            source=image,
            conf=self.config.confidence_threshold,
            imgsz=self.config.image_size,
            device=self.device,
            verbose=False,
        )

        inference_latency_ms = (
            perf_counter() - start_time
        ) * 1000.0

        detections: list[Detection] = []

        for result in results:
            boxes = result.boxes

            if boxes is None:
                continue

            for box in boxes:
                class_id = int(box.cls.item())
                confidence = float(box.conf.item())

                coordinates = box.xyxy[0].tolist()

                class_name = result.names[class_id]

                detection = Detection(
                    class_id=class_id,
                    class_name=str(class_name),
                    confidence=confidence,
                    bounding_box=BoundingBox(
                        x1=float(coordinates[0]),
                        y1=float(coordinates[1]),
                        x2=float(coordinates[2]),
                        y2=float(coordinates[3]),
                    ),
                )

                detections.append(detection)

        return DetectionResult(
            detections=tuple(detections),
            image_width=image_width,
            image_height=image_height,
            inference_latency_ms=inference_latency_ms,
        )
