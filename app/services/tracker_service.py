
from time import perf_counter

import numpy as np

from app.services.detector_service import ObjectDetector
from app.vision.models import BoundingBox
from app.vision.tracking_models import TrackedDetection, TrackingResult


class ObjectTracker:
    def __init__(self, detector: ObjectDetector) -> None:
        self.detector = detector
        self.model = detector.model
        self.config = detector.config
        self.device = detector.device

    def track(self, image: np.ndarray) -> TrackingResult:
        self.detector._validate_image(image)

        image_height, image_width = image.shape[:2]

        start_time = perf_counter()

        results = self.model.track(
            source=image,
            persist=True,
            tracker="bytetrack.yaml",
            conf=self.config.confidence_threshold,
            imgsz=self.config.image_size,
            device=self.device,
            verbose=False,
        )

        inference_latency_ms = (
            perf_counter() - start_time
        ) * 1000.0

        tracked_detections: list[TrackedDetection] = []

        for result in results:
            boxes = result.boxes

            if boxes is None:
                continue

            track_ids = getattr(boxes, "id", None)

            for index, box in enumerate(boxes):
                class_id = int(box.cls.item())
                confidence = float(box.conf.item())
                coordinates = box.xyxy[0].tolist()

                track_id = None

                if track_ids is not None:
                    track_id_value = track_ids[index]

                    if hasattr(track_id_value, "item"):
                        track_id_value = track_id_value.item()

                    track_id = int(track_id_value)

                tracked_detections.append(
                    TrackedDetection(
                        track_id=track_id,
                        class_id=class_id,
                        class_name=str(result.names[class_id]),
                        confidence=confidence,
                        bounding_box=BoundingBox(
                            x1=float(coordinates[0]),
                            y1=float(coordinates[1]),
                            x2=float(coordinates[2]),
                            y2=float(coordinates[3]),
                        ),
                    )
                )

        return TrackingResult(
            tracked_detections=tuple(tracked_detections),
            image_width=image_width,
            image_height=image_height,
            inference_latency_ms=inference_latency_ms,
        )

