from collections import deque
from dataclasses import dataclass
from time import perf_counter

import numpy as np


@dataclass(frozen=True)
class PerformanceSnapshot:
    fps: float
    average_fps: float
    inference_latency_ms: float
    average_inference_latency_ms: float
    p95_inference_latency_ms: float
    active_tracks: int


class PerformanceMonitor:
    def __init__(self, window_size: int = 100) -> None:
        if window_size <= 0:
            raise ValueError("Window size must be positive.")

        self.window_size = window_size
        self.frame_times: deque[float] = deque(maxlen=window_size)
        self.inference_times: deque[float] = deque(
            maxlen=window_size
        )
        self.previous_frame_time: float | None = None

    def update(
        self,
        inference_latency_ms: float,
        active_tracks: int,
    ) -> PerformanceSnapshot:
        current_time = perf_counter()

        if self.previous_frame_time is None:
            fps = 0.0
        else:
            elapsed = current_time - self.previous_frame_time
            fps = 1.0 / elapsed if elapsed > 0 else 0.0

        self.previous_frame_time = current_time

        self.frame_times.append(fps)
        self.inference_times.append(inference_latency_ms)

        valid_fps = [value for value in self.frame_times if value > 0]

        average_fps = (
            sum(valid_fps) / len(valid_fps)
            if valid_fps
            else 0.0
        )

        average_latency = (
            sum(self.inference_times) / len(self.inference_times)
            if self.inference_times
            else 0.0
        )

        p95_latency = (
            float(np.percentile(self.inference_times, 95))
            if self.inference_times
            else 0.0
        )

        return PerformanceSnapshot(
            fps=fps,
            average_fps=average_fps,
            inference_latency_ms=inference_latency_ms,
            average_inference_latency_ms=average_latency,
            p95_inference_latency_ms=p95_latency,
            active_tracks=active_tracks,
        )
