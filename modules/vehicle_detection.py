from __future__ import annotations

import logging
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np
from ultralytics import YOLO


LOGGER = logging.getLogger(__name__)


@dataclass
class Detection:
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]
    lane_id: int


class VehicleDetector:
    """YOLOv8-based vehicle detector with multi-lane counting."""

    def __init__(self, model_path: str = "yolov8n.pt", confidence: float = 0.35, lane_count: int = 3) -> None:
        self.model_path = model_path
        self.model = self._load_model(model_path)
        self.confidence = confidence
        self.lane_count = max(1, lane_count)
        self.target_classes = {
            "car",
            "motorcycle",
            "bus",
            "truck",
            # Included for compatibility if custom models expose these labels.
            "ambulance",
            "fire truck",
            "police",
            "police car",
        }

    def _load_model(self, model_path: str) -> YOLO:
        """Load YOLOv8 safely and recover from a corrupted local weight file."""
        candidates = [Path(model_path)]
        if Path(model_path).name == model_path:
            candidates.append(Path.cwd() / model_path)

        try:
            LOGGER.info("Loading YOLO model from %s", model_path)
            return YOLO(model_path)
        except Exception as exc:
            message = str(exc).lower()
            corrupted_archive = "pytorchstreamreader failed reading zip archive" in message
            local_file = next((candidate for candidate in candidates if candidate.exists()), None)

            if local_file is not None and corrupted_archive:
                LOGGER.warning("Detected corrupted model file %s. Removing and redownloading.", local_file)
                try:
                    local_file.unlink()
                except OSError:
                    LOGGER.exception("Failed to remove corrupted model file %s", local_file)

            LOGGER.info("Retrying YOLO model load with fresh download fallback.")
            try:
                return YOLO(model_path)
            except Exception:
                LOGGER.exception("YOLO model could not be loaded from %s", model_path)
                raise RuntimeError(
                    f"Unable to load YOLO model from {model_path}. If a local file is corrupted, delete it and try again."
                ) from exc

    def _get_lane_id(self, center_x: int, frame_width: int) -> int:
        lane_width = frame_width / self.lane_count
        lane = int(center_x / lane_width) + 1
        return min(max(lane, 1), self.lane_count)

    def detect_vehicles(self, frame: np.ndarray) -> Tuple[List[Detection], Dict[int, int], np.ndarray]:
        height, width = frame.shape[:2]
        results = self.model.predict(frame, conf=self.confidence, verbose=False, imgsz=640)

        detections: List[Detection] = []
        lane_counts = {lane: 0 for lane in range(1, self.lane_count + 1)}
        annotated = frame.copy()

        if not results:
            return detections, lane_counts, annotated

        result = results[0]
        names = result.names

        for box in result.boxes:
            cls_idx = int(box.cls[0])
            conf = float(box.conf[0])
            class_name = str(names.get(cls_idx, str(cls_idx))).lower()

            if class_name not in self.target_classes:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(width - 1, x2)
            y2 = min(height - 1, y2)

            center_x = (x1 + x2) // 2
            lane_id = self._get_lane_id(center_x, width)
            lane_counts[lane_id] += 1

            detections.append(
                Detection(
                    class_name=class_name,
                    confidence=conf,
                    bbox=(x1, y1, x2, y2),
                    lane_id=lane_id,
                )
            )

            cv2.rectangle(annotated, (x1, y1), (x2, y2), (40, 220, 80), 2)
            cv2.putText(
                annotated,
                f"{class_name} {conf:.2f} L{lane_id}",
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
            )

        # Draw lane separators for easier monitoring.
        for i in range(1, self.lane_count):
            x = int((width / self.lane_count) * i)
            cv2.line(annotated, (x, 0), (x, height), (255, 180, 0), 2)

        cv2.putText(
            annotated,
            f"Vehicles: {len(detections)}",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )

        return detections, lane_counts, annotated
