from __future__ import annotations

from collections import deque
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .vehicle_detection import Detection


class EmergencyDetector:
    """
    Detect emergency vehicles using either class labels (if available)
    or flashing red-blue light heuristic from ROI.
    """

    def __init__(self) -> None:
        self.label_keywords = ("ambulance", "fire", "police")
        self.score_history = deque(maxlen=8)

    def _red_blue_ratio(self, roi: np.ndarray) -> float:
        if roi.size == 0:
            return 0.0

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        red_low1 = np.array([0, 100, 100])
        red_high1 = np.array([10, 255, 255])
        red_low2 = np.array([160, 100, 100])
        red_high2 = np.array([179, 255, 255])
        blue_low = np.array([95, 120, 80])
        blue_high = np.array([130, 255, 255])

        red_mask = cv2.inRange(hsv, red_low1, red_high1) + cv2.inRange(hsv, red_low2, red_high2)
        blue_mask = cv2.inRange(hsv, blue_low, blue_high)

        total_pixels = max(roi.shape[0] * roi.shape[1], 1)
        red_ratio = float(np.count_nonzero(red_mask)) / total_pixels
        blue_ratio = float(np.count_nonzero(blue_mask)) / total_pixels
        return red_ratio + blue_ratio

    def detect_emergency(
        self,
        frame: np.ndarray,
        detections: List[Detection],
    ) -> Tuple[bool, Optional[int], float]:
        best_lane = None
        best_score = 0.0

        for det in detections:
            # If a custom model includes emergency labels, trust it directly.
            if any(keyword in det.class_name for keyword in self.label_keywords):
                return True, det.lane_id, 1.0

            x1, y1, x2, y2 = det.bbox
            roi = frame[y1:y2, x1:x2]
            score = self._red_blue_ratio(roi)

            if score > best_score:
                best_score = score
                best_lane = det.lane_id

        self.score_history.append(best_score)

        if len(self.score_history) < 4:
            return False, None, best_score

        avg_score = float(np.mean(self.score_history))
        variance_score = float(np.var(self.score_history))

        # Heuristic: sustained red-blue lights + intensity variation indicates siren flashing.
        is_emergency = avg_score > 0.05 and variance_score > 0.0003
        return is_emergency, best_lane if is_emergency else None, best_score
