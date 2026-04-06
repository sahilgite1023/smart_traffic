from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

from .vehicle_detection import Detection


@dataclass
class TrafficSummary:
    total_vehicles: int
    class_counts: Dict[str, int]
    lane_counts: Dict[int, int]
    density: str
    signal_time_sec: int


def normalize_vehicle_label(label: str) -> str:
    label = label.lower().strip()
    if label in {"motorcycle", "bike", "bicycle"}:
        return "bike"
    if label == "car":
        return "car"
    if label == "bus":
        return "bus"
    if label == "truck":
        return "truck"
    if label in {"ambulance", "fire truck", "police", "police car"}:
        return label
    return label


def summarize_detections(detections: Iterable[Detection]) -> Dict[str, int]:
    counts = {"car": 0, "bike": 0, "bus": 0, "truck": 0, "ambulance": 0, "fire truck": 0, "police": 0, "police car": 0}
    for detection in detections:
        label = normalize_vehicle_label(detection.class_name)
        if label in counts:
            counts[label] += 1
    return counts


def traffic_density_from_count(total_vehicle_count: int) -> str:
    if total_vehicle_count <= 5:
        return "Low"
    if total_vehicle_count <= 12:
        return "Medium"
    return "High"


def signal_time_from_density(density: str, total_vehicle_count: int) -> int:
    base = {"Low": 20, "Medium": 35, "High": 55}.get(density, 25)
    bonus = min(total_vehicle_count * 2, 20)
    return min(max(base + bonus, 15), 90)


def build_traffic_summary(detections: List[Detection], lane_counts: Dict[int, int]) -> TrafficSummary:
    class_counts = summarize_detections(detections)
    total_vehicles = sum(class_counts.get(key, 0) for key in ("car", "bike", "bus", "truck"))
    density = traffic_density_from_count(total_vehicles)
    signal_time_sec = signal_time_from_density(density, total_vehicles)
    return TrafficSummary(
        total_vehicles=total_vehicles,
        class_counts=class_counts,
        lane_counts=lane_counts,
        density=density,
        signal_time_sec=signal_time_sec,
    )