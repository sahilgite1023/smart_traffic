from __future__ import annotations

from typing import Dict, Tuple


def _density_from_count(count: int, low_threshold: int, medium_threshold: int) -> str:
    """Map vehicle count to density category."""
    if count <= low_threshold:
        return "Low"
    if count <= medium_threshold:
        return "Medium"
    return "High"


def calculate_lane_densities(lane_counts: Dict[int, int]) -> Dict[int, str]:
    """Classify density for each lane individually."""
    lane_density: Dict[int, str] = {}
    for lane_id, count in lane_counts.items():
        lane_density[lane_id] = _density_from_count(count, low_threshold=2, medium_threshold=5)
    return lane_density


def classify_traffic_density(total_vehicle_count: int, lane_counts: Dict[int, int]) -> Tuple[str, Dict[int, str]]:
    """Return overall density and per-lane density labels."""
    lane_density = calculate_lane_densities(lane_counts)
    overall_density = _density_from_count(total_vehicle_count, low_threshold=8, medium_threshold=18)
    return overall_density, lane_density


def congestion_score(lane_counts: Dict[int, int]) -> float:
    """A basic congestion score in range [0, 1] for optimization logic."""
    if not lane_counts:
        return 0.0
    max_expected = max(8 * len(lane_counts), 1)
    return min(sum(lane_counts.values()) / max_expected, 1.0)
