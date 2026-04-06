from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass
class SignalDecision:
    active_lane: int
    signal_time_sec: int
    mode: str
    note: str


class SignalController:
    """Adaptive signal controller with emergency override."""

    def __init__(self, min_green: int = 15, max_green: int = 90) -> None:
        self.min_green = min_green
        self.max_green = max_green

    def _density_to_time(self, density: str, count: int) -> int:
        # Rule-based mapping that scales with traffic volume.
        base_map = {
            "Low": 20,
            "Medium": 40,
            "High": 65,
        }
        base = base_map.get(density, 30)
        adaptive_bonus = min(count * 2, 20)
        return max(self.min_green, min(base + adaptive_bonus, self.max_green))

    def decide(
        self,
        lane_counts: Dict[int, int],
        overall_density: str,
        emergency_lane: Optional[int] = None,
    ) -> SignalDecision:
        if not lane_counts:
            return SignalDecision(active_lane=1, signal_time_sec=self.min_green, mode="NORMAL", note="No traffic detected")

        if emergency_lane is not None:
            return SignalDecision(
                active_lane=emergency_lane,
                signal_time_sec=self.max_green,
                mode="EMERGENCY_OVERRIDE",
                note=f"Emergency vehicle priority for lane {emergency_lane}",
            )

        most_congested_lane = max(lane_counts, key=lane_counts.get)
        vehicle_count = lane_counts[most_congested_lane]
        signal_time = self._density_to_time(overall_density, vehicle_count)

        return SignalDecision(
            active_lane=most_congested_lane,
            signal_time_sec=signal_time,
            mode="ADAPTIVE",
            note=f"Lane {most_congested_lane} selected based on congestion",
        )
