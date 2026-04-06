from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


LANES = ["North", "South", "East", "West"]


@dataclass
class StepInfo:
    phase: str
    active_green: Optional[int]
    requested_green: int
    emergency_override: bool
    reward: float


class IntersectionEnv:
    """A lightweight RL environment for a 4-way intersection.

    Notes (practical + beginner-friendly):
    - We use real detections (vehicle counts) as observations.
    - Waiting time is tracked internally as "seconds waited" per lane.
    - Yellow phase lasts a fixed number of steps (default 3 seconds).
    """

    def __init__(self, step_duration_sec: float = 1.0, yellow_duration_sec: float = 3.0) -> None:
        self.step_duration_sec = float(step_duration_sec)
        self.yellow_steps = max(1, int(round(float(yellow_duration_sec) / self.step_duration_sec)))

        self.waiting_time_sec = [0.0, 0.0, 0.0, 0.0]
        self.current_green = 0
        self.phase = "GREEN"  # GREEN or YELLOW
        self._yellow_remaining = 0
        self._scheduled_green: Optional[int] = None

        self._prev_counts = [0, 0, 0, 0]

    def reset(self) -> Tuple[Tuple[int, ...], Dict]:
        self.waiting_time_sec = [0.0, 0.0, 0.0, 0.0]
        self.current_green = 0
        self.phase = "GREEN"
        self._yellow_remaining = 0
        self._scheduled_green = None
        self._prev_counts = [0, 0, 0, 0]
        return self.get_state([0, 0, 0, 0]), {}

    def get_state(self, lane_vehicle_counts: List[int]) -> Tuple[int, ...]:
        """State: vehicle count + waiting time + current green."""
        lane_vehicle_counts = (lane_vehicle_counts + [0, 0, 0, 0])[:4]
        waiting = [int(round(t)) for t in self.waiting_time_sec]
        return tuple(lane_vehicle_counts + waiting + [int(self.current_green)])

    def _apply_yellow_if_needed(self, requested_green: int, emergency_override: bool) -> None:
        if emergency_override:
            self.phase = "GREEN"
            self.current_green = requested_green
            self._yellow_remaining = 0
            self._scheduled_green = None
            return

        if self.phase == "YELLOW":
            self._yellow_remaining -= 1
            if self._yellow_remaining <= 0 and self._scheduled_green is not None:
                self.current_green = self._scheduled_green
                self.phase = "GREEN"
                self._scheduled_green = None
            return

        if requested_green != self.current_green:
            self.phase = "YELLOW"
            self._yellow_remaining = self.yellow_steps
            self._scheduled_green = requested_green

    def step(
        self,
        lane_vehicle_counts: List[int],
        requested_green: int,
        emergency_lane: Optional[int] = None,
    ) -> Tuple[Tuple[int, ...], float, bool, StepInfo]:
        """Run one RL step.

        Inputs:
        - lane_vehicle_counts: current detected vehicles in each lane [N,S,E,W]
        - requested_green: action from agent (0..3)
        - emergency_lane: if an emergency is detected, pass its lane index (0..3)
        """
        counts = (lane_vehicle_counts + [0, 0, 0, 0])[:4]
        counts = [max(0, int(x)) for x in counts]
        requested_green = int(max(0, min(3, requested_green)))

        emergency_override = emergency_lane is not None
        if emergency_override:
            requested_green = int(emergency_lane)

        self._apply_yellow_if_needed(requested_green, emergency_override)

        active_green: Optional[int] = self.current_green if self.phase == "GREEN" else None

        # Update waiting time.
        for idx in range(4):
            if active_green == idx:
                # Serving this lane: reduce waiting time faster.
                self.waiting_time_sec[idx] = max(0.0, self.waiting_time_sec[idx] - 2.0 * self.step_duration_sec)
            else:
                if counts[idx] > 0:
                    self.waiting_time_sec[idx] += self.step_duration_sec
                else:
                    # Small decay when lane is empty.
                    self.waiting_time_sec[idx] = max(0.0, self.waiting_time_sec[idx] - self.step_duration_sec)

        # Reward shaping: prefer fewer vehicles and lower waiting times.
        total_now = sum(counts)
        total_prev = sum(self._prev_counts)
        delta = total_prev - total_now

        wait_penalty = 0.05 * sum(self.waiting_time_sec)
        congestion_penalty = 0.25 * total_now
        flow_bonus = 1.5 * delta
        reward = float(flow_bonus - wait_penalty - congestion_penalty)

        if emergency_lane is not None:
            if active_green == emergency_lane:
                reward += 10.0
            else:
                reward -= 10.0

        self._prev_counts = counts

        next_state = self.get_state(counts)
        done = False

        info = StepInfo(
            phase=self.phase,
            active_green=active_green,
            requested_green=requested_green,
            emergency_override=emergency_override,
            reward=reward,
        )

        return next_state, reward, done, info