from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


LOGGER = logging.getLogger(__name__)


def _bin_count(value: int) -> int:
    # 0, 1-3, 4-7, 8+
    if value <= 0:
        return 0
    if value <= 3:
        return 1
    if value <= 7:
        return 2
    return 3


def _bin_wait(value: int) -> int:
    # seconds waited: 0, 1-5, 6-15, 16+
    if value <= 0:
        return 0
    if value <= 5:
        return 1
    if value <= 15:
        return 2
    return 3


def discretize_state(raw_state: Tuple[int, ...]) -> Tuple[int, ...]:
    """Discretize continuous-ish state to keep the Q-table small."""
    # raw_state = (cN,cS,cE,cW, wN,wS,wE,wW, current_green)
    if len(raw_state) < 9:
        raw_state = tuple(list(raw_state) + [0] * (9 - len(raw_state)))

    counts = [_bin_count(int(x)) for x in raw_state[0:4]]
    waits = [_bin_wait(int(x)) for x in raw_state[4:8]]
    current_green = int(raw_state[8])
    current_green = max(0, min(3, current_green))
    return tuple(counts + waits + [current_green])


@dataclass
class AgentConfig:
    alpha: float = 0.2
    gamma: float = 0.95
    epsilon: float = 1.0
    epsilon_decay: float = 0.995
    epsilon_min: float = 0.05


class QLearningAgent:
    """Tabular Q-learning agent for 4 actions (North/South/East/West)."""

    def __init__(self, action_count: int = 4, config: AgentConfig | None = None) -> None:
        self.action_count = int(action_count)
        self.config = config or AgentConfig()
        self.q: Dict[Tuple[int, ...], np.ndarray] = {}

    def _ensure_state(self, state: Tuple[int, ...]) -> np.ndarray:
        key = discretize_state(state)
        if key not in self.q:
            self.q[key] = np.zeros(self.action_count, dtype=np.float32)
        return self.q[key]

    def act(self, state: Tuple[int, ...], training: bool = True, forced_action: int | None = None) -> int:
        if forced_action is not None:
            return int(max(0, min(self.action_count - 1, forced_action)))

        q_values = self._ensure_state(state)
        epsilon = self.config.epsilon if training else 0.0

        if training and np.random.rand() < epsilon:
            return int(np.random.randint(0, self.action_count))
        return int(np.argmax(q_values))

    def update(self, state: Tuple[int, ...], action: int, reward: float, next_state: Tuple[int, ...]) -> None:
        action = int(max(0, min(self.action_count - 1, action)))
        q_s = self._ensure_state(state)
        q_next = self._ensure_state(next_state)

        td_target = float(reward) + self.config.gamma * float(np.max(q_next))
        td_error = td_target - float(q_s[action])
        q_s[action] = float(q_s[action]) + self.config.alpha * td_error

        # Decay exploration.
        if self.config.epsilon > self.config.epsilon_min:
            self.config.epsilon *= self.config.epsilon_decay
            self.config.epsilon = max(self.config.epsilon, self.config.epsilon_min)

    def save(self, path: str) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "action_count": self.action_count,
            "config": self.config,
            "q": {k: v.tolist() for k, v in self.q.items()},
        }
        with target.open("wb") as f:
            pickle.dump(payload, f)
        LOGGER.info("Saved Q-table to %s (states=%d)", target, len(self.q))

    @classmethod
    def load(cls, path: str) -> "QLearningAgent":
        src = Path(path)
        with src.open("rb") as f:
            payload = pickle.load(f)

        agent = cls(action_count=int(payload.get("action_count", 4)), config=payload.get("config"))
        q_raw = payload.get("q", {})
        for key, values in q_raw.items():
            agent.q[tuple(key)] = np.array(values, dtype=np.float32)
        LOGGER.info("Loaded Q-table from %s (states=%d)", src, len(agent.q))
        return agent