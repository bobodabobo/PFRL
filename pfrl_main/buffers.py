from __future__ import annotations

from collections import deque

import numpy as np


class RunningStateNormalizer:
    def __init__(self, dimension: int, epsilon: float = 1e-6) -> None:
        self.count = 0
        self.mean = np.zeros(int(dimension), dtype=np.float64)
        self.m2 = np.zeros(int(dimension), dtype=np.float64)
        self.epsilon = float(epsilon)

    def update(self, state: np.ndarray) -> None:
        value = np.asarray(state, dtype=np.float64)
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (value - self.mean)

    def normalize(self, states: np.ndarray) -> np.ndarray:
        values = np.asarray(states, dtype=np.float32)
        if self.count < 2:
            return values.copy()
        variance = self.m2 / (self.count - 1)
        return ((values - self.mean) / np.sqrt(np.maximum(variance, self.epsilon))).astype(np.float32)


class ReplayBuffer:
    def __init__(self, capacity: int, state_dim: int, seed: int) -> None:
        self.capacity = int(capacity)
        self.rng = np.random.default_rng(int(seed))
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.size = 0
        self.pointer = 0

    def push(self, state, action, reward, next_state, done) -> None:
        index = self.pointer
        self.states[index] = state
        self.actions[index] = action
        self.rewards[index] = reward
        self.next_states[index] = next_state
        self.dones[index] = done
        self.pointer = (index + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        indices = self.rng.integers(0, self.size, size=int(batch_size))
        return (
            self.states[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_states[indices],
            self.dones[indices],
        )

    def __len__(self) -> int:
        return self.size


class FiniteHorizonAccumulator:
    def __init__(self, horizon: int, gamma: float) -> None:
        self.horizon = int(horizon)
        self.gamma = float(gamma)
        self.denominator = sum(self.gamma**step for step in range(self.horizon))
        self.queue: deque[tuple[np.ndarray, int, float]] = deque()

    def push(self, state: np.ndarray, action: int, reward: float, done: bool):
        self.queue.append((np.asarray(state, dtype=np.float32).copy(), int(action), float(reward)))
        ready = None
        if len(self.queue) >= self.horizon:
            target = sum((self.gamma**index) * item[2] for index, item in enumerate(self.queue))
            state_0, action_0, _ = self.queue.popleft()
            ready = state_0, action_0, target / self.denominator
        if done:
            self.queue.clear()
        return ready


class FiniteHorizonBuffer:
    def __init__(self, capacity: int, state_dim: int, seed: int) -> None:
        self.capacity = int(capacity)
        self.rng = np.random.default_rng(int(seed))
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.targets = np.zeros(capacity, dtype=np.float32)
        self.size = 0
        self.pointer = 0

    def push(self, item) -> tuple[float, float | None] | None:
        if item is None:
            return None
        state, action, target = item
        g_in = float(target)
        g_out = float(self.targets[self.pointer]) if self.size == self.capacity else None
        index = self.pointer
        self.states[index] = state
        self.actions[index] = action
        self.targets[index] = target
        self.pointer = (index + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        return g_in, g_out

    def sample(self, batch_size: int):
        indices = self.rng.integers(0, self.size, size=int(batch_size))
        return self.states[indices], self.actions[indices], self.targets[indices]

    def __len__(self) -> int:
        return self.size
