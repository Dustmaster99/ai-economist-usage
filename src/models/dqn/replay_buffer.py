"""Replay buffer uniforme para experiências dos trabalhadores."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class NStepTransition:
    """Transição agregada com retorno descontado de até ``n`` passos."""

    observation: np.ndarray
    action: int
    reward: float
    next_observation: np.ndarray
    done: bool
    next_action_mask: np.ndarray
    n_steps: int


class NStepAccumulator:
    """Converte transições consecutivas de um agente em retornos n-step."""

    def __init__(self, n_step: int, gamma: float):
        if n_step < 1:
            raise ValueError("n_step deve ser pelo menos 1.")
        self.n_step = int(n_step)
        self.gamma = float(gamma)
        self._queue: deque[NStepTransition] = deque()

    def add(
        self,
        observation: np.ndarray,
        action: int,
        reward: float,
        next_observation: np.ndarray,
        done: bool,
        next_action_mask: np.ndarray,
    ) -> list[NStepTransition]:
        self._queue.append(
            NStepTransition(
                observation=observation,
                action=int(action),
                reward=float(reward),
                next_observation=next_observation,
                done=bool(done),
                next_action_mask=next_action_mask,
                n_steps=1,
            )
        )
        emitted: list[NStepTransition] = []
        if done:
            while self._queue:
                emitted.append(self._aggregate_prefix())
                self._queue.popleft()
        elif len(self._queue) >= self.n_step:
            emitted.append(self._aggregate_prefix())
            self._queue.popleft()
        return emitted

    def _aggregate_prefix(self) -> NStepTransition:
        first = self._queue[0]
        reward = 0.0
        last = first
        steps = 0
        for steps, transition in enumerate(self._queue, start=1):
            if steps > self.n_step:
                break
            reward += (self.gamma ** (steps - 1)) * transition.reward
            last = transition
            if transition.done:
                break
        return NStepTransition(
            observation=first.observation,
            action=first.action,
            reward=reward,
            next_observation=last.next_observation,
            done=last.done,
            next_action_mask=last.next_action_mask,
            n_steps=min(steps, self.n_step),
        )


class ReplayBuffer:
    """Buffer circular pré-alocado que mistura experiências de todos os agentes."""

    def __init__(
        self,
        capacity: int,
        observation_dim: int,
        action_dim: int,
        seed: int,
        market_fraction: float = 0.0,
        completed_cycle_fraction: float = 0.0,
        first_market_action: int | None = None,
        first_completed_cycle_action: int | None = None,
    ):
        self.capacity = int(capacity)
        self.observations = np.zeros((capacity, observation_dim), dtype=np.float32)
        self.next_observations = np.zeros_like(self.observations)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.n_steps = np.ones(capacity, dtype=np.int16)
        self.next_action_masks = np.ones((capacity, action_dim), dtype=np.bool_)
        self.market_transitions = np.zeros(capacity, dtype=np.bool_)
        self.completed_cycle_transitions = np.zeros(capacity, dtype=np.bool_)
        self.market_fraction = float(market_fraction)
        self.completed_cycle_fraction = float(completed_cycle_fraction)
        self.first_market_action = first_market_action
        self.first_completed_cycle_action = first_completed_cycle_action
        if not 0 <= self.market_fraction <= 1:
            raise ValueError("market_fraction deve estar em [0, 1].")
        if not 0 <= self.completed_cycle_fraction <= 1:
            raise ValueError("completed_cycle_fraction deve estar em [0, 1].")
        if self.market_fraction + self.completed_cycle_fraction > 1:
            raise ValueError(
                "market_fraction + completed_cycle_fraction não pode exceder 1."
            )
        self._position = 0
        self._size = 0
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self._size

    def add(
        self,
        observation: np.ndarray,
        action: int,
        reward: float,
        next_observation: np.ndarray,
        done: bool,
        next_action_mask: np.ndarray,
        n_steps: int = 1,
    ) -> None:
        index = self._position
        self.observations[index] = observation
        self.actions[index] = action
        self.rewards[index] = reward
        self.next_observations[index] = next_observation
        self.dones[index] = float(done)
        self.n_steps[index] = int(n_steps)
        self.next_action_masks[index] = next_action_mask
        self.market_transitions[index] = bool(
            self.first_market_action is not None and action >= self.first_market_action
        )
        self.completed_cycle_transitions[index] = bool(
            self.first_completed_cycle_action is not None
            and action >= self.first_completed_cycle_action
        )
        self._position = (self._position + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int) -> dict[str, np.ndarray]:
        if self._size < batch_size:
            raise ValueError("O replay buffer ainda não contém experiências suficientes.")
        indices = self._sample_indices(batch_size)
        return {
            "observations": self.observations[indices],
            "actions": self.actions[indices],
            "rewards": self.rewards[indices],
            "next_observations": self.next_observations[indices],
            "dones": self.dones[indices],
            "n_steps": self.n_steps[indices],
            "next_action_masks": self.next_action_masks[indices],
        }

    def _sample_indices(self, batch_size: int) -> np.ndarray:
        """Amostra cotas econômicas e completa o batch sem duplicar índices."""
        if self.market_fraction == 0 and self.completed_cycle_fraction == 0:
            return self._rng.choice(self._size, size=batch_size, replace=False)

        available = np.arange(self._size)
        completed_pool = available[self.completed_cycle_transitions[: self._size]]
        market_pool = available[
            self.market_transitions[: self._size]
            & ~self.completed_cycle_transitions[: self._size]
        ]
        selected: list[int] = []

        def take(pool: np.ndarray, desired: int) -> None:
            count = min(desired, len(pool))
            if count:
                selected.extend(
                    self._rng.choice(pool, size=count, replace=False).tolist()
                )

        take(completed_pool, round(batch_size * self.completed_cycle_fraction))
        take(market_pool, round(batch_size * self.market_fraction))
        remaining = batch_size - len(selected)
        if remaining:
            candidates = np.setdiff1d(
                available, np.asarray(selected, dtype=np.int64), assume_unique=False
            )
            selected.extend(
                self._rng.choice(candidates, size=remaining, replace=False).tolist()
            )
        self._rng.shuffle(selected)
        return np.asarray(selected, dtype=np.int64)
