"""Agente DQN com política compartilhada e exploração epsilon-greedy."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn

from src.models.dqn.network import QNetwork
from src.models.dqn.replay_buffer import ReplayBuffer


class SharedDQNAgent:
    """Uma única DQN consultada e atualizada pelas experiências de todos os trabalhadores."""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        hidden_dims: Sequence[int],
        learning_rate: float,
        gamma: float,
        gradient_clip: float,
        device: str,
        seed: int,
        algorithm: str = "dqn",
    ):
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.gamma = float(gamma)
        self.gradient_clip = float(gradient_clip)
        self.device = torch.device(device)
        self.hidden_dims = list(hidden_dims)
        self.algorithm = algorithm.lower()
        if self.algorithm not in {"dqn", "double_dqn"}:
            raise ValueError("algorithm deve ser 'dqn' ou 'double_dqn'.")
        self.rng = np.random.default_rng(seed)

        torch.manual_seed(seed)
        self.online = QNetwork(observation_dim, action_dim, hidden_dims).to(self.device)
        self.target = QNetwork(observation_dim, action_dim, hidden_dims).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=learning_rate)
        self.loss_fn = nn.SmoothL1Loss()
        self.updates = 0

    def select_action(
        self,
        observation: np.ndarray,
        action_mask: np.ndarray,
        epsilon: float,
        action_groups: np.ndarray | None = None,
        market_epsilon: float = 0.0,
        first_market_action: int | None = None,
    ) -> int:
        valid_actions = np.flatnonzero(action_mask)
        if valid_actions.size == 0:
            return 0
        if market_epsilon > 0 and first_market_action is not None:
            valid_market_actions = valid_actions[valid_actions >= first_market_action]
            if valid_market_actions.size and self.rng.random() < market_epsilon:
                return int(self.rng.choice(valid_market_actions))
        if epsilon > 0 and self.rng.random() < epsilon:
            if action_groups is not None:
                if len(action_groups) != self.action_dim:
                    raise ValueError("action_groups deve ter um grupo por ação.")
                valid_groups = np.unique(action_groups[valid_actions])
                selected_group = self.rng.choice(valid_groups)
                valid_actions = valid_actions[action_groups[valid_actions] == selected_group]
            return int(self.rng.choice(valid_actions))

        obs_tensor = torch.as_tensor(observation, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            q_values = self.online(obs_tensor.unsqueeze(0)).squeeze(0)
        invalid = torch.as_tensor(~action_mask, dtype=torch.bool, device=self.device)
        q_values = q_values.masked_fill(invalid, -torch.inf)
        return int(q_values.argmax().item())

    def update(self, replay_buffer: ReplayBuffer, batch_size: int) -> dict[str, float]:
        batch = replay_buffer.sample(batch_size)
        observations = self._tensor(batch["observations"])
        actions = torch.as_tensor(batch["actions"], dtype=torch.long, device=self.device)
        rewards = self._tensor(batch["rewards"])
        next_observations = self._tensor(batch["next_observations"])
        dones = self._tensor(batch["dones"])
        n_steps = self._tensor(batch["n_steps"])
        next_masks = torch.as_tensor(
            batch["next_action_masks"], dtype=torch.bool, device=self.device
        )

        predicted = self.online(observations).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            target_values = self.target(next_observations).masked_fill(~next_masks, -torch.inf)
            if self.algorithm == "double_dqn":
                online_next = self.online(next_observations).masked_fill(~next_masks, -torch.inf)
                next_actions = online_next.argmax(dim=1, keepdim=True)
                target_next = target_values.gather(1, next_actions).squeeze(1)
            else:
                target_next = target_values.max(dim=1).values
            discounts = torch.pow(self.gamma, n_steps)
            targets = rewards + discounts * (1.0 - dones) * target_next

        loss = self.loss_fn(predicted, targets)
        self.optimizer.zero_grad()
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(self.online.parameters(), self.gradient_clip)
        self.optimizer.step()
        self.updates += 1

        td_error = (targets - predicted).detach().abs().mean().item()
        return {
            "loss": float(loss.item()),
            "td_error": float(td_error),
            "gradient_norm": float(gradient_norm),
            "q_mean": float(predicted.detach().mean().item()),
        }

    def sync_target(self) -> None:
        self.target.load_state_dict(self.online.state_dict())

    @property
    def uses_gpu(self) -> bool:
        return self.device.type == "cuda"

    def synchronize_device(self) -> None:
        """Espera operações CUDA pendentes antes de medir o throughput."""
        if self.uses_gpu:
            torch.cuda.synchronize(self.device)

    def device_metrics(self) -> dict[str, float]:
        if not self.uses_gpu:
            return {"gpu_memory_allocated_mb": 0.0, "gpu_memory_reserved_mb": 0.0}
        divisor = 1024**2
        return {
            "gpu_memory_allocated_mb": torch.cuda.memory_allocated(self.device) / divisor,
            "gpu_memory_reserved_mb": torch.cuda.memory_reserved(self.device) / divisor,
        }

    def save(self, path: Path, metadata: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": self.online.state_dict(),
                "observation_dim": self.observation_dim,
                "action_dim": self.action_dim,
                "hidden_dims": self.hidden_dims,
                "algorithm": self.algorithm,
                "updates": self.updates,
                "metadata": metadata,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path, device: str = "cpu") -> SharedDQNAgent:
        """Reconstrói uma política exportada para avaliação ou transferência."""
        checkpoint = torch.load(path, map_location=device)
        agent = cls(
            observation_dim=int(checkpoint["observation_dim"]),
            action_dim=int(checkpoint["action_dim"]),
            hidden_dims=checkpoint["hidden_dims"],
            learning_rate=1e-3,
            gamma=0.99,
            gradient_clip=10.0,
            device=device,
            seed=0,
            algorithm=checkpoint.get("algorithm", "dqn"),
        )
        agent.online.load_state_dict(checkpoint["model_state_dict"])
        agent.sync_target()
        agent.online.eval()
        agent.updates = int(checkpoint.get("updates", 0))
        return agent

    def _tensor(self, value: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(value, dtype=torch.float32, device=self.device)
