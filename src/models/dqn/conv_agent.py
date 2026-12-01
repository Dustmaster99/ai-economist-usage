"""Agente DQN compartilhado com entrada convolucional."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn

from src.models.dqn.conv_network import ConvQNetwork
from src.models.dqn.replay_buffer import ReplayBuffer


class ConvSharedDQNAgent:
    """DQN que aprende uma representação latente conjunta dos mapas."""

    def __init__(
        self,
        spatial_shape: Sequence[int],
        vector_dim: int,
        action_dim: int,
        hidden_dims: Sequence[int],
        encoder_config: Mapping[str, Any],
        learning_rate: float,
        gamma: float,
        gradient_clip: float,
        device: str,
        seed: int,
        algorithm: str = "dqn",
        market_adapter_config: Mapping[str, Any] | None = None,
    ) -> None:
        self.spatial_shape = tuple(int(value) for value in spatial_shape)
        self.vector_dim = int(vector_dim)
        self.observation_dim = int(np.prod(self.spatial_shape)) + self.vector_dim
        self.action_dim = int(action_dim)
        self.hidden_dims = list(hidden_dims)
        self.encoder_config = dict(encoder_config)
        self.market_adapter_config = (
            dict(market_adapter_config) if market_adapter_config else None
        )
        self.gamma = float(gamma)
        self.gradient_clip = float(gradient_clip)
        self.device = torch.device(device)
        self.algorithm = algorithm.lower()
        if self.algorithm not in {"dqn", "double_dqn"}:
            raise ValueError("algorithm deve ser 'dqn' ou 'double_dqn'.")
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        def build_network() -> ConvQNetwork:
            return ConvQNetwork(
                spatial_shape=self.spatial_shape,
                vector_dim=self.vector_dim,
                action_dim=self.action_dim,
                conv_channels=self.encoder_config["channels"],
                conv_kernels=self.encoder_config["kernels"],
                conv_strides=self.encoder_config["strides"],
                conv_paddings=self.encoder_config["paddings"],
                latent_dim=int(self.encoder_config["latent_dim"]),
                hidden_dims=self.hidden_dims,
                market_adapter_config=self.market_adapter_config,
            )

        self.online = build_network().to(self.device)
        self.target = build_network().to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=learning_rate)
        self._learning_rate = float(learning_rate)
        self._output_gradient_hooks: list[Any] = []
        self.loss_fn = nn.SmoothL1Loss()
        self.updates = 0

    def set_encoder_trainable(self, trainable: bool) -> None:
        """Congela ou libera somente o encoder espacial da rede online."""
        for parameter in self.online.encoder.parameters():
            parameter.requires_grad = bool(trainable)

    def set_new_action_rows_only_trainable(self, first_new_action: int) -> None:
        """Treina apenas as linhas de saída das ações adicionadas na transferência."""
        if not 0 < first_new_action < self.action_dim:
            raise ValueError("first_new_action deve separar ações antigas e novas.")
        self._remove_output_gradient_hooks()
        for parameter in self.online.parameters():
            parameter.requires_grad = False
        if self.online.market_adapter is not None:
            for parameter in self.online.market_adapter.parameters():
                parameter.requires_grad = True
            return
        output = self._output_layer()
        output.weight.requires_grad = True
        output.bias.requires_grad = True
        weight_mask = torch.zeros_like(output.weight)
        bias_mask = torch.zeros_like(output.bias)
        weight_mask[first_new_action:] = 1
        bias_mask[first_new_action:] = 1
        self._output_gradient_hooks.extend(
            (
                output.weight.register_hook(lambda gradient: gradient * weight_mask),
                output.bias.register_hook(lambda gradient: gradient * bias_mask),
            )
        )

    def set_q_head_trainable(self, trainable: bool = True) -> None:
        """Libera a cabeça inteira sem alterar o estado treinável do encoder."""
        self._remove_output_gradient_hooks()
        for parameter in self.online.q_head.parameters():
            parameter.requires_grad = bool(trainable)
        if self.online.market_adapter is not None:
            for parameter in self.online.market_adapter.parameters():
                parameter.requires_grad = bool(trainable)

    def set_learning_rate(self, learning_rate: float) -> None:
        """Altera a taxa do Adam preservando os estados já acumulados."""
        learning_rate = float(learning_rate)
        if learning_rate <= 0:
            raise ValueError("learning_rate deve ser maior que zero.")
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate
        self._learning_rate = learning_rate

    @property
    def learning_rate(self) -> float:
        return self._learning_rate

    @property
    def encoder_trainable(self) -> bool:
        return any(parameter.requires_grad for parameter in self.online.encoder.parameters())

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
                valid_groups = np.unique(action_groups[valid_actions])
                selected_group = self.rng.choice(valid_groups)
                valid_actions = valid_actions[action_groups[valid_actions] == selected_group]
            return int(self.rng.choice(valid_actions))
        observation_tensor = torch.as_tensor(
            observation, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        with torch.no_grad():
            q_values = self.online(observation_tensor).squeeze(0)
        invalid = torch.as_tensor(~action_mask, dtype=torch.bool, device=self.device)
        return int(q_values.masked_fill(invalid, -torch.inf).argmax().item())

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
            target_values = self.target(next_observations).masked_fill(
                ~next_masks, -torch.inf
            )
            if self.algorithm == "double_dqn":
                online_values = self.online(next_observations).masked_fill(
                    ~next_masks, -torch.inf
                )
                next_actions = online_values.argmax(dim=1, keepdim=True)
                target_next = target_values.gather(1, next_actions).squeeze(1)
            else:
                target_next = target_values.max(dim=1).values
            targets = rewards + torch.pow(self.gamma, n_steps) * (1.0 - dones) * target_next

        loss = self.loss_fn(predicted, targets)
        self.optimizer.zero_grad()
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            self.online.parameters(), self.gradient_clip
        )
        self.optimizer.step()
        self.updates += 1
        return {
            "loss": float(loss.item()),
            "td_error": float((targets - predicted).detach().abs().mean().item()),
            "gradient_norm": float(gradient_norm),
            "q_mean": float(predicted.detach().mean().item()),
        }

    def sync_target(self) -> None:
        self.target.load_state_dict(self.online.state_dict())

    @property
    def uses_gpu(self) -> bool:
        return self.device.type == "cuda"

    def synchronize_device(self) -> None:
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
                "model_type": "conv_dqn",
                "model_state_dict": self.online.state_dict(),
                "spatial_shape": self.spatial_shape,
                "vector_dim": self.vector_dim,
                "observation_dim": self.observation_dim,
                "action_dim": self.action_dim,
                "hidden_dims": self.hidden_dims,
                "encoder_config": self.encoder_config,
                "market_adapter_config": self.market_adapter_config,
                "algorithm": self.algorithm,
                "updates": self.updates,
                "metadata": metadata,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path, device: str = "cpu") -> ConvSharedDQNAgent:
        checkpoint = torch.load(path, map_location=device)
        agent = cls(
            spatial_shape=checkpoint["spatial_shape"],
            vector_dim=int(checkpoint["vector_dim"]),
            action_dim=int(checkpoint["action_dim"]),
            hidden_dims=checkpoint["hidden_dims"],
            encoder_config=checkpoint["encoder_config"],
            market_adapter_config=checkpoint.get("market_adapter_config"),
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

    def _output_layer(self) -> nn.Linear:
        output = self.online.q_head[-1]
        if not isinstance(output, nn.Linear):
            raise TypeError("A última camada da cabeça Q deve ser linear.")
        return output

    def _remove_output_gradient_hooks(self) -> None:
        for hook in self._output_gradient_hooks:
            hook.remove()
        self._output_gradient_hooks.clear()
