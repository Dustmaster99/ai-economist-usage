"""DQN com encoder convolucional para observações espaciais."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
from torch import nn


class SpatialConvEncoder(nn.Module):
    """Comprime mapas alinhados em um único vetor latente."""

    def __init__(
        self,
        input_channels: int,
        height: int,
        width: int,
        channels: Sequence[int],
        kernels: Sequence[int],
        strides: Sequence[int],
        paddings: Sequence[int],
        latent_dim: int,
    ) -> None:
        super().__init__()
        lengths = {len(channels), len(kernels), len(strides), len(paddings)}
        if len(lengths) != 1 or not channels:
            raise ValueError(
                "channels, kernels, strides e paddings devem ter o mesmo tamanho positivo."
            )

        layers = []
        previous_channels = int(input_channels)
        for output_channels, kernel, stride, padding in zip(
            channels, kernels, strides, paddings
        ):
            layers.extend(
                (
                    nn.Conv2d(
                        previous_channels,
                        int(output_channels),
                        kernel_size=int(kernel),
                        stride=int(stride),
                        padding=int(padding),
                    ),
                    nn.ReLU(),
                )
            )
            previous_channels = int(output_channels)
        self.convolutions = nn.Sequential(*layers)

        with torch.no_grad():
            example = torch.zeros(1, input_channels, height, width)
            flattened_dim = int(self.convolutions(example).numel())
        self.projection = nn.Sequential(
            nn.Flatten(), nn.Linear(flattened_dim, int(latent_dim)), nn.ReLU()
        )

    def forward(self, spatial: torch.Tensor) -> torch.Tensor:
        return self.projection(self.convolutions(spatial))


class ConvQNetwork(nn.Module):
    """Combina representação espacial latente e estado vetorial antes dos Q-values."""

    def __init__(
        self,
        spatial_shape: Sequence[int],
        vector_dim: int,
        action_dim: int,
        conv_channels: Sequence[int],
        conv_kernels: Sequence[int],
        conv_strides: Sequence[int],
        conv_paddings: Sequence[int],
        latent_dim: int,
        hidden_dims: Sequence[int],
        market_adapter_config: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        if len(spatial_shape) != 3:
            raise ValueError("spatial_shape deve seguir (canais, altura, largura).")
        channels, height, width = (int(value) for value in spatial_shape)
        self.spatial_shape = (channels, height, width)
        self.spatial_size = channels * height * width
        self.vector_dim = int(vector_dim)
        self.encoder = SpatialConvEncoder(
            input_channels=channels,
            height=height,
            width=width,
            channels=conv_channels,
            kernels=conv_kernels,
            strides=conv_strides,
            paddings=conv_paddings,
            latent_dim=latent_dim,
        )

        layers = []
        previous_dim = int(latent_dim) + self.vector_dim
        for hidden_dim in hidden_dims:
            layers.extend((nn.Linear(previous_dim, int(hidden_dim)), nn.ReLU()))
            previous_dim = int(hidden_dim)
        layers.append(nn.Linear(previous_dim, int(action_dim)))
        self.q_head = nn.Sequential(*layers)
        self.market_adapter_config = (
            dict(market_adapter_config) if market_adapter_config else None
        )
        self.market_adapter: nn.Sequential | None = None
        if self.market_adapter_config:
            input_dim = int(self.market_adapter_config["input_dim"])
            first_action = int(self.market_adapter_config["first_action"])
            action_count = int(
                self.market_adapter_config.get(
                    "action_count", int(action_dim) - first_action
                )
            )
            if not 0 < input_dim <= self.vector_dim:
                raise ValueError("market_adapter.input_dim é incompatível.")
            if first_action < 0 or first_action + action_count > int(action_dim):
                raise ValueError("Faixa de ações do market_adapter é inválida.")
            adapter_layers = []
            adapter_previous = input_dim
            for adapter_hidden in self.market_adapter_config.get(
                "hidden_dims", [64]
            ):
                adapter_layers.extend(
                    (nn.Linear(adapter_previous, int(adapter_hidden)), nn.ReLU())
                )
                adapter_previous = int(adapter_hidden)
            adapter_output = nn.Linear(adapter_previous, action_count)
            nn.init.zeros_(adapter_output.weight)
            nn.init.zeros_(adapter_output.bias)
            adapter_layers.append(adapter_output)
            self.market_adapter = nn.Sequential(*adapter_layers)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        spatial_flat = observations[:, : self.spatial_size]
        vector = observations[:, self.spatial_size :]
        spatial = spatial_flat.reshape(-1, *self.spatial_shape)
        latent = self.encoder(spatial)
        q_values = self.q_head(torch.cat((latent, vector), dim=1))
        if self.market_adapter is None:
            return q_values
        input_dim = int(self.market_adapter_config["input_dim"])
        first_action = int(self.market_adapter_config["first_action"])
        adapter_values = self.market_adapter(vector[:, -input_dim:])
        last_action = first_action + adapter_values.shape[1]
        return torch.cat(
            (
                q_values[:, :first_action],
                q_values[:, first_action:last_action] + adapter_values,
                q_values[:, last_action:],
            ),
            dim=1,
        )
