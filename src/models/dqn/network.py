"""Rede neural usada para aproximar a função Q."""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn


class QNetwork(nn.Module):
    """MLP simples e reutilizável para espaços de ação discretos."""

    def __init__(self, input_dim: int, action_dim: int, hidden_dims: Sequence[int]):
        super().__init__()
        layers = []
        previous_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend((nn.Linear(previous_dim, hidden_dim), nn.ReLU()))
            previous_dim = hidden_dim
        layers.append(nn.Linear(previous_dim, action_dim))
        self.model = nn.Sequential(*layers)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.model(observations)
