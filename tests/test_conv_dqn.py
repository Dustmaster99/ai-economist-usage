"""Testes da entrada convolucional e do cenário mínimo de comida."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from src.env.dqn_2agents.train import create_agent_and_buffer, load_config
from src.env.dqn_conv_input.environment import ConvFoodEnvironment
from src.env.dqn_variable_speculator_market.environment import (
    ConvVariableSpeculatorMarketEnvironment,
)
from src.models.dqn.conv_network import ConvQNetwork


def test_conv_network_returns_one_q_value_per_action() -> None:
    network = ConvQNetwork(
        spatial_shape=(6, 20, 20),
        vector_dim=6,
        action_dim=5,
        conv_channels=[8, 16],
        conv_kernels=[3, 3],
        conv_strides=[1, 2],
        conv_paddings=[1, 1],
        latent_dim=32,
        hidden_dims=[64],
    )
    observations = torch.zeros(4, 6 * 20 * 20 + 6)
    assert network(observations).shape == (4, 5)


def test_conv_agent_can_freeze_and_unfreeze_encoder() -> None:
    config = deepcopy(load_config(Path("src/env/dqn_conv_input/config.yaml")))
    config["model"]["initialization"]["load_checkpoint"] = False
    environment = ConvFoodEnvironment(config["environment"], seed=5)
    environment.reset()
    agent, _ = create_agent_and_buffer(environment, config, seed=5)

    agent.set_encoder_trainable(False)
    assert not agent.encoder_trainable
    assert all(not parameter.requires_grad for parameter in agent.online.encoder.parameters())

    agent.set_encoder_trainable(True)
    assert agent.encoder_trainable
    assert all(parameter.requires_grad for parameter in agent.online.encoder.parameters())


def test_conv_agent_can_train_only_new_action_rows() -> None:
    config = deepcopy(
        load_config(Path("src/env/dqn_variable_speculator_market/config.yaml"))
    )
    config["model"]["initialization"]["load_checkpoint"] = False
    environment = ConvVariableSpeculatorMarketEnvironment(
        config["environment"], seed=13
    )
    environment.reset()
    agent, _ = create_agent_and_buffer(environment, config, seed=13)
    base_before = {
        key: value.detach().clone()
        for key, value in agent.online.state_dict().items()
        if not key.startswith("market_adapter.")
    }
    adapter_before = {
        key: value.detach().clone()
        for key, value in agent.online.state_dict().items()
        if key.startswith("market_adapter.")
    }
    observations = torch.randn(4, agent.observation_dim)
    old_q_values = agent.online(observations).detach()[:, :6].clone()
    agent.set_new_action_rows_only_trainable(6)

    output = agent.online(observations).sum()
    agent.optimizer.zero_grad()
    output.backward()
    agent.optimizer.step()

    for key, value in base_before.items():
        assert torch.equal(agent.online.state_dict()[key], value)
    assert torch.equal(agent.online(observations).detach()[:, :6], old_q_values)
    assert any(
        not torch.equal(agent.online.state_dict()[key], value)
        for key, value in adapter_before.items()
    )
    assert all(
        not parameter.requires_grad for parameter in agent.online.encoder.parameters()
    )
    agent.set_q_head_trainable(True)
    agent.set_learning_rate(3e-6)
    assert all(parameter.requires_grad for parameter in agent.online.q_head.parameters())
    assert agent.learning_rate == 3e-6


def test_food_environment_observation_schema_and_agent() -> None:
    config = deepcopy(load_config(Path("src/env/dqn_conv_input/config.yaml")))
    config["model"]["initialization"]["load_checkpoint"] = False
    environment = ConvFoodEnvironment(config["environment"], seed=7)
    observations, masks = environment.reset()
    agent, _ = create_agent_and_buffer(environment, config, seed=7)

    assert environment.spatial_shape == (6, 20, 20)
    assert environment.vector_dim == 6
    assert environment.action_dim == 5
    assert set(observations) == {"0", "1"}
    assert all(value.shape == (2406,) for value in observations.values())
    assert all(value.dtype == np.bool_ for value in masks.values())

    batch = torch.as_tensor(np.stack(list(observations.values())))
    assert agent.online(batch).shape == (2, 5)


def test_checkpoint_initializes_online_and_target_weights(tmp_path: Path) -> None:
    config = deepcopy(load_config(Path("src/env/dqn_conv_input/config.yaml")))
    config["model"]["initialization"]["load_checkpoint"] = False
    environment = ConvFoodEnvironment(config["environment"], seed=11)
    environment.reset()
    source, _ = create_agent_and_buffer(environment, config, seed=11)
    checkpoint = tmp_path / "source.pt"
    source.save(checkpoint, metadata={"test": True})

    expected = {
        key: value.detach().clone() for key, value in source.online.state_dict().items()
    }
    config["model"]["initialization"] = {
        "load_checkpoint": True,
        "checkpoint_path": str(checkpoint),
    }
    loaded, _ = create_agent_and_buffer(environment, config, seed=99)

    assert loaded.updates == 0
    assert loaded.initialization_checkpoint == str(checkpoint.resolve())
    for key, value in loaded.online.state_dict().items():
        assert torch.equal(value, expected[key])
        assert torch.equal(value, loaded.target.state_dict()[key])
