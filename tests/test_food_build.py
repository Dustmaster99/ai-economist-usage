"""Testes do currículo com comida, recursos e construção."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from src.env.dqn_2agents.train import create_agent_and_buffer, load_config
from src.env.dqn_conv_input.environment import ConvFoodEnvironment
from src.env.dqn_food_build.environment import ConvFoodBuildEnvironment


def test_food_build_schema_and_action_order() -> None:
    config = deepcopy(load_config(Path("src/env/dqn_food_build/config.yaml")))
    config["model"]["initialization"]["load_checkpoint"] = False
    environment = ConvFoodBuildEnvironment(config["environment"], seed=7)
    observations, masks = environment.reset()

    assert environment.spatial_shape == (11, 20, 20)
    assert environment.vector_dim == 10
    assert environment.observation_dim == 4410
    assert environment.action_dim == 6
    assert all(observation.shape == (4410,) for observation in observations.values())
    assert all(mask.shape == (6,) and mask.dtype == np.bool_ for mask in masks.values())
    assert environment.env.get_agent("0").single_action_map == {
        1: ["Gather", 1],
        2: ["Gather", 2],
        3: ["Gather", 3],
        4: ["Gather", 4],
        5: ["ConfigurableBuild", 1],
    }


def test_partial_transfer_preserves_old_policy_prefix(tmp_path: Path) -> None:
    source_config = deepcopy(load_config(Path("src/env/dqn_conv_input/config.yaml")))
    source_config["model"]["initialization"]["load_checkpoint"] = False
    source_environment = ConvFoodEnvironment(source_config["environment"], seed=11)
    source_environment.reset()
    source_agent, _ = create_agent_and_buffer(source_environment, source_config, seed=11)
    checkpoint = tmp_path / "source.pt"
    source_agent.save(checkpoint, metadata={"test": True})

    target_config = deepcopy(load_config(Path("src/env/dqn_food_build/config.yaml")))
    target_config["model"]["initialization"]["checkpoint_path"] = str(checkpoint)
    target_config["model"]["initialization"]["allow_partial_transfer"] = True
    target_environment = ConvFoodBuildEnvironment(target_config["environment"], seed=11)
    target_environment.reset()
    target_agent, _ = create_agent_and_buffer(target_environment, target_config, seed=11)

    source_state = source_agent.online.state_dict()
    target_state = target_agent.online.state_dict()
    source_conv = source_state["encoder.convolutions.0.weight"]
    target_conv = target_state["encoder.convolutions.0.weight"]
    source_head = source_state["q_head.0.weight"]
    target_head = target_state["q_head.0.weight"]
    source_output = source_state["q_head.4.weight"]
    target_output = target_state["q_head.4.weight"]

    assert target_agent.initialization_transfer == "partial"
    assert torch.equal(target_conv[:, :6], source_conv)
    assert torch.count_nonzero(target_conv[:, 6:]) == 0
    assert torch.equal(target_head[:, :134], source_head)
    assert torch.count_nonzero(target_head[:, 134:]) == 0
    assert torch.equal(target_output[:5], source_output)
    assert torch.count_nonzero(target_output[5]) == 0


def test_build_consumes_configured_resources_and_pays_coin() -> None:
    config = deepcopy(load_config(Path("src/env/dqn_food_build/config.yaml")))
    config["model"]["initialization"]["load_checkpoint"] = False
    environment = ConvFoodBuildEnvironment(config["environment"], seed=9)
    observations, _ = environment.reset()
    worker = environment.env.get_agent("0")
    worker.state["inventory"]["Wood"] = 2
    worker.state["inventory"]["Stone"] = 2

    environment.step({worker_id: 5 if worker_id == "0" else 0 for worker_id in observations})

    assert worker.state["inventory"]["Wood"] == 0
    assert worker.state["inventory"]["Stone"] == 0
    assert worker.state["inventory"]["Coin"] == 10
    assert environment.env.world.maps.get("House")[tuple(worker.loc)] == 1
