"""Testes do mercado variável voltado exclusivamente à construção."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from src.env.dqn_2agents.train import create_agent_and_buffer, load_config, run_training
from src.env.dqn_variable_builder_market.environment import (
    ConvVariableBuilderMarketEnvironment,
)
from src.utils.action_analysis import action_group, market_action_group

CONFIG_PATH = Path("src/env/dqn_variable_builder_market/config.yaml")


def make_environment(seed: int = 7) -> ConvVariableBuilderMarketEnvironment:
    config = deepcopy(load_config(CONFIG_PATH))
    config["model"]["initialization"]["load_checkpoint"] = False
    return ConvVariableBuilderMarketEnvironment(config["environment"], seed=seed)


def test_schema_actions_and_constrained_sell_actions() -> None:
    environment = make_environment()
    observations, masks = environment.reset()

    assert environment.spatial_shape == (11, 20, 20)
    assert environment.vector_dim == 28
    assert environment.observation_dim == 4428
    assert environment.action_dim == 10
    assert all(value.shape == (4428,) for value in observations.values())
    assert all(mask.shape == (10,) and mask.dtype == np.bool_ for mask in masks.values())
    action_map = environment.env.get_agent("0").single_action_map
    assert {key: action_map[key] for key in (6, 7, 8, 9)} == {
        6: ["VariableBuilderMarket", 1],
        7: ["VariableBuilderMarket", 2],
        8: ["VariableBuilderMarket", 3],
        9: ["VariableBuilderMarket", 4],
    }
    assert action_group(environment, "0", 6) == "Trade"
    assert market_action_group(environment, "0", 6) == "BuyWood"
    assert market_action_group(environment, "0", 7) == "BuyStone"
    assert market_action_group(environment, "0", 8) == "SellWood"
    assert market_action_group(environment, "0", 9) == "SellStone"
    assert environment.env.get_component("Gather").collectible_resources == {
        "Food",
        "Wood",
        "Stone",
    }


def test_builder_sells_only_collected_excess_above_house_reserve() -> None:
    environment = make_environment(seed=8)
    observations, _ = environment.reset()
    agent = environment.env.get_agent("0")
    agent.state["inventory"]["Food"] = 20
    agent.state["inventory"]["Wood"] = 3
    environment.market._reconcile_inventory()

    assert environment.market.can_sell(agent, "Wood")
    environment.step({worker: 8 if worker == "0" else 0 for worker in observations})
    assert agent.state["inventory"]["Wood"] == 2
    assert not environment.market.can_sell(agent, "Wood")


def test_purchase_is_limited_to_one_house_deficit() -> None:
    environment = make_environment(seed=9)
    observations, _ = environment.reset()
    agent = environment.env.get_agent("0")
    agent.state["inventory"]["Coin"] = 20
    agent.state["inventory"]["Food"] = 20
    environment.market.prices["Wood"] = 1

    environment.step({worker: 6 if worker == "0" else 0 for worker in observations})
    step_result = environment.step(
        {worker: 6 if worker == "0" else 0 for worker in observations}
    )
    observations = step_result[0]

    assert agent.state["inventory"]["Wood"] == 2
    assert environment.market.purchased_quantity(agent, "Wood") == 2
    assert not environment.market.can_buy(agent, "Wood")
    assert observations["0"].shape == (4428,)


def test_current_price_change_does_not_revalue_book_wealth() -> None:
    environment = make_environment(seed=11)
    environment.reset()
    agent = environment.env.get_agent("0")
    before = environment.env.agent_book_wealth(agent)
    environment.market.prices["Wood"] = 2
    environment.market.prices["Stone"] = 0.5
    assert environment.env.agent_book_wealth(agent) == before


def test_projected_cost_ignores_surplus_beyond_one_house() -> None:
    environment = make_environment(seed=12)
    environment.reset()
    agent = environment.env.get_agent("0")
    agent.state["inventory"]["Wood"] = 10
    agent.state["inventory"]["Stone"] = 10
    environment.market._reconcile_inventory()

    assert environment.market.projected_build_input_cost(agent) == 4
    assert environment.market.projected_build_margin(agent) == 6


def test_new_market_actions_start_as_noop_minus_delta() -> None:
    config = deepcopy(load_config(CONFIG_PATH))
    environment = ConvVariableBuilderMarketEnvironment(config["environment"], seed=13)
    environment.reset()
    agent, _ = create_agent_and_buffer(environment, config, seed=13)
    state = agent.online.state_dict()
    output_weight = state["q_head.4.weight"]
    output_bias = state["q_head.4.bias"]
    delta = float(config["model"]["initialization"]["new_action_delta"])

    assert torch.equal(output_weight[6:], output_weight[0].expand_as(output_weight[6:]))
    assert torch.allclose(
        output_bias[6:],
        (output_bias[0] - delta).expand_as(output_bias[6:]),
    )

    observation = torch.randn(1, environment.observation_dim)
    with torch.no_grad():
        q_values = agent.online(observation).squeeze(0)
    assert torch.allclose(q_values[6:], (q_values[0] - delta).expand_as(q_values[6:]))


def test_variable_market_training_smoke(tmp_path: Path) -> None:
    config = deepcopy(load_config(CONFIG_PATH))
    config["experiment"].update(
        {
            "name": "test-variable-builder-market",
            "run_name": "smoke",
            "tracking_database": str(tmp_path / "mlflow.db"),
            "mlflow_artifact_dir": str(tmp_path / "mlflow-artifacts"),
            "artifact_dir": str(tmp_path / "artifacts"),
        }
    )
    config["environment"]["episode_length"] = 2
    config["training"].update(
        {
            "episodes": 2,
            "evaluation_interval": 1,
            "evaluation_episodes": 1,
            "final_evaluation_episodes": 1,
            "early_stopping_patience_evaluations": 1,
            "encoder_freeze_episodes": 0,
            "safe_utility_min_survival_rate": 0.0,
            "safe_utility_min_full_episode_survival_rate": 0.0,
            "safety_floor_survival_rate": None,
            "safety_ceiling_mean_starvation_steps": None,
            "safety_patience_evaluations": 0,
        }
    )
    config["replay_buffer"].update(
        {"capacity": 64, "batch_size": 2, "learning_starts": 1000}
    )

    policy_path = run_training(
        config, environment_class=ConvVariableBuilderMarketEnvironment
    )
    assert policy_path.is_file()

