"""Testes do currículo especulativo compatível com o construtor."""

from copy import deepcopy
from pathlib import Path

import numpy as np

from src.env.dqn_2agents.train import load_config, run_training
from src.env.dqn_variable_speculator_market.environment import (
    ConvVariableSpeculatorMarketEnvironment,
)
from src.utils.action_analysis import action_group, market_action_group

CONFIG_PATH = Path("src/env/dqn_variable_speculator_market/config.yaml")


def make_environment(seed: int = 7) -> ConvVariableSpeculatorMarketEnvironment:
    config = deepcopy(load_config(CONFIG_PATH))
    return ConvVariableSpeculatorMarketEnvironment(config["environment"], seed=seed)


def test_schema_is_builder_compatible_and_adds_sell_actions() -> None:
    environment = make_environment()
    observations, masks = environment.reset()

    assert environment.spatial_shape == (11, 20, 20)
    assert environment.vector_dim == 28
    assert environment.observation_dim == 4428
    assert environment.action_dim == 10
    assert all(value.shape == (4428,) for value in observations.values())
    assert all(mask.shape == (10,) and not mask[5] for mask in masks.values())
    action_map = environment.env.get_agent("0").single_action_map
    assert {key: action_map[key] for key in (6, 7, 8, 9)} == {
        6: ["SpeculativeMarket", 1],
        7: ["SpeculativeMarket", 2],
        8: ["SpeculativeMarket", 3],
        9: ["SpeculativeMarket", 4],
    }
    assert action_group(environment, "0", 8) == "Trade"
    assert market_action_group(environment, "0", 6) == "BuyWood"
    assert market_action_group(environment, "0", 9) == "SellStone"


def test_buy_then_sell_tracks_realized_profit_without_training_fee() -> None:
    environment = make_environment(seed=9)
    observations, _ = environment.reset()
    agent = environment.env.get_agent("0")
    agent.state["inventory"]["Coin"] = 20
    agent.state["inventory"]["Food"] = 20
    environment.market.volatility = 0
    environment.market.prices["Wood"] = 1

    observations = environment.step(
        {worker: 6 if worker == "0" else 0 for worker in observations}
    )[0]
    assert agent.state["inventory"]["Wood"] == 1
    assert np.isclose(environment.market.average_acquisition_price(agent, "Wood"), 1)

    environment.market.prices["Wood"] = 1.5
    environment.market.mean_reversion = 0
    environment.step({worker: 8 if worker == "0" else 0 for worker in observations})

    assert agent.state["inventory"]["Wood"] == 0
    assert environment.market.realized_profit["0"] > 0
    assert environment.market.total_fees["0"] == 0
    assert environment.market.profitable_cycles["0"] == 1
    assert np.isclose(
        environment.market.profitable_cycle_reward["0"],
        environment.market.profitable_cycle_bonus,
    )


def test_price_change_alone_does_not_change_book_wealth() -> None:
    environment = make_environment(seed=10)
    environment.reset()
    agent = environment.env.get_agent("0")
    agent.state["inventory"]["Coin"] = 20
    agent.state["inventory"]["Food"] = 20
    environment.market.prices["Wood"] = 1
    environment.step({"0": 6, "1": 0})
    before = environment.env.agent_book_wealth(agent)

    environment.market.prices["Wood"] = 1.2

    assert environment.env.agent_book_wealth(agent) == before


def test_position_limit_blocks_additional_purchase() -> None:
    environment = make_environment(seed=11)
    environment.reset()
    agent = environment.env.get_agent("0")
    agent.state["inventory"]["Coin"] = 100
    agent.state["inventory"]["Food"] = 20
    agent.state["inventory"]["Wood"] = environment.market.max_position
    environment.market._reconcile_inventory()
    assert not environment.market.can_buy(agent, "Wood")


def test_selective_gather_collects_food_but_leaves_wood_and_stone() -> None:
    environment = make_environment(seed=12)
    observations, _ = environment.reset()
    agent = environment.env.get_agent("0")
    row, column = (int(value) for value in agent.loc)
    world = environment.env.world
    gather = environment.env.get_component("Gather")

    world.maps.set_point("Food", row, column, 1)
    world.maps.set_point("Wood", row, column, 1)
    world.maps.set_point("Stone", row, column, 1)
    before_wood = float(agent.state["inventory"]["Wood"])
    before_stone = float(agent.state["inventory"]["Stone"])

    environment.step({worker: 0 for worker in observations})

    assert agent.state["inventory"]["Food"] >= 1
    assert agent.state["inventory"]["Wood"] == before_wood
    assert agent.state["inventory"]["Stone"] == before_stone
    resources = world.location_resources(row, column)
    assert resources["Wood"] == 1
    assert resources["Stone"] == 1
    assert all(
        event["resource"] == "Food"
        for timestep in gather.gathers
        for event in timestep
    )


def test_speculator_training_smoke(tmp_path: Path) -> None:
    config = deepcopy(load_config(CONFIG_PATH))
    config["experiment"].update(
        {
            "name": "test-variable-speculator-market",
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
        config, environment_class=ConvVariableSpeculatorMarketEnvironment
    )
    assert policy_path.is_file()

