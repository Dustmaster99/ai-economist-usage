"""Testes do currículo com mercado central a preço fixo."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from src.env.dqn_2agents.train import create_agent_and_buffer, load_config, run_training
from src.env.dqn_fixed_market.environment import ConvFixedMarketEnvironment
from src.utils.action_analysis import action_group, market_action_group

CONFIG_PATH = Path("src/env/dqn_fixed_market/config.yaml")


def test_fixed_market_schema_and_action_order() -> None:
    config = deepcopy(load_config(CONFIG_PATH))
    config["model"]["initialization"]["load_checkpoint"] = False
    environment = ConvFixedMarketEnvironment(config["environment"], seed=7)
    observations, masks = environment.reset()

    assert environment.spatial_shape == (11, 20, 20)
    assert environment.vector_dim == 16
    assert environment.observation_dim == 4416
    assert environment.action_dim == 10
    assert all(observation.shape == (4416,) for observation in observations.values())
    assert all(mask.shape == (10,) and mask.dtype == np.bool_ for mask in masks.values())
    assert environment.env.get_agent("0").single_action_map == {
        1: ["Gather", 1],
        2: ["Gather", 2],
        3: ["Gather", 3],
        4: ["Gather", 4],
        5: ["ConfigurableBuild", 1],
        6: ["FixedPriceMarket", 1],
        7: ["FixedPriceMarket", 2],
        8: ["FixedPriceMarket", 3],
        9: ["FixedPriceMarket", 4],
    }
    assert action_group(environment, "0", 6) == "Trade"
    assert market_action_group(environment, "0", 6) == "BuyWood"
    assert market_action_group(environment, "0", 7) == "SellWood"
    assert market_action_group(environment, "0", 8) == "BuyStone"
    assert market_action_group(environment, "0", 9) == "SellStone"


def test_sell_then_buy_preserves_marked_to_market_wealth() -> None:
    config = deepcopy(load_config(CONFIG_PATH))
    config["model"]["initialization"]["load_checkpoint"] = False
    environment = ConvFixedMarketEnvironment(config["environment"], seed=9)
    observations, _ = environment.reset()
    seller = environment.env.get_agent("0")
    buyer = environment.env.get_agent("1")
    seller.state["inventory"]["Wood"] = 3

    seller_wealth_before = environment.env.agent_wealth(seller)
    environment.step(
        {worker: 7 if worker == "0" else 0 for worker in observations}
    )

    assert seller.state["inventory"]["Wood"] == 2
    assert seller.state["inventory"]["Coin"] == 5
    assert environment.market.stock["Wood"] == 1
    assert environment.env.agent_wealth(seller) == seller_wealth_before

    buyer_wealth_before = environment.env.agent_wealth(buyer)
    environment.step({worker: 6 if worker == "1" else 0 for worker in observations})

    assert buyer.state["inventory"]["Wood"] == 1
    assert buyer.state["inventory"]["Coin"] == 3
    assert environment.market.stock["Wood"] == 0
    assert environment.env.agent_wealth(buyer) == buyer_wealth_before


def test_checkpoint_expands_scalars_and_market_actions() -> None:
    config = deepcopy(load_config(CONFIG_PATH))
    environment = ConvFixedMarketEnvironment(config["environment"], seed=11)
    environment.reset()
    agent, _ = create_agent_and_buffer(environment, config, seed=11)
    source = torch.load(
        Path(config["model"]["initialization"]["checkpoint_path"]),
        map_location="cpu",
    )["model_state_dict"]
    target = agent.online.state_dict()

    assert agent.initialization_transfer == "partial"
    assert torch.equal(target["q_head.0.weight"][:, :138], source["q_head.0.weight"])
    assert torch.count_nonzero(target["q_head.0.weight"][:, 138:]) == 0
    assert torch.equal(target["q_head.4.weight"][:6], source["q_head.4.weight"])
    assert torch.count_nonzero(target["q_head.4.weight"][6:]) == 0


def test_fixed_market_training_smoke(tmp_path: Path) -> None:
    config = deepcopy(load_config(CONFIG_PATH))
    config["experiment"].update(
        {
            "name": "test-fixed-market",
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
            "encoder_freeze_episodes": 1,
            "safe_utility_min_survival_rate": 0.0,
            "safe_utility_min_full_episode_survival_rate": 0.0,
            "safety_floor_survival_rate": None,
            "safety_patience_evaluations": 0,
        }
    )
    config["replay_buffer"].update(
        {"capacity": 64, "batch_size": 2, "learning_starts": 1000}
    )

    policy_path = run_training(
        config,
        environment_class=ConvFixedMarketEnvironment,
    )

    assert policy_path.is_file()
    assert (policy_path.parent / "policy_best_safe_utility.pt").is_file()
    assert (policy_path.parent / "final_evaluation_1_seeds.csv").is_file()
