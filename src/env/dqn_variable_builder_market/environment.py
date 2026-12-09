"""Observação convolucional para a construtora sob preços variáveis."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from src.env.configurable_gather import ensure_configurable_gather_registered
from src.env.dqn_food_build.environment import ConvFoodBuildEnvironment
from src.env.dqn_variable_builder_market.scenario import (
    ensure_variable_builder_scenario_registered,
)
from src.env.dqn_variable_builder_market.variable_builder_market import (
    ensure_variable_builder_market_registered,
)


class ConvVariableBuilderMarketEnvironment(ConvFoodBuildEnvironment):
    """Mantém 11 mapas e acrescenta sinais econômicos diretamente interpretáveis."""

    variable_market_feature_names = (
        "wood_price_ratio",
        "stone_price_ratio",
        "market_wood_stock_ratio",
        "market_stone_stock_ratio",
        "can_buy_wood",
        "can_buy_stone",
        "missing_wood_ratio",
        "missing_stone_ratio",
        "missing_input_cost_ratio",
        "projected_input_cost_ratio",
        "projected_build_margin_ratio",
        "can_build_profitably",
        "purchased_wood_ratio",
        "purchased_stone_ratio",
        "wood_average_cost_ratio",
        "stone_average_cost_ratio",
        "wood_unrealized_profit_ratio",
        "stone_unrealized_profit_ratio",
    )
    vector_feature_names = (
        ConvFoodBuildEnvironment.vector_feature_names + variable_market_feature_names
    )

    def __init__(self, config: Mapping[str, Any], seed: int):
        ensure_configurable_gather_registered()
        ensure_variable_builder_market_registered()
        ensure_variable_builder_scenario_registered()
        market_config = next(
            dict(entry.get("config", {}))
            for entry in config["components"]
            if entry["name"] == "VariableBuilderMarket"
        )
        build_config = next(
            dict(entry.get("config", {}))
            for entry in config["components"]
            if entry["name"] == "ConfigurableBuild"
        )
        expected = {
            "wood_build_cost": float(build_config["wood_cost"]),
            "stone_build_cost": float(build_config["stone_cost"]),
            "build_payment": float(build_config["payment"]),
        }
        for key, value in expected.items():
            if float(market_config[key]) != value:
                raise ValueError(f"{key} deve coincidir com ConfigurableBuild.")
        self._market_config = market_config
        super().__init__(config, seed)
        self.market = self.env.get_component("VariableBuilderMarket")

    def encode_observation(self, worker_id: str) -> np.ndarray:
        base = super().encode_observation(worker_id)
        spatial_size = int(np.prod(self.spatial_shape))
        agent = self.env.get_agent(worker_id)
        wood_missing = self.market.missing_units(agent, "Wood")
        stone_missing = self.market.missing_units(agent, "Stone")
        missing_cost = (
            wood_missing * self.market.prices["Wood"]
            + stone_missing * self.market.prices["Stone"]
        )
        projected_cost = self.market.projected_build_input_cost(agent)
        margin = self.market.projected_build_margin(agent)
        payment_scale = max(self.market.build_payment, 1.0)
        market_vector = np.asarray(
            [
                self.market.prices["Wood"]
                / self.market.fundamental_prices["Wood"],
                self.market.prices["Stone"]
                / self.market.fundamental_prices["Stone"],
                self.market.stock["Wood"]
                / self.market.stock_observation_scale,
                self.market.stock["Stone"]
                / self.market.stock_observation_scale,
                float(self.market.can_buy(agent, "Wood")),
                float(self.market.can_buy(agent, "Stone")),
                wood_missing / self.market.build_costs["Wood"],
                stone_missing / self.market.build_costs["Stone"],
                missing_cost / payment_scale,
                projected_cost / payment_scale,
                margin / payment_scale,
                float(margin > 0),
                self.market.purchased_quantity(agent, "Wood")
                / self.market.build_costs["Wood"],
                self.market.purchased_quantity(agent, "Stone")
                / self.market.build_costs["Stone"],
                self.market.average_acquisition_price(agent, "Wood")
                / self.market.fundamental_prices["Wood"],
                self.market.average_acquisition_price(agent, "Stone")
                / self.market.fundamental_prices["Stone"],
                self.market.unrealized_profit(agent, "Wood") / payment_scale,
                self.market.unrealized_profit(agent, "Stone") / payment_scale,
            ],
            dtype=np.float32,
        )
        return np.concatenate(
            (base[:spatial_size], base[spatial_size:], market_vector)
        ).astype(np.float32, copy=False)

    def worker_statistics(self) -> dict[str, float]:
        result = super().worker_statistics()
        book_wealth = []
        for agent in self.env.world.agents:
            value = float(self.env.agent_book_wealth(agent))
            book_wealth.append(value)
            result[f"worker_{agent.idx}_book_wealth"] = value
            result[f"worker_{agent.idx}_purchased_wood"] = (
                self.market.purchased_quantity(agent, "Wood")
            )
            result[f"worker_{agent.idx}_purchased_stone"] = (
                self.market.purchased_quantity(agent, "Stone")
            )
        result["book_wealth_mean"] = float(np.mean(book_wealth))
        result["wood_price"] = float(self.market.prices["Wood"])
        result["stone_price"] = float(self.market.prices["Stone"])
        result["projected_build_margin_mean"] = float(
            np.mean(
                [
                    self.market.projected_build_margin(agent)
                    for agent in self.env.world.agents
                ]
            )
        )
        return result

