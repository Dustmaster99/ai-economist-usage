"""Observação convolucional estendida com estado do mercado fixo."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from src.env.dqn_fixed_market.fixed_price_market import (
    ensure_fixed_price_market_registered,
)
from src.env.dqn_fixed_market.scenario import (
    ensure_fixed_market_scenario_registered,
)
from src.env.dqn_food_build.environment import ConvFoodBuildEnvironment


class ConvFixedMarketEnvironment(ConvFoodBuildEnvironment):
    """Mantém os 11 mapas e acrescenta seis escalares de mercado."""

    vector_feature_names = ConvFoodBuildEnvironment.vector_feature_names + (
        "market_wood_stock_ratio",
        "market_stone_stock_ratio",
        "can_buy_wood",
        "can_sell_wood",
        "can_buy_stone",
        "can_sell_stone",
    )

    def __init__(self, config: Mapping[str, Any], seed: int):
        ensure_fixed_price_market_registered()
        ensure_fixed_market_scenario_registered()
        market_config = next(
            dict(entry.get("config", {}))
            for entry in config["components"]
            if entry["name"] == "FixedPriceMarket"
        )
        scenario_config = dict(config.get("scenario_config", {}))
        for resource, config_key in (("Wood", "wood_price"), ("Stone", "stone_price")):
            market_price = float(market_config[config_key])
            wealth_price = float(scenario_config[config_key])
            if market_price != wealth_price:
                raise ValueError(
                    f"O preço de {resource} deve coincidir no mercado e no patrimônio."
                )
        self._market_stock_scale = float(market_config.get("stock_observation_scale", 10))
        super().__init__(config, seed)
        self.market = self.env.get_component("FixedPriceMarket")

    def encode_observation(self, worker_id: str) -> np.ndarray:
        base = super().encode_observation(worker_id)
        spatial_size = int(np.prod(self.spatial_shape))
        agent = self.env.get_agent(worker_id)
        market_vector = np.asarray(
            [
                self.market.stock["Wood"] / self._market_stock_scale,
                self.market.stock["Stone"] / self._market_stock_scale,
                float(self.market.can_buy(agent, "Wood")),
                float(self.market.can_sell(agent, "Wood")),
                float(self.market.can_buy(agent, "Stone")),
                float(self.market.can_sell(agent, "Stone")),
            ],
            dtype=np.float32,
        )
        return np.concatenate(
            (base[:spatial_size], base[spatial_size:], market_vector)
        ).astype(np.float32, copy=False)

    def worker_statistics(self) -> dict[str, float]:
        result = super().worker_statistics()
        wealth = []
        for agent in self.env.world.agents:
            value = float(self.env.agent_wealth(agent))
            wealth.append(value)
            result[f"worker_{agent.idx}_wealth"] = value
        result["wealth_mean"] = float(np.mean(wealth))
        result["wealth_total"] = float(np.sum(wealth))
        result["market_wood_stock"] = float(self.market.stock["Wood"])
        result["market_stone_stock"] = float(self.market.stock["Stone"])
        return result

