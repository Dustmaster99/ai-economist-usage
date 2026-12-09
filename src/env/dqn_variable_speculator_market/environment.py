"""Adaptador compatível para o currículo de especulação."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from src.env.dqn_food_build.environment import ConvFoodBuildEnvironment
from src.env.dqn_variable_builder_market.environment import (
    ConvVariableBuilderMarketEnvironment,
)
from src.env.dqn_variable_speculator_market.scenario import (
    ensure_speculator_scenario_registered,
)
from src.env.configurable_gather import (
    ensure_configurable_gather_registered,
)
from src.env.dqn_variable_speculator_market.speculative_market import (
    ensure_speculative_market_registered,
)


class ConvVariableSpeculatorMarketEnvironment(ConvFoodBuildEnvironment):
    """Compartilha mapas/features com o construtor e acrescenta apenas vendas."""

    spatial_channel_names = ConvVariableBuilderMarketEnvironment.spatial_channel_names
    vector_feature_names = ConvVariableBuilderMarketEnvironment.vector_feature_names

    def __init__(self, config: Mapping[str, Any], seed: int):
        ensure_configurable_gather_registered()
        ensure_speculative_market_registered()
        ensure_speculator_scenario_registered()
        market_config = next(
            dict(entry.get("config", {}))
            for entry in config["components"]
            if entry["name"] == "SpeculativeMarket"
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
        super().__init__(config, seed)
        self.market = self.env.get_component("SpeculativeMarket")

    def _food_collected(self, agent_idx: int) -> float:
        gather = self.env.get_component("Gather")
        return float(
            sum(
                event["n"]
                for timestep in gather.gathers
                for event in timestep
                if event["agent"] == agent_idx and event["resource"] == "Food"
            )
        )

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
        vector = np.asarray(
            [
                self.market.prices["Wood"] / self.market.fundamental_prices["Wood"],
                self.market.prices["Stone"] / self.market.fundamental_prices["Stone"],
                self.market.stock["Wood"] / self.market.stock_observation_scale,
                self.market.stock["Stone"] / self.market.stock_observation_scale,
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
        return np.concatenate((base[:spatial_size], base[spatial_size:], vector)).astype(
            np.float32, copy=False
        )

    def _encode_workers(self, raw_observations):
        observations, masks = super()._encode_workers(raw_observations)
        for mask in masks.values():
            mask[5] = False  # Preserva o índice compatível, mas desativa Build.
        return observations, masks

    def worker_statistics(self) -> dict[str, float]:
        result = super().worker_statistics()
        book_wealth = []
        for agent in self.env.world.agents:
            idx = str(agent.idx)
            value = float(self.env.agent_book_wealth(agent))
            book_wealth.append(value)
            result[f"worker_{idx}_book_wealth"] = value
            result[f"worker_{idx}_marked_wealth"] = (
                self.market.marked_to_market_wealth(agent)
            )
            result[f"worker_{idx}_average_cost_wood"] = (
                self.market.average_acquisition_price(agent, "Wood")
            )
            result[f"worker_{idx}_average_cost_stone"] = (
                self.market.average_acquisition_price(agent, "Stone")
            )
            result[f"worker_{idx}_unrealized_profit"] = (
                self.market.unrealized_profit(agent, "Wood")
                + self.market.unrealized_profit(agent, "Stone")
            )
            result[f"worker_{idx}_realized_trading_profit"] = (
                self.market.realized_profit[idx]
            )
            result[f"worker_{idx}_transaction_fees"] = self.market.total_fees[idx]
            result[f"worker_{idx}_profitable_cycles"] = self.market.profitable_cycles[idx]
            result[f"worker_{idx}_profitable_cycle_reward"] = (
                self.market.profitable_cycle_reward[idx]
            )
        result["book_wealth_mean"] = float(np.mean(book_wealth))
        result["wood_price"] = self.market.prices["Wood"]
        result["stone_price"] = self.market.prices["Stone"]
        return result

