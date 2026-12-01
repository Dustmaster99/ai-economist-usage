"""Cenário de sobrevivência, construção e patrimônio a preços fixos."""

from __future__ import annotations

from typing import Any

from ai_economist.foundation.base.base_env import scenario_registry

from src.env.dqn_food_build.scenario import FoodWoodStoneBuild

FIXED_MARKET_SCENARIO_NAME = "uniform/food_build_fixed_market"


class FoodBuildFixedMarket(FoodWoodStoneBuild):
    """Usa o patrimônio marcado a mercado como parcela econômica do objetivo."""

    name = FIXED_MARKET_SCENARIO_NAME

    def __init__(
        self,
        *args: Any,
        wealth_utility_weight: float = 0.05,
        wood_price: float = 1,
        stone_price: float = 1,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, coin_utility_weight=0, **kwargs)
        self.wealth_utility_weight = float(wealth_utility_weight)
        self.market_prices = {
            "Wood": float(wood_price),
            "Stone": float(stone_price),
        }
        if self.wealth_utility_weight < 0:
            raise ValueError("wealth_utility_weight não pode ser negativo.")
        if any(price <= 0 for price in self.market_prices.values()):
            raise ValueError("Os preços patrimoniais devem ser positivos.")

    def agent_wealth(self, agent: Any) -> float:
        return float(
            agent.total_endowment("Coin")
            + self.market_prices["Wood"] * agent.total_endowment("Wood")
            + self.market_prices["Stone"] * agent.total_endowment("Stone")
        )

    def get_current_optimization_metrics(self) -> dict[Any, float]:
        metrics = {}
        for agent in self.world.agents:
            metrics[agent.idx] = (
                self.wealth_utility_weight * self.agent_wealth(agent)
                - self._cumulative_starvation_penalty.get(agent.idx, 0.0)
                - self._cumulative_food_reserve_penalty.get(agent.idx, 0.0)
            )
        metrics[self.world.planner.idx] = 0.0
        return metrics

    def scenario_metrics(self) -> dict[str, float]:
        metrics = super().scenario_metrics()
        for agent in self.world.agents:
            metrics[f"wealth/{agent.idx}"] = self.agent_wealth(agent)
        return metrics


if not scenario_registry.has(FIXED_MARKET_SCENARIO_NAME):
    scenario_registry.add(FoodBuildFixedMarket)


def ensure_fixed_market_scenario_registered() -> None:
    if not scenario_registry.has(FIXED_MARKET_SCENARIO_NAME):
        raise RuntimeError("O cenário de mercado fixo não foi registrado.")

