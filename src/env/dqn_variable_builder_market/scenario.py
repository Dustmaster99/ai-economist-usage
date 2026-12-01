"""Cenário com sobrevivência e riqueza avaliada pelo custo histórico."""

from __future__ import annotations

from typing import Any

from ai_economist.foundation.base.base_env import scenario_registry

from src.env.dqn_food_build.scenario import FoodWoodStoneBuild

VARIABLE_BUILDER_SCENARIO_NAME = "uniform/food_build_variable_builder_market"


class FoodBuildVariableBuilderMarket(FoodWoodStoneBuild):
    """Evita ganhos por mera valorização de estoque durante variações de preço."""

    name = VARIABLE_BUILDER_SCENARIO_NAME

    def __init__(self, *args: Any, book_wealth_utility_weight: float = 0.05, **kwargs: Any):
        super().__init__(*args, coin_utility_weight=0, **kwargs)
        self.book_wealth_utility_weight = float(book_wealth_utility_weight)
        if self.book_wealth_utility_weight < 0:
            raise ValueError("book_wealth_utility_weight não pode ser negativo.")

    @property
    def builder_market(self) -> Any:
        return self.get_component("VariableBuilderMarket")

    def agent_book_wealth(self, agent: Any) -> float:
        return float(
            agent.total_endowment("Coin")
            + self.builder_market.agent_book_inventory_value(agent)
        )

    def get_current_optimization_metrics(self) -> dict[Any, float]:
        metrics = {}
        for agent in self.world.agents:
            metrics[agent.idx] = (
                self.book_wealth_utility_weight * self.agent_book_wealth(agent)
                - self._cumulative_starvation_penalty.get(agent.idx, 0.0)
                - self._cumulative_food_reserve_penalty.get(agent.idx, 0.0)
            )
        metrics[self.world.planner.idx] = 0.0
        return metrics

    def scenario_metrics(self) -> dict[str, float]:
        metrics = super().scenario_metrics()
        for agent in self.world.agents:
            metrics[f"book_wealth/{agent.idx}"] = self.agent_book_wealth(agent)
        return metrics


if not scenario_registry.has(VARIABLE_BUILDER_SCENARIO_NAME):
    scenario_registry.add(FoodBuildVariableBuilderMarket)


def ensure_variable_builder_scenario_registered() -> None:
    if not scenario_registry.has(VARIABLE_BUILDER_SCENARIO_NAME):
        raise RuntimeError("O cenário de mercado variável não foi registrado.")

