"""Cenário com sobrevivência alimentar e utilidade positiva de moedas."""

from __future__ import annotations

from typing import Any

from ai_economist.foundation.base.base_env import scenario_registry

from src.env.dqn_2agents.food_scenario import FoodWoodAndStone

FOOD_BUILD_SCENARIO_NAME = "uniform/food_wood_stone_build"


class FoodWoodStoneBuild(FoodWoodAndStone):
    """Preserva a segurança alimentar e recompensa o estoque de moedas."""

    name = FOOD_BUILD_SCENARIO_NAME

    def __init__(self, *args: Any, coin_utility_weight: float = 0.1, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.coin_utility_weight = float(coin_utility_weight)
        if self.coin_utility_weight < 0:
            raise ValueError("coin_utility_weight não pode ser negativo.")

    def get_current_optimization_metrics(self) -> dict[Any, float]:
        metrics = {}
        for agent in self.world.agents:
            metrics[agent.idx] = (
                self.coin_utility_weight * float(agent.total_endowment("Coin"))
                - self._cumulative_starvation_penalty.get(agent.idx, 0.0)
                - self._cumulative_food_reserve_penalty.get(agent.idx, 0.0)
            )
        metrics[self.world.planner.idx] = 0.0
        return metrics


if not scenario_registry.has(FOOD_BUILD_SCENARIO_NAME):
    scenario_registry.add(FoodWoodStoneBuild)


def ensure_food_build_scenario_registered() -> None:
    if not scenario_registry.has(FOOD_BUILD_SCENARIO_NAME):
        raise RuntimeError("O cenário food-build não foi registrado.")
