"""Cenário de sobrevivência e especulação com patrimônio contábil."""

from __future__ import annotations

from typing import Any

from ai_economist.foundation.base.base_env import scenario_registry

from src.env.dqn_food_build.scenario import FoodWoodStoneBuild

SPECULATOR_SCENARIO_NAME = "uniform/food_variable_speculator_market"


class FoodVariableSpeculatorMarket(FoodWoodStoneBuild):
    """Recompensa apenas resultados realizados e preserva a sobrevivência."""

    name = SPECULATOR_SCENARIO_NAME

    def __init__(
        self, *args: Any, book_wealth_utility_weight: float = 0.05, **kwargs: Any
    ):
        super().__init__(*args, coin_utility_weight=0, **kwargs)
        self.book_wealth_utility_weight = float(book_wealth_utility_weight)
        if self.book_wealth_utility_weight < 0:
            raise ValueError("book_wealth_utility_weight não pode ser negativo.")

    @property
    def speculative_market(self) -> Any:
        return self.get_component("SpeculativeMarket")

    def agent_book_wealth(self, agent: Any) -> float:
        """Moedas mais custo histórico dos recursos ainda não vendidos."""
        return float(
            agent.total_endowment("Coin")
            + self.speculative_market.agent_book_inventory_value(agent)
        )

    def get_current_optimization_metrics(self) -> dict[Any, float]:
        metrics = {}
        for agent in self.world.agents:
            terminal_position_penalty = 0.0
            if self.world.timestep >= self.episode_length:
                terminal_position_penalty = (
                    self.speculative_market.terminal_open_position_penalty
                    * (
                        agent.total_endowment("Wood")
                        + agent.total_endowment("Stone")
                    )
                )
            metrics[agent.idx] = (
                self.book_wealth_utility_weight
                * self.agent_book_wealth(agent)
                + self.speculative_market.profitable_cycle_reward[str(agent.idx)]
                - self._cumulative_starvation_penalty.get(agent.idx, 0.0)
                - self._cumulative_food_reserve_penalty.get(agent.idx, 0.0)
                - terminal_position_penalty
            )
        metrics[self.world.planner.idx] = 0.0
        return metrics

    def scenario_metrics(self) -> dict[str, float]:
        metrics = super().scenario_metrics()
        for agent in self.world.agents:
            metrics[f"book_wealth/{agent.idx}"] = self.agent_book_wealth(agent)
        return metrics


if not scenario_registry.has(SPECULATOR_SCENARIO_NAME):
    scenario_registry.add(FoodVariableSpeculatorMarket)


def ensure_speculator_scenario_registered() -> None:
    if not scenario_registry.has(SPECULATOR_SCENARIO_NAME):
        raise RuntimeError("O cenário especulativo não foi registrado.")

