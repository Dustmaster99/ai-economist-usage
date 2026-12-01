"""Cenário mínimo de sobrevivência com comida como único recurso coletável."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np
from ai_economist.foundation.base.base_env import scenario_registry
from ai_economist.foundation.entities.landmarks import Landmark, landmark_registry
from ai_economist.foundation.entities.resources import Resource, resource_registry
from ai_economist.foundation.scenarios.simple_wood_and_stone.dynamic_layout import Uniform
from scipy import signal

FOOD_ONLY_SCENARIO_NAME = "uniform/food_only_survival"


def _register_food_entities() -> None:
    if not resource_registry.has("Food"):

        @resource_registry.add
        class Food(Resource):
            name = "Food"
            color = np.array([220, 55, 55]) / 255.0
            collectible = True

    if not landmark_registry.has("FoodSourceBlock"):

        @landmark_registry.add
        class FoodSourceBlock(Landmark):
            name = "FoodSourceBlock"
            color = np.array(resource_registry.get("Food").color)
            ownable = False
            solid = False


_register_food_entities()


class FoodOnlySurvival(Uniform):
    """Remove a utilidade econômica e recompensa somente segurança alimentar."""

    name = FOOD_ONLY_SCENARIO_NAME
    required_entities = ["Food"]

    def __init__(
        self,
        *args: Any,
        starting_agent_food: float = 20,
        food_consumption_interval: int = 50,
        food_consumption_amount: float = 5,
        starvation_penalty: float = 20,
        food_reserve_shortfall_weight: float = 4,
        food_reserve_warning_horizon: int = 25,
        starting_food_coverage: float = 0.15,
        food_regen_halfwidth: int = 0,
        food_regen_weight: float = 0.03,
        food_max_health: int = 1,
        food_clumpiness: float = 0.0,
        **kwargs: Any,
    ) -> None:
        # Uniform fornece posicionamento, observações e ciclo de recompensa. Os mapas
        # de madeira/pedra criados em sua configuração são substituídos abaixo.
        super().__init__(
            *args,
            starting_agent_coin=0,
            starting_wood_coverage=0.001,
            starting_stone_coverage=0.001,
            **kwargs,
        )
        self.starting_agent_food = float(starting_agent_food)
        self.food_consumption_interval = int(food_consumption_interval)
        self.food_consumption_amount = float(food_consumption_amount)
        self.starvation_penalty = float(starvation_penalty)
        self.food_reserve_shortfall_weight = float(food_reserve_shortfall_weight)
        self.food_reserve_warning_horizon = int(food_reserve_warning_horizon)
        if starting_food_coverage >= 1:
            starting_food_coverage /= np.prod(self.world_size)
        self.layout_specs = {
            "Food": {
                "starting_coverage": float(starting_food_coverage),
                "regen_halfwidth": int(food_regen_halfwidth),
                "regen_weight": float(food_regen_weight),
                "max_health": int(food_max_health),
            }
        }
        self.clumpiness = {"Food": float(food_clumpiness)}
        if not 0 < starting_food_coverage < 1:
            raise ValueError("starting_food_coverage deve estar entre zero e um.")
        if not 0 < self.food_reserve_warning_horizon <= self.food_consumption_interval:
            raise ValueError("O horizonte preventivo deve caber no intervalo de consumo.")
        self.source_maps = {"Food": np.zeros(self.world_size, dtype=np.float32)}
        self._starvation_steps: dict[int, int] = {}
        self._total_starvation_steps: dict[int, int] = {}
        self._cumulative_starvation_penalty: dict[int, float] = {}
        self._food_reserve_shortfall: dict[int, float] = {}
        self._cumulative_food_reserve_penalty: dict[int, float] = {}
        self._food_reserve_urgency = 0.0
        self._steps_until_food_consumption = self.food_consumption_interval
        self._food_consumed: dict[int, float] = {}

    def reset_starting_layout(self) -> None:
        target = max(
            1,
            int(round(self.layout_specs["Food"]["starting_coverage"] * np.prod(self.world_size))),
        )
        candidates = np.argwhere(self.world.maps.empty)
        chosen = candidates[np.random.choice(len(candidates), size=target, replace=False)]
        food = np.zeros(self.world_size, dtype=np.float32)
        food[chosen[:, 0], chosen[:, 1]] = 1.0
        self.source_maps["Food"] = food
        self.world.maps.set("Food", food)
        self.world.maps.set("FoodSourceBlock", food)

    def reset_agent_states(self) -> None:
        super().reset_agent_states()
        for agent in self.world.agents:
            agent.state["inventory"]["Coin"] = 0.0
            agent.state["inventory"]["Food"] = self.starting_agent_food

    def additional_reset_steps(self) -> None:
        agent_ids = [agent.idx for agent in self.world.agents]
        self._starvation_steps = {idx: 0 for idx in agent_ids}
        self._total_starvation_steps = {idx: 0 for idx in agent_ids}
        self._cumulative_starvation_penalty = {idx: 0.0 for idx in agent_ids}
        self._food_reserve_shortfall = {idx: 0.0 for idx in agent_ids}
        self._cumulative_food_reserve_penalty = {idx: 0.0 for idx in agent_ids}
        self._food_consumed = {idx: 0.0 for idx in agent_ids}
        self._food_reserve_urgency = 0.0
        self._steps_until_food_consumption = self.food_consumption_interval
        metrics = self.get_current_optimization_metrics()
        self.curr_optimization_metric = deepcopy(metrics)
        self.init_optimization_metric = deepcopy(metrics)
        self.prev_optimization_metric = deepcopy(metrics)

    def scenario_step(self) -> None:
        self._regenerate_food()
        consume_now = self.world.timestep % self.food_consumption_interval == 0
        remainder = self.world.timestep % self.food_consumption_interval
        self._steps_until_food_consumption = (
            self.food_consumption_interval
            if remainder == 0
            else self.food_consumption_interval - remainder
        )
        self._food_reserve_urgency = max(
            0.0,
            1.0 - self._steps_until_food_consumption / self.food_reserve_warning_horizon,
        )
        for agent in self.world.agents:
            if consume_now:
                available = float(agent.state["inventory"]["Food"])
                consumed = min(available, self.food_consumption_amount)
                agent.state["inventory"]["Food"] = max(
                    0.0, available - self.food_consumption_amount
                )
                self._food_consumed[agent.idx] += consumed
            available = float(agent.state["inventory"]["Food"])
            shortfall = max(0.0, self.food_consumption_amount - available)
            self._food_reserve_shortfall[agent.idx] = shortfall
            self._cumulative_food_reserve_penalty[agent.idx] += (
                self.food_reserve_shortfall_weight
                * shortfall
                * self._food_reserve_urgency
            )
            if available <= 0:
                self._starvation_steps[agent.idx] += 1
                self._total_starvation_steps[agent.idx] += 1
                self._cumulative_starvation_penalty[agent.idx] += self.starvation_penalty
            else:
                self._starvation_steps[agent.idx] = 0

    def _regenerate_food(self) -> None:
        spec = self.layout_specs["Food"]
        diameter = 1 + 2 * spec["regen_halfwidth"]
        kernel = spec["regen_weight"] * np.ones((diameter, diameter)) / diameter**2
        resource = self.world.maps.get("Food")
        sources = self.world.maps.get("FoodSourceBlock")
        spawnable = ((self.world.maps.empty + resource + sources) > 0) * (sources > 0)
        health = np.maximum(resource, sources)
        respawn = np.random.rand(*health.shape) < signal.convolve2d(
            health, kernel, "same"
        )
        self.world.maps.set(
            "Food", np.minimum(resource + respawn * spawnable, spec["max_health"])
        )

    def get_current_optimization_metrics(self) -> dict[Any, float]:
        metrics = {
            agent.idx: -self._cumulative_starvation_penalty.get(agent.idx, 0.0)
            - self._cumulative_food_reserve_penalty.get(agent.idx, 0.0)
            for agent in self.world.agents
        }
        metrics[self.world.planner.idx] = 0.0
        return metrics

    def scenario_metrics(self) -> dict[str, float]:
        metrics = {}
        for agent in self.world.agents:
            idx = agent.idx
            metrics[f"food/{idx}/inventory"] = float(agent.state["inventory"]["Food"])
            metrics[f"food/{idx}/starvation_steps"] = float(
                self._starvation_steps.get(idx, 0)
            )
            metrics[f"food/{idx}/total_starvation_steps"] = float(
                self._total_starvation_steps.get(idx, 0)
            )
            metrics[f"food/{idx}/starvation_penalty"] = float(
                self._cumulative_starvation_penalty.get(idx, 0.0)
            )
            metrics[f"food/{idx}/reserve_shortfall"] = float(
                self._food_reserve_shortfall.get(idx, 0.0)
            )
            metrics[f"food/{idx}/reserve_penalty"] = float(
                self._cumulative_food_reserve_penalty.get(idx, 0.0)
            )
            metrics[f"food/{idx}/reserve_urgency"] = self._food_reserve_urgency
            metrics[f"food/{idx}/steps_until_consumption"] = float(
                self._steps_until_food_consumption
            )
            metrics[f"food/{idx}/consumed"] = float(self._food_consumed.get(idx, 0.0))
        return metrics


if not scenario_registry.has(FOOD_ONLY_SCENARIO_NAME):
    scenario_registry.add(FoodOnlySurvival)


def ensure_food_only_scenario_registered() -> None:
    if not scenario_registry.has(FOOD_ONLY_SCENARIO_NAME):
        raise RuntimeError("O cenário de sobrevivência com comida não foi registrado.")
