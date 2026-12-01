"""Cenário econômico com comida coletável, negociável e fome progressiva."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np
from ai_economist.foundation.base.base_env import scenario_registry
from ai_economist.foundation.entities.landmarks import Landmark, landmark_registry
from ai_economist.foundation.entities.resources import Resource, resource_registry
from ai_economist.foundation.scenarios.simple_wood_and_stone.dynamic_layout import Uniform
from scipy import signal

FOOD_SCENARIO_NAME = "uniform/food_wood_and_stone"


def _register_food_entities() -> None:
    """Registra Food e seu bloco-fonte sem alterar o pacote instalado."""
    if not resource_registry.has("Food"):

        @resource_registry.add
        class Food(Resource):
            name = "Food"
            color = np.array([235, 126, 52]) / 255.0
            collectible = True

    if not landmark_registry.has("FoodSourceBlock"):

        @landmark_registry.add
        class FoodSourceBlock(Landmark):
            name = "FoodSourceBlock"
            color = np.array(resource_registry.get("Food").color)
            ownable = False
            solid = False


_register_food_entities()


class FoodWoodAndStone(Uniform):
    """Estende o cenário uniforme com comida, consumo e fome recorrente.

    As penalidades por fome e por déficit da reserva mínima são acumuladas no
    objetivo. Assim, cada passo em uma condição insegura produz um custo que não
    é devolvido quando o agente volta a se alimentar.
    """

    name = FOOD_SCENARIO_NAME
    required_entities = ["Wood", "Stone", "Food"]

    def __init__(
        self,
        *args: Any,
        starting_agent_food: float = 10,
        food_consumption_interval: int = 50,
        food_consumption_amount: float = 10,
        starvation_penalty: float = 100,
        food_reserve_shortfall_weight: float = 0,
        food_reserve_warning_horizon: int = 25,
        starting_food_coverage: float = 0.08,
        food_regen_halfwidth: int = 1,
        food_regen_weight: float = 0.01,
        food_max_health: int = 1,
        food_clumpiness: float = 0.35,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)

        self.starting_agent_food = float(starting_agent_food)
        self.food_consumption_interval = int(food_consumption_interval)
        self.food_consumption_amount = float(food_consumption_amount)
        self.starvation_penalty = float(starvation_penalty)
        self.food_reserve_shortfall_weight = float(food_reserve_shortfall_weight)
        self.food_reserve_warning_horizon = int(food_reserve_warning_horizon)
        assert self.starting_agent_food >= 0
        assert self.food_consumption_interval > 0
        assert self.food_consumption_amount > 0
        assert self.starvation_penalty >= 0
        assert self.food_reserve_shortfall_weight >= 0
        assert 0 < self.food_reserve_warning_horizon <= self.food_consumption_interval

        if starting_food_coverage >= 1:
            starting_food_coverage /= np.prod(self.world_size)
        self.layout_specs["Food"] = {
            "starting_coverage": float(starting_food_coverage),
            "regen_halfwidth": int(food_regen_halfwidth),
            "regen_weight": float(food_regen_weight),
            "max_health": int(food_max_health),
        }
        assert 0 < self.layout_specs["Food"]["starting_coverage"] < 1
        assert 0 <= self.layout_specs["Food"]["regen_halfwidth"] <= 3
        assert 0 <= self.layout_specs["Food"]["regen_weight"] <= 1
        assert self.layout_specs["Food"]["max_health"] > 0
        self.clumpiness["Food"] = float(food_clumpiness)
        assert 0 <= self.clumpiness["Food"] <= 1

        self.source_prob_maps["Food"] = np.full(
            self.world_size, self.layout_specs["Food"]["starting_coverage"]
        )
        self.source_maps["Food"] = np.zeros(self.world_size, dtype=np.float32)
        self._starvation_steps: dict[int, int] = {}
        self._total_starvation_steps: dict[int, int] = {}
        self._cumulative_starvation_penalty: dict[int, float] = {}
        self._food_reserve_shortfall: dict[int, float] = {}
        self._food_reserve_urgency: float = 0.0
        self._steps_until_food_consumption: int = self.food_consumption_interval
        self._cumulative_food_reserve_penalty: dict[int, float] = {}
        self._food_consumed: dict[int, float] = {}

    def reset_starting_layout(self) -> None:
        """Cria madeira/pedra normalmente e distribui fontes de comida ao acaso."""
        super().reset_starting_layout()

        target = max(
            1,
            int(round(self.layout_specs["Food"]["starting_coverage"] * np.prod(self.world_size))),
        )
        candidates = np.argwhere(self.world.maps.empty)
        if len(candidates) < target:
            raise RuntimeError("Não há células vazias suficientes para distribuir Food.")
        chosen = candidates[np.random.choice(len(candidates), size=target, replace=False)]
        food_sources = np.zeros(self.world_size, dtype=np.float32)
        food_sources[chosen[:, 0], chosen[:, 1]] = 1.0
        self.source_maps["Food"] = food_sources
        self.world.maps.set("Food", food_sources)
        self.world.maps.set("FoodSourceBlock", food_sources)

    def reset_agent_states(self) -> None:
        super().reset_agent_states()
        for agent in self.world.agents:
            agent.state["inventory"]["Food"] = self.starting_agent_food

    def additional_reset_steps(self) -> None:
        self._starvation_steps = {agent.idx: 0 for agent in self.world.agents}
        self._total_starvation_steps = {agent.idx: 0 for agent in self.world.agents}
        self._cumulative_starvation_penalty = {
            agent.idx: 0.0 for agent in self.world.agents
        }
        self._food_reserve_shortfall = {agent.idx: 0.0 for agent in self.world.agents}
        self._food_reserve_urgency = 0.0
        self._steps_until_food_consumption = self.food_consumption_interval
        self._cumulative_food_reserve_penalty = {
            agent.idx: 0.0 for agent in self.world.agents
        }
        self._food_consumed = {agent.idx: 0.0 for agent in self.world.agents}
        super().additional_reset_steps()

    def scenario_step(self) -> None:
        super().scenario_step()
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
            1.0
            - self._steps_until_food_consumption / self.food_reserve_warning_horizon,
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
        resource_map = self.world.maps.get("Food")
        source_blocks = self.world.maps.get("FoodSourceBlock")
        spawnable = (self.world.maps.empty + resource_map + source_blocks) > 0
        spawnable *= source_blocks > 0
        health = np.maximum(resource_map, source_blocks)
        respawn = np.random.rand(*health.shape) < signal.convolve2d(
            health, kernel, "same"
        )
        respawn *= spawnable
        self.world.maps.set(
            "Food", np.minimum(resource_map + respawn, spec["max_health"])
        )

    def get_current_optimization_metrics(self) -> dict[Any, float]:
        metrics = super().get_current_optimization_metrics()
        for agent in self.world.agents:
            metrics[agent.idx] -= self._cumulative_starvation_penalty.get(agent.idx, 0.0)
            metrics[agent.idx] -= self._cumulative_food_reserve_penalty.get(
                agent.idx, 0.0
            )
        return metrics

    def scenario_metrics(self) -> dict[str, float]:
        metrics = deepcopy(super().scenario_metrics())
        for agent in self.world.agents:
            idx = agent.idx
            metrics[f"food/{idx}/inventory"] = float(agent.state["inventory"]["Food"])
            metrics[f"food/{idx}/escrow"] = float(agent.state["escrow"]["Food"])
            metrics[f"food/{idx}/starvation_steps"] = float(
                self._starvation_steps.get(idx, 0)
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
            metrics[f"food/{idx}/total_starvation_steps"] = float(
                self._total_starvation_steps.get(idx, 0)
            )
            metrics[f"food/{idx}/consumed"] = float(self._food_consumed.get(idx, 0.0))
        return metrics


if not scenario_registry.has(FOOD_SCENARIO_NAME):
    scenario_registry.add(FoodWoodAndStone)


def ensure_food_scenario_registered() -> None:
    """Import hook explícito usado pelo adaptador do ambiente."""
    if not scenario_registry.has(FOOD_SCENARIO_NAME):
        raise RuntimeError("O cenário com comida não foi registrado.")
