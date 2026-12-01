"""Observação convolucional para comida, construção e recursos."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from src.env.dqn_conv_input.environment import ConvFoodEnvironment
from src.env.dqn_food_build.build_component import ensure_configurable_build_registered
from src.env.dqn_food_build.scenario import ensure_food_build_scenario_registered


class ConvFoodBuildEnvironment(ConvFoodEnvironment):
    """Expande a observação preservando os seis canais do checkpoint alimentar."""

    spatial_channel_names = (
        "food",
        "food_sources",
        "self_position",
        "other_agents",
        "relative_row",
        "relative_column",
        "wood",
        "wood_sources",
        "stone",
        "stone_sources",
        "houses",
    )
    vector_feature_names = (
        "food_inventory_ratio",
        "is_starving",
        "reserve_shortfall_ratio",
        "reserve_urgency",
        "steps_until_consumption_ratio",
        "episode_progress",
        "coin_ratio",
        "wood_build_ratio",
        "stone_build_ratio",
        "can_build",
    )

    def __init__(self, config: Mapping[str, Any], seed: int):
        ensure_configurable_build_registered()
        ensure_food_build_scenario_registered()
        build_config = next(
            dict(entry.get("config", {}))
            for entry in config["components"]
            if entry["name"] == "ConfigurableBuild"
        )
        self._wood_cost = float(build_config["wood_cost"])
        self._stone_cost = float(build_config["stone_cost"])
        self._build_payment = float(build_config["payment"])
        super().__init__(config, seed)

    def encode_observation(self, worker_id: str) -> np.ndarray:
        base = super().encode_observation(worker_id)
        base_spatial_size = 6 * int(np.prod(self.config["world_size"]))
        base_spatial = base[:base_spatial_size]
        base_vector = base[base_spatial_size:]
        maps = self.env.world.maps
        extra_spatial = np.stack(
            (
                np.asarray(maps.get("Wood"), dtype=np.float32),
                np.asarray(maps.get("WoodSourceBlock"), dtype=np.float32),
                np.asarray(maps.get("Stone"), dtype=np.float32),
                np.asarray(maps.get("StoneSourceBlock"), dtype=np.float32),
                np.asarray(maps.get("House"), dtype=np.float32),
            )
        ).reshape(-1)
        agent = self.env.get_agent(worker_id)
        coin = float(agent.total_endowment("Coin"))
        wood = float(agent.state["inventory"]["Wood"])
        stone = float(agent.state["inventory"]["Stone"])
        extra_vector = np.asarray(
            [
                coin / max(self._build_payment, 1.0),
                wood / self._wood_cost,
                stone / self._stone_cost,
                float(wood >= self._wood_cost and stone >= self._stone_cost),
            ],
            dtype=np.float32,
        )
        return np.concatenate(
            (base_spatial, extra_spatial, base_vector, extra_vector)
        ).astype(np.float32, copy=False)

    def worker_statistics(self) -> dict[str, float]:
        result = super().worker_statistics()
        coins = []
        wood = []
        stone = []
        for agent in self.env.world.agents:
            idx = agent.idx
            agent_coin = float(agent.total_endowment("Coin"))
            agent_wood = float(agent.total_endowment("Wood"))
            agent_stone = float(agent.total_endowment("Stone"))
            coins.append(agent_coin)
            wood.append(agent_wood)
            stone.append(agent_stone)
            result[f"worker_{idx}_coin"] = agent_coin
            result[f"worker_{idx}_wood"] = agent_wood
            result[f"worker_{idx}_stone"] = agent_stone
            result[f"worker_{idx}_build_payment"] = float(
                agent.state.get("build_payment", 0.0)
            )
        result["coin_mean"] = float(np.mean(coins))
        result["coin_total"] = float(np.sum(coins))
        result["wood_mean"] = float(np.mean(wood))
        result["stone_mean"] = float(np.mean(stone))
        result["resources_mean"] = float(
            np.mean(np.asarray(wood) + np.asarray(stone) + result["food_mean"])
        )
        total_labor = sum(
            result[f"worker_{agent.idx}_labor"] for agent in self.env.world.agents
        )
        result["coin_per_labor"] = float(np.sum(coins) / max(total_labor, 1.0))
        world_units = 0.0
        for resource in ("Food", "Wood", "Stone"):
            world_units += float(np.asarray(self.env.world.maps.get(resource)).sum())
        result["world_resource_units"] = world_units
        return result
