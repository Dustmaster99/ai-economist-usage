"""Adaptador espacial para a DQN convolucional."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from ai_economist import foundation

from src.env.configurable_gather import ensure_configurable_gather_registered
from src.env.dqn_conv_input.food_only_scenario import (
    ensure_food_only_scenario_registered,
)


class ConvFoodEnvironment:
    """Expõe mapas estruturados e estado vetorial dos trabalhadores."""

    spatial_channel_names = (
        "food",
        "food_sources",
        "self_position",
        "other_agents",
        "relative_row",
        "relative_column",
    )
    vector_feature_names = (
        "food_inventory_ratio",
        "is_starving",
        "reserve_shortfall_ratio",
        "reserve_urgency",
        "steps_until_consumption_ratio",
        "episode_progress",
    )

    def __init__(self, config: Mapping[str, Any], seed: int):
        ensure_configurable_gather_registered()
        ensure_food_only_scenario_registered()
        self.config = dict(config)
        scenario_config = dict(self.config.get("scenario_config", {}))
        components = [
            (entry["name"], dict(entry.get("config", {})))
            for entry in self.config["components"]
        ]
        self.worker_ids = [str(index) for index in range(int(self.config["n_agents"]))]
        self.env = foundation.make_env_instance(
            scenario_name=self.config["scenario_name"],
            components=components,
            n_agents=len(self.worker_ids),
            world_size=list(self.config["world_size"]),
            episode_length=int(self.config["episode_length"]),
            multi_action_mode_agents=False,
            multi_action_mode_planner=False,
            flatten_observations=True,
            flatten_masks=True,
            seed=seed,
            **scenario_config,
        )
        self.episode_length = int(self.config["episode_length"])
        self._consumption_amount = float(scenario_config["food_consumption_amount"])
        self._consumption_interval = int(scenario_config["food_consumption_interval"])
        self._last_raw_observations: dict[str, dict[str, Any]] = {}

    @property
    def spatial_shape(self) -> tuple[int, int, int]:
        rows, columns = self.config["world_size"]
        return len(self.spatial_channel_names), int(rows), int(columns)

    @property
    def vector_dim(self) -> int:
        return len(self.vector_feature_names)

    @property
    def observation_dim(self) -> int:
        return int(np.prod(self.spatial_shape)) + self.vector_dim

    @property
    def action_dim(self) -> int:
        worker = self.worker_ids[0]
        return int(np.asarray(self._last_raw_observations[worker]["action_mask"]).size)

    def reset(self) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        self._last_raw_observations = self.env.reset()
        return self._encode_workers(self._last_raw_observations)

    def step(self, actions: Mapping[str, int]):
        env_actions = {worker: int(actions[worker]) for worker in self.worker_ids}
        env_actions["p"] = 0
        raw, rewards, dones, infos = self.env.step(env_actions)
        self._last_raw_observations = raw
        observations, masks = self._encode_workers(raw)
        worker_rewards = {worker: float(rewards[worker]) for worker in self.worker_ids}
        return observations, masks, worker_rewards, bool(dones["__all__"]), infos

    def encode_observation(self, worker_id: str) -> np.ndarray:
        rows, columns = self.config["world_size"]
        agent = self.env.get_agent(worker_id)
        row, column = (int(value) for value in agent.loc)
        food = np.asarray(self.env.world.maps.get("Food"), dtype=np.float32)
        sources = np.asarray(
            self.env.world.maps.get("FoodSourceBlock"), dtype=np.float32
        )
        own_position = np.zeros((rows, columns), dtype=np.float32)
        own_position[row, column] = 1.0
        other_agents = np.zeros((rows, columns), dtype=np.float32)
        for other in self.env.world.agents:
            if str(other.idx) != worker_id:
                other_agents[tuple(int(value) for value in other.loc)] = 1.0
        row_coordinates = (
            np.arange(rows, dtype=np.float32)[:, None] - row
        ) / max(1, rows - 1)
        column_coordinates = (
            np.arange(columns, dtype=np.float32)[None, :] - column
        ) / max(1, columns - 1)
        relative_row = np.broadcast_to(row_coordinates, (rows, columns))
        relative_column = np.broadcast_to(column_coordinates, (rows, columns))
        spatial = np.stack(
            (food, sources, own_position, other_agents, relative_row, relative_column)
        )

        inventory = float(agent.state["inventory"]["Food"])
        shortfall = float(self.env._food_reserve_shortfall.get(agent.idx, 0.0))
        vector = np.asarray(
            [
                inventory / max(self._consumption_amount, 1.0),
                float(inventory <= 0),
                shortfall / max(self._consumption_amount, 1.0),
                float(self.env._food_reserve_urgency),
                float(self.env._steps_until_food_consumption)
                / self._consumption_interval,
                float(self.env.world.timestep) / self.episode_length,
            ],
            dtype=np.float32,
        )
        return np.concatenate((spatial.reshape(-1), vector)).astype(
            np.float32, copy=False
        )

    def _encode_workers(self, raw_observations):
        observations = {
            worker: self.encode_observation(worker) for worker in self.worker_ids
        }
        masks = {
            worker: np.asarray(
                raw_observations[worker]["action_mask"], dtype=np.bool_
            ).reshape(-1)
            for worker in self.worker_ids
        }
        return observations, masks

    def worker_statistics(self) -> dict[str, float]:
        food = []
        labor = []
        utilities = []
        per_worker = {}
        for agent in self.env.world.agents:
            inventory = float(agent.state["inventory"]["Food"])
            worker_labor = float(agent.state["endogenous"]["Labor"])
            utility = float(self.env.curr_optimization_metric.get(agent.idx, 0.0))
            food.append(inventory)
            labor.append(worker_labor)
            utilities.append(utility)
            per_worker.update(
                {
                    f"worker_{agent.idx}_coin": 0.0,
                    f"worker_{agent.idx}_labor": worker_labor,
                    f"worker_{agent.idx}_utility": utility,
                    f"worker_{agent.idx}_food": inventory,
                    f"worker_{agent.idx}_food_escrow": 0.0,
                    f"worker_{agent.idx}_food_collected": self._food_collected(agent.idx),
                    f"worker_{agent.idx}_starvation_steps": float(
                        self.env._starvation_steps.get(agent.idx, 0)
                    ),
                    f"worker_{agent.idx}_total_starvation_steps": float(
                        self.env._total_starvation_steps.get(agent.idx, 0)
                    ),
                    f"worker_{agent.idx}_starvation_penalty": float(
                        self.env._cumulative_starvation_penalty.get(agent.idx, 0.0)
                    ),
                    f"worker_{agent.idx}_food_reserve_shortfall": float(
                        self.env._food_reserve_shortfall.get(agent.idx, 0.0)
                    ),
                    f"worker_{agent.idx}_food_reserve_penalty": float(
                        self.env._cumulative_food_reserve_penalty.get(agent.idx, 0.0)
                    ),
                    f"worker_{agent.idx}_food_reserve_urgency": float(
                        self.env._food_reserve_urgency
                    ),
                    f"worker_{agent.idx}_steps_until_food_consumption": float(
                        self.env._steps_until_food_consumption
                    ),
                    f"worker_{agent.idx}_build_payment": 0.0,
                }
            )
        world_food = float(np.asarray(self.env.world.maps.get("Food")).sum())
        return {
            "coin_mean": 0.0,
            "coin_total": 0.0,
            "labor_mean": float(np.mean(labor)),
            "wood_mean": 0.0,
            "stone_mean": 0.0,
            "food_mean": float(np.mean(food)),
            "resources_mean": float(np.mean(food)),
            "world_resource_units": world_food,
            "utility_mean": float(np.mean(utilities)),
            "coin_per_labor": 0.0,
            **per_worker,
        }

    def episode_metrics(self) -> dict[str, float]:
        result = {}
        for name, value in self.env.metrics.items():
            if np.isscalar(value):
                result[name.replace("/", "_")] = float(value)
        return result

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
