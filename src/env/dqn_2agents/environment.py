"""Adaptador do exemplo dqn-2agents para uma política DQN compartilhada."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from ai_economist import foundation

from src.env.configurable_gather import ensure_configurable_gather_registered
from src.env.dqn_2agents.food_scenario import ensure_food_scenario_registered


class SharedPolicyEnvironment:
    """Expõe somente os trabalhadores e mantém o planner em NO-OP."""

    def __init__(self, config: Mapping[str, Any], seed: int):
        ensure_configurable_gather_registered()
        ensure_food_scenario_registered()
        self.config = dict(config)
        components = [
            (entry["name"], dict(entry.get("config", {}))) for entry in self.config["components"]
        ]
        scenario_config = dict(self.config.get("scenario_config", {}))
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
        self._last_raw_observations: dict[str, dict[str, Any]] = {}
        safety_config = dict(self.config.get("safety", {}))
        self._block_food_sales = bool(
            safety_config.get("block_food_sales_below_reserve", False)
        )
        configured_reserve = safety_config.get("food_reserve_amount")
        self._food_reserve_amount = float(
            scenario_config["food_consumption_amount"]
            if configured_reserve is None
            else configured_reserve
        )
        action_map = self.env.get_agent(self.worker_ids[0]).single_action_map
        self._sell_food_actions = np.asarray(
            [
                action
                for action, action_spec in action_map.items()
                if action_spec[0] == "ContinuousDoubleAuction.Sell_Food"
            ],
            dtype=np.int64,
        )

    def reset(self) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        raw_observations = self.env.reset()
        self._last_raw_observations = raw_observations
        return self._encode_workers(raw_observations)

    def step(
        self, actions: Mapping[str, int]
    ) -> tuple[
        dict[str, np.ndarray],
        dict[str, np.ndarray],
        dict[str, float],
        bool,
        dict[str, dict[str, Any]],
    ]:
        env_actions = {worker_id: int(actions[worker_id]) for worker_id in self.worker_ids}
        env_actions["p"] = 0
        raw_observations, rewards, dones, infos = self.env.step(env_actions)
        self._last_raw_observations = raw_observations
        observations, masks = self._encode_workers(raw_observations)
        worker_rewards = {worker_id: float(rewards[worker_id]) for worker_id in self.worker_ids}
        return observations, masks, worker_rewards, bool(dones["__all__"]), infos

    @property
    def action_dim(self) -> int:
        first_id = self.worker_ids[0]
        return int(np.asarray(self._last_raw_observations[first_id]["action_mask"]).size)

    @property
    def observation_dim(self) -> int:
        first_id = self.worker_ids[0]
        return int(self.encode_observation(self._last_raw_observations[first_id]).size)

    def worker_statistics(self) -> dict[str, float]:
        coins: list[float] = []
        labor: list[float] = []
        wood: list[float] = []
        stone: list[float] = []
        food: list[float] = []
        utilities: list[float] = []
        per_worker = {}
        eta = float(self.env.isoelastic_eta)
        labor_coefficient = float(self.env.energy_weight * self.env.energy_cost)

        for agent in self.env.world.agents:
            coin = float(agent.total_endowment("Coin"))
            worker_labor = float(agent.state["endogenous"]["Labor"])
            coins.append(coin)
            labor.append(worker_labor)
            wood.append(float(agent.total_endowment("Wood")))
            stone.append(float(agent.total_endowment("Stone")))
            food.append(float(agent.state["inventory"]["Food"]))
            food_escrow = float(agent.state["escrow"]["Food"])
            coin_utility = (
                np.log(max(1.0, coin)) if eta == 1 else (coin ** (1 - eta) - 1) / (1 - eta)
            )
            base_utility = float(coin_utility - labor_coefficient * worker_labor)
            utilities.append(
                float(self.env.curr_optimization_metric.get(agent.idx, base_utility))
            )
            per_worker[f"worker_{agent.idx}_coin"] = coin
            per_worker[f"worker_{agent.idx}_labor"] = worker_labor
            per_worker[f"worker_{agent.idx}_utility"] = utilities[-1]
            per_worker[f"worker_{agent.idx}_food"] = food[-1]
            per_worker[f"worker_{agent.idx}_food_escrow"] = food_escrow
            per_worker[f"worker_{agent.idx}_food_collected"] = self._food_collected(agent.idx)
            per_worker[f"worker_{agent.idx}_starvation_steps"] = float(
                getattr(self.env, "_starvation_steps", {}).get(agent.idx, 0)
            )
            per_worker[f"worker_{agent.idx}_starvation_penalty"] = float(
                getattr(self.env, "_cumulative_starvation_penalty", {}).get(agent.idx, 0.0)
            )
            per_worker[f"worker_{agent.idx}_food_reserve_shortfall"] = float(
                getattr(self.env, "_food_reserve_shortfall", {}).get(agent.idx, 0.0)
            )
            per_worker[f"worker_{agent.idx}_food_reserve_penalty"] = float(
                getattr(self.env, "_cumulative_food_reserve_penalty", {}).get(
                    agent.idx, 0.0
                )
            )
            per_worker[f"worker_{agent.idx}_food_reserve_urgency"] = float(
                getattr(self.env, "_food_reserve_urgency", 0.0)
            )
            per_worker[f"worker_{agent.idx}_steps_until_food_consumption"] = float(
                getattr(self.env, "_steps_until_food_consumption", 0)
            )
            per_worker[f"worker_{agent.idx}_total_starvation_steps"] = float(
                getattr(self.env, "_total_starvation_steps", {}).get(agent.idx, 0)
            )
            per_worker[f"worker_{agent.idx}_build_payment"] = float(
                agent.state.get("build_payment", 0.0)
            )

        world_resources = 0.0
        for resource_name in ("Wood", "Stone", "Food"):
            if resource_name in self.env.world.maps.keys():
                world_resources += float(np.asarray(self.env.world.maps.get(resource_name)).sum())

        return {
            "coin_mean": float(np.mean(coins)),
            "coin_total": float(np.sum(coins)),
            "labor_mean": float(np.mean(labor)),
            "wood_mean": float(np.mean(wood)),
            "stone_mean": float(np.mean(stone)),
            "food_mean": float(np.mean(food)),
            "resources_mean": float(
                np.mean(np.asarray(wood) + np.asarray(stone) + np.asarray(food))
            ),
            "world_resource_units": world_resources,
            "utility_mean": float(np.mean(utilities)),
            "coin_per_labor": float(np.sum(coins) / max(np.sum(labor), 1e-8)),
            **per_worker,
        }

    def episode_metrics(self) -> dict[str, float]:
        result = {}
        for name, value in self.env.metrics.items():
            if np.isscalar(value):
                result[name.replace("/", "_")] = float(value)
        for agent in self.env.world.agents:
            result[f"food_{agent.idx}_collected"] = self._food_collected(agent.idx)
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

    @staticmethod
    def encode_observation(observation: Mapping[str, Any]) -> np.ndarray:
        """Concatena campos em uma ordem estável, excluindo apenas a máscara."""
        values = []
        preferred_order = ("world-map", "world-idx_map", "flat", "time")
        consumed = set()
        for key in preferred_order:
            if key in observation:
                values.append(np.asarray(observation[key], dtype=np.float32).reshape(-1))
                consumed.add(key)
        for key in sorted(observation):
            if key not in consumed and key != "action_mask":
                values.append(np.asarray(observation[key], dtype=np.float32).reshape(-1))
        return np.concatenate(values).astype(np.float32, copy=False)

    def _encode_workers(
        self, raw_observations: Mapping[str, Mapping[str, Any]]
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        observations = {}
        masks = {}
        for worker_id in self.worker_ids:
            observations[worker_id] = self.encode_observation(raw_observations[worker_id])
            mask = np.asarray(
                raw_observations[worker_id]["action_mask"], dtype=np.bool_
            ).reshape(-1).copy()
            if self._block_food_sales:
                agent = self.env.get_agent(worker_id)
                available_food = float(agent.state["inventory"]["Food"])
                if available_food <= self._food_reserve_amount:
                    mask[self._sell_food_actions] = False
            masks[worker_id] = mask
        return observations, masks
