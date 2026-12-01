from pathlib import Path

import numpy as np
import torch

from src.env.dqn_2agents.environment import SharedPolicyEnvironment
from src.env.dqn_2agents.train import (
    epsilon_at_step,
    evaluate_policy,
    load_config,
    run_training,
)
from src.models.dqn import NStepAccumulator, ReplayBuffer, SharedDQNAgent

CONFIG_PATH = Path("src/env/dqn_2agents/config.yaml")


def test_epsilon_schedule() -> None:
    config = {"start": 1.0, "end": 0.1, "decay_steps": 100}
    assert epsilon_at_step(config, 0) == 1.0
    assert epsilon_at_step(config, 100) == 0.1
    assert epsilon_at_step(config, 200) == 0.1


def test_shared_environment_generates_one_transition_per_worker() -> None:
    config = load_config(CONFIG_PATH)["environment"]
    config["world_size"] = [8, 8]
    config["episode_length"] = 2
    environment = SharedPolicyEnvironment(config, seed=7)
    observations, masks = environment.reset()

    assert set(observations) == {"0", "1"}
    assert observations["0"].shape == observations["1"].shape
    assert masks["0"].shape == (environment.action_dim,)

    actions = {worker_id: 0 for worker_id in environment.worker_ids}
    _, _, rewards, done, _ = environment.step(actions)
    assert set(rewards) == {"0", "1"}
    assert not done


def test_food_is_tradable_and_starvation_penalty_repeats_each_step() -> None:
    config = load_config(CONFIG_PATH)["environment"]
    config["world_size"] = [8, 8]
    config["episode_length"] = 52
    config["scenario_config"].update(
        {
            "starting_agent_food": 10,
            "food_consumption_amount": 10,
            "starvation_penalty": 100,
            "food_reserve_shortfall_weight": 0,
        }
    )
    environment = SharedPolicyEnvironment(config, seed=11)
    environment.reset()

    assert "Food" in environment.env.world.maps.keys()
    assert "FoodSourceBlock" in environment.env.world.maps.keys()
    assert environment.action_dim == 72
    market = environment.env.get_component("ContinuousDoubleAuction")
    assert set(market.commodities) == {"Food", "Stone", "Wood"}
    assert all(agent.state["inventory"]["Food"] == 10 for agent in environment.env.world.agents)

    actions = {worker_id: 0 for worker_id in environment.worker_ids}
    rewards = None
    for _ in range(50):
        _, _, rewards, _, _ = environment.step(actions)

    assert rewards is not None
    assert all(np.isclose(reward, -100.0) for reward in rewards.values())
    assert all(agent.state["inventory"]["Food"] == 0 for agent in environment.env.world.agents)

    _, _, rewards, _, _ = environment.step(actions)
    assert all(np.isclose(reward, -100.0) for reward in rewards.values())
    assert environment.env._cumulative_starvation_penalty == {0: 200.0, 1: 200.0}
    assert environment.env._total_starvation_steps == {0: 2, 1: 2}
    metrics = environment.episode_metrics()
    assert metrics["food_0_total_starvation_steps"] == 2
    assert "food_0_escrow" in metrics
    assert "food_0_collected" in metrics


def test_food_reserve_shortfall_penalty_warns_before_starvation() -> None:
    config = load_config(CONFIG_PATH)["environment"]
    config["world_size"] = [8, 8]
    config["episode_length"] = 52
    config["scenario_config"].update(
        {
            "starting_agent_food": 6,
            "food_consumption_amount": 5,
            "starvation_penalty": 100,
            "food_reserve_shortfall_weight": 2,
            "food_reserve_warning_horizon": 25,
        }
    )
    environment = SharedPolicyEnvironment(config, seed=12)
    environment.reset()
    actions = {worker_id: 0 for worker_id in environment.worker_ids}

    for _ in range(50):
        _, _, rewards, _, _ = environment.step(actions)

    assert environment.env._food_reserve_urgency == 0
    assert environment.env._cumulative_food_reserve_penalty == {0: 0.0, 1: 0.0}
    assert environment.env._total_starvation_steps == {0: 0, 1: 0}

    for _ in range(26):
        environment.step(actions)
    current_shortfalls = {
        agent.idx: max(0.0, 5 - agent.state["inventory"]["Food"])
        for agent in environment.env.world.agents
    }
    assert np.isclose(environment.env._food_reserve_urgency, 1 - 24 / 25)
    assert environment.env._cumulative_food_reserve_penalty == {
        idx: 2 * current_shortfalls[idx] * environment.env._food_reserve_urgency
        for idx in current_shortfalls
    }


def test_food_sales_are_blocked_at_the_protected_reserve() -> None:
    config = load_config(CONFIG_PATH)["environment"]
    config["world_size"] = [8, 8]
    config["episode_length"] = 2
    config["scenario_config"]["starting_agent_food"] = 5
    environment = SharedPolicyEnvironment(config, seed=13)
    _, masks = environment.reset()

    sell_food_actions = environment._sell_food_actions
    assert sell_food_actions.size > 0
    assert all(not masks[worker_id][sell_food_actions].any() for worker_id in masks)

    config = load_config(CONFIG_PATH)["environment"]
    config["world_size"] = [8, 8]
    config["episode_length"] = 2
    config["scenario_config"]["starting_agent_food"] = 6
    environment = SharedPolicyEnvironment(config, seed=13)
    _, masks = environment.reset()
    assert all(masks[worker_id][sell_food_actions].any() for worker_id in masks)


def test_balanced_exploration_samples_groups_instead_of_actions() -> None:
    agent = SharedDQNAgent(2, 8, [4], 1e-3, 0.99, 10, "cpu", seed=4)
    groups = np.asarray(["NoOp", "Build", "Trade", "Trade", "Trade", "Trade", "Gather", "Gather"])
    counts = {group: 0 for group in np.unique(groups)}
    for _ in range(4000):
        action = agent.select_action(np.zeros(2), np.ones(8, dtype=np.bool_), 1.0, groups)
        counts[groups[action]] += 1
    frequencies = np.asarray(list(counts.values())) / 4000
    assert np.all(np.abs(frequencies - 0.25) < 0.04)


def test_market_exploration_targets_only_valid_market_actions() -> None:
    agent = SharedDQNAgent(2, 10, [4], 1e-3, 0.99, 10, "cpu", seed=5)
    mask = np.ones(10, dtype=np.bool_)
    mask[7] = False
    selected = {
        agent.select_action(
            np.zeros(2),
            mask,
            epsilon=0.0,
            market_epsilon=1.0,
            first_market_action=6,
        )
        for _ in range(200)
    }
    assert selected <= {6, 8, 9}
    assert selected == {6, 8, 9}


def test_replay_buffer_reserves_market_and_completed_cycle_samples() -> None:
    buffer = ReplayBuffer(
        100,
        observation_dim=2,
        action_dim=10,
        seed=9,
        market_fraction=0.4,
        completed_cycle_fraction=0.2,
        first_market_action=6,
        first_completed_cycle_action=8,
    )
    mask = np.ones(10, dtype=np.bool_)
    for action in ([0] * 40 + [6] * 30 + [8] * 30):
        buffer.add(np.zeros(2), action, 0, np.ones(2), False, mask)
    actions = buffer.sample(50)["actions"]
    assert np.count_nonzero(actions == 6) >= 20
    assert np.count_nonzero(actions == 8) >= 10


def test_n_step_accumulator_aggregates_and_flushes_terminal_prefixes() -> None:
    accumulator = NStepAccumulator(n_step=3, gamma=0.5)
    mask = np.ones(2, dtype=np.bool_)
    assert not accumulator.add(np.asarray([0]), 0, 1, np.asarray([1]), False, mask)
    assert not accumulator.add(np.asarray([1]), 0, 2, np.asarray([2]), False, mask)
    emitted = accumulator.add(np.asarray([2]), 0, 4, np.asarray([3]), False, mask)
    assert len(emitted) == 1
    assert np.isclose(emitted[0].reward, 3.0)
    assert emitted[0].n_steps == 3

    emitted = accumulator.add(np.asarray([3]), 0, 8, np.asarray([4]), True, mask)
    assert [transition.n_steps for transition in emitted] == [3, 2, 1]
    assert all(transition.done for transition in emitted)


def test_dqn_updates_and_exports_policy(tmp_path: Path) -> None:
    observation_dim = 5
    action_dim = 3
    buffer = ReplayBuffer(32, observation_dim, action_dim, seed=1)
    for index in range(16):
        observation = np.full(observation_dim, index, dtype=np.float32)
        buffer.add(observation, index % action_dim, 1.0, observation + 1, False, np.ones(3))

    agent = SharedDQNAgent(
        observation_dim=observation_dim,
        action_dim=action_dim,
        hidden_dims=[16],
        learning_rate=1e-3,
        gamma=0.99,
        gradient_clip=10,
        device="cpu",
        seed=1,
    )
    metrics = agent.update(buffer, batch_size=8)
    assert metrics["loss"] >= 0

    policy_path = tmp_path / "policy.pt"
    agent.save(policy_path, {"test": True})
    checkpoint = torch.load(policy_path)
    assert checkpoint["observation_dim"] == observation_dim
    assert "model_state_dict" in checkpoint
    loaded_agent = SharedDQNAgent.load(policy_path)
    assert loaded_agent.action_dim == action_dim
    assert loaded_agent.algorithm == "dqn"


def test_evaluation_uses_reproducible_seed_bank() -> None:
    config = load_config(CONFIG_PATH)["environment"]
    config["world_size"] = [8, 8]
    config["episode_length"] = 2
    probe = SharedPolicyEnvironment(config, seed=20)
    probe.reset()
    agent = SharedDQNAgent(
        observation_dim=probe.observation_dim,
        action_dim=probe.action_dim,
        hidden_dims=[8],
        learning_rate=1e-3,
        gamma=0.99,
        gradient_clip=10,
        device="cpu",
        seed=20,
    )

    first = evaluate_policy(config, agent, seeds=[1001, 1002])
    second = evaluate_policy(config, agent, seeds=[1001, 1002])
    assert first == second
    assert 0 <= first["evaluation_survival_rate"] <= 1
    assert "evaluation_max_starvation_steps" in first


def test_training_smoke_logs_artifacts(tmp_path: Path) -> None:
    config = load_config(CONFIG_PATH)
    config["experiment"].update(
        {
            "name": "test-shared-dqn",
            "run_name": "smoke",
            "tracking_database": str(tmp_path / "mlflow.db"),
            "mlflow_artifact_dir": str(tmp_path / "mlflow-artifacts"),
            "artifact_dir": str(tmp_path / "artifacts"),
        }
    )
    config["environment"]["world_size"] = [8, 8]
    config["environment"]["episode_length"] = 5
    config["model"]["hidden_dims"] = [16]
    config["training"].update(
        {
            "episodes": 5,
            "use_gpu": False,
            "evaluation_interval": 1,
            "evaluation_episodes": 1,
            "final_evaluation_episodes": 1,
            "early_stopping_patience_evaluations": 1,
            "safe_utility_min_survival_rate": 0.0,
            "safe_utility_min_full_episode_survival_rate": 0.0,
            "target_sync_updates": 1,
        }
    )
    config["replay_buffer"].update(
        {"capacity": 64, "batch_size": 2, "learning_starts": 1000}
    )
    policy_path = run_training(config)

    assert policy_path.is_file()
    assert (policy_path.parent / "policy_best_survival.pt").is_file()
    assert (policy_path.parent / "policy_best_mean_starvation.pt").is_file()
    assert (policy_path.parent / "policy_best_utility.pt").is_file()
    assert (policy_path.parent / "policy_best_safe_utility.pt").is_file()
    assert (policy_path.parent / "final_evaluation_1_seeds.csv").is_file()
    assert (policy_path.parent / "training_metrics.csv").is_file()
    metrics_text = (policy_path.parent / "training_metrics.csv").read_text(encoding="utf-8")
    assert len(metrics_text.splitlines()) == 3
    assert "iterations_per_second" in metrics_text
    assert "transitions_per_second" in metrics_text
    assert (policy_path.parent / "action_analysis" / "action_group_frequencies.csv").is_file()
    assert (policy_path.parent / "action_analysis" / "action_group_heatmap.png").is_file()
    assert len(list((policy_path.parent / "episode_frames").glob("*.png"))) >= 5
