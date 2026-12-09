"""Testes da avaliação congelada de construtores e especuladores."""

import csv
from copy import deepcopy
from pathlib import Path

from src.env.dqn_2agents.train import load_config
from src.env.mixed_policy_evaluation.environment import MixedPolicyEvaluationEnvironment
from src.env.mixed_policy_evaluation.evaluate import (
    assign_roles,
    policy_mask,
    run_evaluation,
)
from src.models.dqn.conv_agent import ConvSharedDQNAgent

CONFIG_PATH = Path("src/env/mixed_policy_evaluation/config.yaml")


def test_role_assignment_uses_rounded_configured_fraction() -> None:
    assignments = assign_roles([str(index) for index in range(10)], 0.6, seed=3)
    assert sum(role == "builder" for role in assignments.values()) == 6
    assert sum(role == "speculator" for role in assignments.values()) == 4


def test_role_masks_preserve_builder_build_and_disable_speculator_build() -> None:
    import numpy as np

    mask = np.ones(10, dtype=np.bool_)
    assert policy_mask("builder", mask)[5]
    assert not policy_mask("speculator", mask)[5]


def test_mixed_environment_enables_collection_of_all_resources() -> None:
    config = deepcopy(load_config(CONFIG_PATH))
    environment = MixedPolicyEvaluationEnvironment(config["environment"], seed=103)
    observations, _ = environment.reset()
    agent = environment.env.get_agent("0")
    row, column = (int(value) for value in agent.loc)
    before = {
        resource: float(agent.state["inventory"][resource])
        for resource in ("Food", "Wood", "Stone")
    }
    for resource in before:
        environment.env.world.maps.set_point(resource, row, column, 1)

    environment.step({worker: 0 for worker in observations})

    for resource, initial in before.items():
        assert agent.state["inventory"][resource] >= initial + 1
    assert environment.env.get_component("Gather").collectible_resources == {
        "Food",
        "Wood",
        "Stone",
    }


def _save_policy(path: Path, environment: MixedPolicyEvaluationEnvironment) -> None:
    policy = ConvSharedDQNAgent(
        spatial_shape=environment.spatial_shape,
        vector_dim=environment.vector_dim,
        action_dim=environment.action_dim,
        hidden_dims=[256, 256],
        encoder_config={
            "channels": [16, 32],
            "kernels": [3, 3],
            "strides": [1, 2],
            "paddings": [1, 1],
            "latent_dim": 128,
        },
        learning_rate=1e-4,
        gamma=0.99,
        gradient_clip=10,
        device="cpu",
        seed=1,
    )
    policy.save(path, metadata={"test": True})


def test_mixed_evaluation_smoke(tmp_path: Path) -> None:
    config = deepcopy(load_config(CONFIG_PATH))
    config["environment"]["n_agents"] = 2
    config["environment"]["episode_length"] = 2
    config["population"]["builder_fraction"] = 0.5
    config["evaluation"]["seeds"] = [101, 102]
    config["experiment"].update(
        {
            "name": "test-mixed-policy-evaluation",
            "run_name": "smoke",
            "tracking_database": str(tmp_path / "mlflow.db"),
            "mlflow_artifact_dir": str(tmp_path / "mlflow-artifacts"),
            "artifact_dir": str(tmp_path / "artifacts"),
        }
    )
    environment = MixedPolicyEvaluationEnvironment(config["environment"], seed=101)
    environment.reset()
    builder_path = tmp_path / "builder.pt"
    speculator_path = tmp_path / "speculator.pt"
    _save_policy(builder_path, environment)
    _save_policy(speculator_path, environment)
    config["policies"]["builder"]["checkpoint_path"] = str(builder_path)
    config["policies"]["speculator"]["checkpoint_path"] = str(speculator_path)

    output = run_evaluation(config)

    assert (output / "agent_seed_metrics.csv").is_file()
    assert (output / "mean_timeseries_by_role.csv").is_file()
    assert (output / "summary_by_role.csv").is_file()
    assert (output / "policy_comparison.png").is_file()
    for artifact in (
        "mean_utility_by_group.png",
        "mean_food_collected_by_group.png",
        "mean_coin_by_group.png",
        "utility_components_by_group.png",
        "mean_action_frequency_by_group.png",
        "final_resource_inventory_by_group.png",
        "mean_starvation_by_seed.png",
        "survival_rate_by_seed.png",
        "best_utility_seed_timeline.png",
        "best_utility_seed_agent_trajectories.png",
        "best_utility_seed_agent_action_frequency.png",
        "best_utility_seed_agent_action_frequency.csv",
        "evaluation_parameters.csv",
        "evaluation_parameters.png",
    ):
        assert (output / artifact).is_file()
    with (output / "agent_seed_metrics.csv").open(encoding="utf-8") as stream:
        agent_row = next(csv.DictReader(stream))
    assert "food_collected" in agent_row
    with (output / "summary_by_role.csv").open(encoding="utf-8") as stream:
        summary_row = next(csv.DictReader(stream))
    assert "food_collected_mean" in summary_row
    with (output / "population_composition.csv").open(encoding="utf-8") as stream:
        composition = next(csv.DictReader(stream))
    assert composition["population_total_agents"] == "2"
    assert composition["population_builder_fraction_effective"] == "0.5"

