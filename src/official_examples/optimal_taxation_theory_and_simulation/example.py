"""Versão Python de ``optimal_taxation_theory_and_simulation.ipynb``.

Fonte: https://github.com/salesforce/ai-economist/blob/master/tutorials/
       optimal_taxation_theory_and_simulation.ipynb

Copyright (c) 2020, salesforce.com, inc.
SPDX-License-Identifier: BSD-3-Clause

As células específicas do Colab foram removidas. Valores que o notebook exibe
implicitamente são impressos e o gráfico teórico é mostrado ou salvo explicitamente.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from ai_economist import foundation

ENV_CONFIG = {
    "scenario_name": "layout_from_file/simple_wood_and_stone",
    "components": [
        ("Build", {"skill_dist": "pareto", "payment_max_skill_multiplier": 3}),
        ("ContinuousDoubleAuction", {"max_num_orders": 5}),
        ("Gather", {}),
        ("PeriodicBracketTax", {"bracket_spacing": "us-federal", "period": 100}),
    ],
    "env_layout_file": "quadrant_25x25_20each_30clump.txt",
    "fixed_four_skill_and_loc": True,
    "n_agents": 4,
    "world_size": [25, 25],
    "episode_length": 1000,
    "multi_action_mode_agents": False,
    "multi_action_mode_planner": True,
    "flatten_observations": False,
    "flatten_masks": True,
}


def income_earned(labor, skill):
    """Return income as labor multiplied by skill."""
    return labor * skill


def utility(labor, skill):
    """Return isoelastic utility from income minus labor disutility."""

    def isoelastic_utility(income, eta=0.35):
        return (income ** (1 - eta) - 1) / (1 - eta)

    income = income_earned(labor, skill)
    return isoelastic_utility(income) - labor


def plot_utility_curve(skill, ax):
    """Plot utility as a function of labor and mark its discrete maximum."""
    labor_array = np.linspace(0, 1000, 501)
    utility_array = utility(labor_array, skill)
    maximum_index = int(np.argmax(utility_array))
    ax.plot(labor_array, utility_array, label=f"Skill = {skill}")
    ax.plot(
        labor_array[maximum_index],
        utility_array[maximum_index],
        "k*",
        markersize=10,
    )


def create_utility_figure():
    """Create the theoretical utility figure from the official notebook."""
    fig, ax = plt.subplots(1, 1, figsize=(16, 6))
    for skill in [10, 15, 20, 30]:
        plot_utility_curve(skill, ax)
    ax.set_xlabel("Labor Performed", fontsize=20)
    ax.set_ylabel("Utility Experienced", fontsize=20)
    ax.set_xlim(left=0, right=1000)
    ax.set_ylim(bottom=0)
    ax.legend()
    fig.tight_layout()
    return fig


def _print_environment_inspection(env, observations) -> None:
    """Print values that Jupyter renders automatically in the source notebook."""
    print("\nWorker agents:")
    print(env.world.agents)

    print("\nAgent 0 state:")
    print(env.world.agents[0].state)

    agent0 = env.get_agent(agent_idx=0)
    print("\nAgent 0 index:")
    print(agent0.idx)

    print("\nObservation keys:")
    print(observations.keys())
    print("Agent 0 observation keys:")
    print(observations["0"].keys())

    print("\nBuilding income by worker:")
    for agent in env.world.agents:
        print(f"Agent {agent.idx} coin-per-house: {agent.state['build_payment']}")

    print("\nSocial planner:")
    print(env.world.planner)

    planner = env.get_agent(agent_idx="p")
    print("\nAction dimensions:")
    print(f"Worker agent 0: {agent0.action_dim}")
    print(f"Planner: {planner.action_dim}")


def run(
    show_plots: bool = True,
    output_dir: Optional[Path] = None,
    seed: int = 42,
) -> None:
    """Execute the official optimal-taxation theory and simulation tutorial."""
    random.seed(seed)
    np.random.seed(seed)

    print("Creating the theoretical utility curves...")
    utility_figure = create_utility_figure()

    print("Creating the Foundation environment with periodic bracket taxes...")
    env = foundation.make_env_instance(**ENV_CONFIG)
    observations = env.reset()
    _print_environment_inspection(env, observations)

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / "utility_by_skill.png"
        utility_figure.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"\nSaved utility figure to {output_path.resolve()}")

    print(
        "\nThis tutorial configures and inspects the tax environment; it does not "
        "train worker or planner policies."
    )
    if show_plots:
        print("Close the Matplotlib window to finish the example.")
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    run()
