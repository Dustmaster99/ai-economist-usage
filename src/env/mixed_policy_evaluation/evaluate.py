"""Executa checkpoints congelados em diversas seeds e compara seus resultados."""

from __future__ import annotations

import argparse
import csv
import logging
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from src.env.dqn_2agents.train import load_config
from src.env.mixed_policy_evaluation.environment import (
    MixedPolicyEvaluationEnvironment,
)
from src.models.dqn.conv_agent import ConvSharedDQNAgent
from src.utils.logger import configure_logging
from src.utils.mlflow_tracker import MLflowTracker

ROLES = ("builder", "speculator")
logger = logging.getLogger(__name__)


def _required_checkpoint(config: Mapping[str, Any], role: str) -> Path:
    configured = config["policies"][role].get("checkpoint_path")
    if not configured:
        raise ValueError(
            f"policies.{role}.checkpoint_path está em HOLD; informe o checkpoint."
        )
    path = Path(str(configured))
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint {role} não encontrado: {path.resolve()}")
    return path


def load_policies(
    config: Mapping[str, Any], environment: MixedPolicyEvaluationEnvironment
) -> dict[str, ConvSharedDQNAgent]:
    device = str(config["evaluation"].get("device", "cpu"))
    policies = {
        role: ConvSharedDQNAgent.load(_required_checkpoint(config, role), device=device)
        for role in ROLES
    }
    for role, policy in policies.items():
        if policy.spatial_shape != environment.spatial_shape:
            raise ValueError(f"Checkpoint {role}: spatial_shape incompatível.")
        if policy.vector_dim != environment.vector_dim:
            raise ValueError(f"Checkpoint {role}: vector_dim incompatível.")
    expected_actions = {"builder": 10, "speculator": 10}
    for role, expected in expected_actions.items():
        if policies[role].action_dim != expected:
            raise ValueError(
                f"Checkpoint {role}: esperado action_dim={expected}, "
                f"recebido {policies[role].action_dim}."
            )
    return policies


def assign_roles(
    worker_ids: list[str], builder_fraction: float, seed: int
) -> dict[str, str]:
    if not 0 <= builder_fraction <= 1:
        raise ValueError("population.builder_fraction deve estar em [0, 1].")
    count = int(np.floor(len(worker_ids) * builder_fraction + 0.5))
    shuffled = list(worker_ids)
    np.random.default_rng(seed).shuffle(shuffled)
    builders = set(shuffled[:count])
    return {
        worker_id: "builder" if worker_id in builders else "speculator"
        for worker_id in worker_ids
    }


def policy_mask(
    role: str,
    mask: np.ndarray,
    environment: MixedPolicyEvaluationEnvironment | None = None,
    worker_id: str | None = None,
) -> np.ndarray:
    result = np.asarray(mask, dtype=np.bool_).copy()
    if role == "builder":
        if environment is not None and worker_id is not None:
            agent = environment.env.get_agent(worker_id)
            for index, resource in ((8, "Wood"), (9, "Stone")):
                ledger = environment.market._resource_ledger(agent, resource)
                inventory = float(agent.state["inventory"][resource])
                result[index] = bool(
                    ledger["collected_qty"] >= environment.market.quantity
                    and inventory - environment.market.quantity
                    >= environment.market.build_costs[resource]
                )
        return result
    result[5] = False
    return result


def _role_step_metrics(
    environment: MixedPolicyEvaluationEnvironment,
    assignments: Mapping[str, str],
    utilities: Mapping[str, float],
    initial_book_wealth: Mapping[str, float],
    config: Mapping[str, Any],
) -> dict[str, dict[str, float]]:
    by_role: dict[str, dict[str, float]] = {}
    for role in ROLES:
        worker_ids = [worker for worker, assigned in assignments.items() if assigned == role]
        if not worker_ids:
            continue
        agents = [environment.env.get_agent(worker) for worker in worker_ids]
        weight = float(config["evaluation"][f"{role}_book_wealth_weight"])
        book_wealth = {
            worker: float(
                environment.env.get_agent(worker).total_endowment("Coin")
                + environment.market.agent_book_inventory_value(
                    environment.env.get_agent(worker)
                )
            )
            for worker in worker_ids
        }
        financial_utility = [
            weight * (book_wealth[worker] - initial_book_wealth[worker])
            for worker in worker_ids
        ]
        survival_utility = [
            -float(
                environment.env._cumulative_starvation_penalty.get(
                    environment.env.get_agent(worker).idx, 0.0
                )
                + environment.env._cumulative_food_reserve_penalty.get(
                    environment.env.get_agent(worker).idx, 0.0
                )
            )
            for worker in worker_ids
        ]
        by_role[role] = {
            "utility": float(np.mean([utilities[worker] for worker in worker_ids])),
            "financial_utility": float(np.mean(financial_utility)),
            "survival_utility": float(np.mean(survival_utility)),
            "coin": float(np.mean([agent.total_endowment("Coin") for agent in agents])),
            "food": float(np.mean([agent.total_endowment("Food") for agent in agents])),
            "wood": float(np.mean([agent.total_endowment("Wood") for agent in agents])),
            "stone": float(np.mean([agent.total_endowment("Stone") for agent in agents])),
            "marked_wealth": float(
                np.mean([environment.market.marked_to_market_wealth(agent) for agent in agents])
            ),
            "book_wealth": float(np.mean(list(book_wealth.values()))),
            "starving_fraction": float(
                np.mean([agent.total_endowment("Food") <= 0 for agent in agents])
            ),
        }
    return by_role


def role_objective(
    environment: MixedPolicyEvaluationEnvironment,
    worker_id: str,
    role: str,
    config: Mapping[str, Any],
) -> float:
    agent = environment.env.get_agent(worker_id)
    starvation = environment.env._cumulative_starvation_penalty.get(agent.idx, 0.0)
    reserve = environment.env._cumulative_food_reserve_penalty.get(agent.idx, 0.0)
    if role == "builder":
        wealth = agent.total_endowment("Coin") + environment.market.agent_book_inventory_value(
            agent
        )
        weight = float(config["evaluation"]["builder_book_wealth_weight"])
    else:
        wealth = agent.total_endowment(
            "Coin"
        ) + environment.market.agent_book_inventory_value(agent)
        weight = float(config["evaluation"]["speculator_book_wealth_weight"])
    return float(weight * wealth - starvation - reserve)


def evaluate_seed(
    config: Mapping[str, Any],
    seed: int,
    policies: Mapping[str, ConvSharedDQNAgent],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, str]]:
    environment = MixedPolicyEvaluationEnvironment(config["environment"], seed=seed)
    observations, masks = environment.reset()
    assignments = assign_roles(
        environment.worker_ids,
        float(config["population"]["builder_fraction"]),
        seed,
    )
    builder_ids = {
        worker for worker, role in assignments.items() if role == "builder"
    }
    environment.market.collected_only_sellers = set(builder_ids)
    environment.market.fee_exempt_agents = set(builder_ids)
    initial_objectives = {
        worker: role_objective(environment, worker, assignments[worker], config)
        for worker in environment.worker_ids
    }
    initial_book_wealth = {
        worker: float(
            environment.env.get_agent(worker).total_endowment("Coin")
            + environment.market.agent_book_inventory_value(
                environment.env.get_agent(worker)
            )
        )
        for worker in environment.worker_ids
    }
    utilities = {worker: 0.0 for worker in environment.worker_ids}
    action_counts = {
        worker: np.zeros(environment.action_dim, dtype=np.int64)
        for worker in environment.worker_ids
    }
    time_rows: list[dict[str, Any]] = []
    done = False
    step = 0
    while not done:
        actions = {}
        for worker in environment.worker_ids:
            role = assignments[worker]
            actions[worker] = policies[role].select_action(
                observations[worker],
                policy_mask(role, masks[worker], environment, worker),
                epsilon=0.0,
            )
            action_counts[worker][actions[worker]] += 1
        observations, masks, _, done, _ = environment.step(actions)
        step += 1
        for worker in environment.worker_ids:
            utilities[worker] = (
                role_objective(environment, worker, assignments[worker], config)
                - initial_objectives[worker]
            )
        for role, values in _role_step_metrics(
            environment, assignments, utilities, initial_book_wealth, config
        ).items():
            time_rows.append({"seed": seed, "step": step, "role": role, **values})

    statistics = environment.worker_statistics()
    episode_rows: list[dict[str, Any]] = []
    for worker in environment.worker_ids:
        role = assignments[worker]
        agent = environment.env.get_agent(worker)
        starvation_steps = statistics[f"worker_{worker}_total_starvation_steps"]
        episode_rows.append(
            {
                "seed": seed,
                "agent": worker,
                "role": role,
                "utility": utilities[worker],
                "survived": float(starvation_steps == 0),
                "starvation_steps": starvation_steps,
                "coin": agent.total_endowment("Coin"),
                "food": agent.total_endowment("Food"),
                "food_collected": statistics[
                    f"worker_{worker}_food_collected"
                ],
                "wood": agent.total_endowment("Wood"),
                "stone": agent.total_endowment("Stone"),
                "marked_wealth": environment.market.marked_to_market_wealth(agent),
                "book_wealth": agent.total_endowment("Coin")
                + environment.market.agent_book_inventory_value(agent),
                "build_actions": int(action_counts[worker][5]),
                "noop_actions": int(action_counts[worker][0]),
                "gather_actions": int(action_counts[worker][1:5].sum()),
                "buy_actions": int(action_counts[worker][6] + action_counts[worker][7]),
                "sell_actions": int(action_counts[worker][8:].sum()),
                "realized_trading_profit": environment.market.realized_profit[worker],
                "transaction_fees": environment.market.total_fees[worker],
                "profitable_cycles": environment.market.profitable_cycles[worker],
                "profit_per_sale": float(
                    environment.market.realized_profit[worker]
                    / max(int(action_counts[worker][8:].sum()), 1)
                ),
                "open_position": float(
                    agent.total_endowment("Wood") + agent.total_endowment("Stone")
                ),
            }
        )
    return episode_rows, time_rows, assignments


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summary = []
    metric_names = (
        "utility",
        "survived",
        "starvation_steps",
        "food_collected",
        "coin",
        "marked_wealth",
        "book_wealth",
        "build_actions",
        "noop_actions",
        "gather_actions",
        "buy_actions",
        "sell_actions",
        "realized_trading_profit",
        "transaction_fees",
        "profitable_cycles",
        "profit_per_sale",
        "open_position",
    )
    for role in (*ROLES, "overall"):
        selected = rows if role == "overall" else [row for row in rows if row["role"] == role]
        if not selected:
            continue
        result: dict[str, Any] = {"role": role, "agent_episodes": len(selected)}
        for metric in metric_names:
            values = np.asarray([row[metric] for row in selected], dtype=np.float64)
            result[f"{metric}_mean"] = float(values.mean())
            result[f"{metric}_std"] = float(values.std())
        summary.append(result)
    return summary


def aggregate_timeseries(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(int(row["step"]), str(row["role"]))].append(row)
    aggregated = []
    for (step, role), selected in sorted(groups.items()):
        aggregated.append(
            {
                "step": step,
                "role": role,
                **{
                    metric: float(np.mean([row[metric] for row in selected]))
                    for metric in (
                        "utility",
                        "financial_utility",
                        "survival_utility",
                        "coin",
                        "food",
                        "wood",
                        "stone",
                        "marked_wealth",
                        "book_wealth",
                        "starving_fraction",
                    )
                },
            }
        )
    return aggregated


def save_comparison_plot(rows: list[dict[str, Any]], path: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    metrics = (
        ("utility", "Utilidade acumulada"),
        ("marked_wealth", "Patrimônio marcado a mercado"),
        ("coin", "Moedas"),
        ("starving_fraction", "Fração em fome"),
    )
    colors = {"builder": "tab:blue", "speculator": "tab:orange"}
    for axis, (metric, title) in zip(axes.flat, metrics):
        for role in ROLES:
            selected = [row for row in rows if row["role"] == role]
            if selected:
                axis.plot(
                    [row["step"] for row in selected],
                    [row[metric] for row in selected],
                    label=role,
                    color=colors[role],
                )
        axis.set_title(title)
        axis.grid(alpha=0.25)
    axes[1, 0].set_xlabel("Step")
    axes[1, 1].set_xlabel("Step")
    axes[0, 0].legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def summarize_by_seed_and_role(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Produz uma linha por seed e papel para comparar variação entre mundos."""
    grouped: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(int(row["seed"]), str(row["role"]))].append(row)
    metrics = (
        "utility",
        "survived",
        "starvation_steps",
        "food_collected",
        "coin",
        "book_wealth",
        "marked_wealth",
        "build_actions",
        "noop_actions",
        "gather_actions",
        "buy_actions",
        "sell_actions",
        "realized_trading_profit",
        "profitable_cycles",
        "profit_per_sale",
        "open_position",
    )
    return [
        {
            "seed": seed,
            "role": role,
            "agent_count": len(selected),
            **{
                f"{metric}_mean": float(
                    np.mean([float(row[metric]) for row in selected])
                )
                for metric in metrics
            },
        }
        for (seed, role), selected in sorted(grouped.items())
    ]


def save_economic_plot(rows: list[dict[str, Any]], path: Path) -> None:
    """Compara economicamente os dois grupos, agregando cada seed."""
    seed_rows = summarize_by_seed_and_role(rows)
    metrics = (
        ("realized_trading_profit_mean", "Lucro realizado"),
        ("profit_per_sale_mean", "Lucro por venda"),
        ("coin_mean", "Moedas finais"),
        ("survived_mean", "Taxa de sobrevivência"),
    )
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    colors = {"builder": "tab:blue", "speculator": "tab:orange"}
    for axis, (metric, title) in zip(axes.flat, metrics):
        for role in ROLES:
            selected = [row for row in seed_rows if row["role"] == role]
            axis.plot(
                [row["seed"] for row in selected],
                [row[metric] for row in selected],
                marker="o",
                linewidth=1.2,
                label=role,
                color=colors[role],
            )
        axis.set_title(title)
        axis.grid(alpha=0.25)
        axis.tick_params(axis="x", rotation=45)
    axes[0, 0].legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def save_role_timeseries_plot(
    rows: list[dict[str, Any]], metric: str, title: str, ylabel: str, path: Path
) -> None:
    figure, axis = plt.subplots(figsize=(10, 5.5))
    colors = {"builder": "tab:blue", "speculator": "tab:orange"}
    for role in ROLES:
        selected = [row for row in rows if row["role"] == role]
        axis.plot(
            [row["step"] for row in selected],
            [row[metric] for row in selected],
            label=role,
            color=colors[role],
            linewidth=2,
        )
    axis.set_title(title)
    axis.set_xlabel("Step")
    axis.set_ylabel(ylabel)
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def save_utility_components_plot(rows: list[dict[str, Any]], path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True)
    colors = {"builder": "tab:blue", "speculator": "tab:orange"}
    for axis, metric, title in (
        (axes[0], "financial_utility", "Componente financeira"),
        (axes[1], "survival_utility", "Componente de sobrevivência"),
    ):
        for role in ROLES:
            selected = [row for row in rows if row["role"] == role]
            axis.plot(
                [row["step"] for row in selected],
                [row[metric] for row in selected],
                color=colors[role],
                label=role,
                linewidth=2,
            )
        axis.set_title(title)
        axis.set_xlabel("Step")
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("Contribuição para a utilidade")
    axes[0].legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def save_group_bar_plot(
    summary_rows: list[dict[str, Any]], metric: str, title: str, ylabel: str, path: Path
) -> None:
    selected = [row for row in summary_rows if row["role"] in ROLES]
    labels = [row["role"] for row in selected]
    means = [float(row[f"{metric}_mean"]) for row in selected]
    stds = [float(row[f"{metric}_std"]) for row in selected]
    figure, axis = plt.subplots(figsize=(7, 5))
    axis.bar(
        labels,
        means,
        yerr=stds,
        capsize=6,
        color=["tab:blue", "tab:orange"],
        alpha=0.85,
    )
    axis.set_title(title)
    axis.set_ylabel(ylabel)
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def save_action_frequency_plot(
    rows: list[dict[str, Any]], episode_length: int, path: Path
) -> None:
    groups = (
        ("noop_actions", "NO-OP"),
        ("gather_actions", "Movimento/coleta"),
        ("build_actions", "Build"),
        ("buy_actions", "Compra"),
        ("sell_actions", "Venda"),
    )
    x = np.arange(len(groups))
    width = 0.36
    figure, axis = plt.subplots(figsize=(10, 5.5))
    for offset, role, color in (
        (-width / 2, "builder", "tab:blue"),
        (width / 2, "speculator", "tab:orange"),
    ):
        selected = [row for row in rows if row["role"] == role]
        frequencies = [
            np.mean([float(row[key]) / episode_length for row in selected])
            for key, _ in groups
        ]
        axis.bar(x + offset, frequencies, width, label=role, color=color)
    axis.set_xticks(x)
    axis.set_xticklabels([label for _, label in groups])
    axis.set_ylabel("Frequência média")
    axis.set_title("Frequência média das ações por grupo")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def save_final_resource_inventory_plot(
    rows: list[dict[str, Any]], path: Path
) -> None:
    """Compara o inventário final médio de recursos entre os dois papéis."""
    resources = (("food", "Comida"), ("wood", "Madeira"), ("stone", "Pedra"))
    positions = np.arange(len(resources))
    width = 0.36
    figure, axis = plt.subplots(figsize=(9, 5.5))
    for offset, role, color in (
        (-width / 2, "builder", "tab:blue"),
        (width / 2, "speculator", "tab:orange"),
    ):
        selected = [row for row in rows if row["role"] == role]
        means = [np.mean([float(row[key]) for row in selected]) for key, _ in resources]
        standard_errors = [
            np.std([float(row[key]) for row in selected], ddof=1)
            / np.sqrt(max(len(selected), 1))
            for key, _ in resources
        ]
        axis.bar(
            positions + offset,
            means,
            width,
            yerr=standard_errors,
            capsize=5,
            label=role,
            color=color,
            alpha=0.88,
        )
    axis.set_xticks(positions)
    axis.set_xticklabels([label for _, label in resources])
    axis.set_ylabel("Quantidade média no inventário final")
    axis.set_title("Recursos finais médios por grupo")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def save_seed_metric_plot(
    rows: list[dict[str, Any]], metric: str, title: str, ylabel: str, path: Path
) -> None:
    seed_rows = summarize_by_seed_and_role(rows)
    figure, axis = plt.subplots(figsize=(12, 5.5))
    colors = {"builder": "tab:blue", "speculator": "tab:orange"}
    for role in ROLES:
        selected = [row for row in seed_rows if row["role"] == role]
        axis.plot(
            [row["seed"] for row in selected],
            [row[metric] for row in selected],
            marker="o",
            markersize=3,
            linewidth=1,
            color=colors[role],
            label=role,
        )
    axis.set_title(title)
    axis.set_xlabel("Seed")
    axis.set_ylabel(ylabel)
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def evaluation_parameter_rows(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    market = next(
        entry["config"]
        for entry in config["environment"]["components"]
        if entry["name"] == "SpeculativeMarket"
    )
    scenario = config["environment"]["scenario_config"]
    return [
        {"parâmetro": "seeds", "valor": len(config["evaluation"]["seeds"])},
        {"parâmetro": "agentes", "valor": config["environment"]["n_agents"]},
        {"parâmetro": "fração builder", "valor": config["population"]["builder_fraction"]},
        {"parâmetro": "fração especulador", "valor": 1 - float(config["population"]["builder_fraction"])},
        {"parâmetro": "malha", "valor": " × ".join(map(str, config["environment"]["world_size"]))},
        {"parâmetro": "steps por episódio", "valor": config["environment"]["episode_length"]},
        {"parâmetro": "moedas iniciais", "valor": scenario["starting_agent_coin"]},
        {"parâmetro": "comida inicial", "valor": scenario["starting_agent_food"]},
        {"parâmetro": "cobertura de comida", "valor": scenario["starting_food_coverage"]},
        {"parâmetro": "cobertura de madeira", "valor": scenario["starting_wood_coverage"]},
        {"parâmetro": "cobertura de pedra", "valor": scenario["starting_stone_coverage"]},
        {"parâmetro": "estoque central por recurso", "valor": market["starting_wood_stock"]},
        {"parâmetro": "preço fundamental", "valor": market["wood_fundamental_price"]},
        {"parâmetro": "intervalo de preço", "valor": f"{market['minimum_price']}–{market['maximum_price']}"},
        {"parâmetro": "volatilidade", "valor": market["volatility"]},
        {"parâmetro": "reversão à média", "valor": market["mean_reversion"]},
        {"parâmetro": "limite de posição", "valor": market["max_position_per_resource"]},
        {"parâmetro": "taxa de transação", "valor": market["transaction_fee_rate"]},
        {"parâmetro": "exploração", "valor": "0 (políticas congeladas)"},
    ]


def save_parameter_table(rows: list[dict[str, Any]], path: Path) -> None:
    figure, axis = plt.subplots(figsize=(9, 8))
    axis.axis("off")
    table = axis.table(
        cellText=[[row["parâmetro"], str(row["valor"])] for row in rows],
        colLabels=["Parâmetro", "Valor"],
        cellLoc="left",
        colLoc="left",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.35)
    axis.set_title("Parâmetros da avaliação final", pad=14, fontweight="bold")
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def save_role_world_snapshot(
    environment: MixedPolicyEvaluationEnvironment,
    assignments: Mapping[str, str],
    path: Path,
    title: str,
) -> Path:
    world = environment.env.world
    height, width = world.maps.size
    canvas = np.zeros((height, width), dtype=np.int8)
    for name, value in (("Wood", 1), ("Stone", 2), ("House", 3), ("Food", 4)):
        if name in world.maps.keys():
            canvas[np.asarray(world.maps.get(name)) > 0] = value
    figure, axis = plt.subplots(figsize=(5.5, 5.5))
    cmap = ListedColormap(["#f5f1e8", "#3a923a", "#7b7f87", "#d99036", "#e85d04"])
    axis.imshow(canvas, cmap=cmap, vmin=0, vmax=4, interpolation="nearest")
    role_colors = {"builder": "#1967d2", "speculator": "#d93025"}
    for agent in world.agents:
        row, column = agent.loc
        role = assignments[str(agent.idx)]
        axis.scatter(
            column,
            row,
            s=120,
            c=role_colors[role],
            edgecolors="white",
            linewidths=1.2,
        )
        axis.text(column, row, str(agent.idx), ha="center", va="center", color="white", fontsize=8)
    legend = [
        Line2D([0], [0], marker="o", color="w", label="Builder", markerfacecolor=role_colors["builder"], markersize=9),
        Line2D([0], [0], marker="o", color="w", label="Especulador", markerfacecolor=role_colors["speculator"], markersize=9),
        Patch(facecolor="#e85d04", label="Comida"),
        Patch(facecolor="#3a923a", label="Madeira"),
        Patch(facecolor="#7b7f87", label="Pedra"),
        Patch(facecolor="#d99036", label="Casa"),
    ]
    axis.legend(handles=legend, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
    axis.set_xlim(-0.5, width - 0.5)
    axis.set_ylim(height - 0.5, -0.5)
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_title(title)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return path


def save_best_seed_timeline(
    config: Mapping[str, Any],
    seed: int,
    policies: Mapping[str, ConvSharedDQNAgent],
    output_dir: Path,
) -> Path:
    environment = MixedPolicyEvaluationEnvironment(config["environment"], seed=seed)
    observations, masks = environment.reset()
    assignments = assign_roles(
        environment.worker_ids, float(config["population"]["builder_fraction"]), seed
    )
    builders = {worker for worker, role in assignments.items() if role == "builder"}
    environment.market.collected_only_sellers = set(builders)
    environment.market.fee_exempt_agents = set(builders)
    targets = {0, environment.episode_length // 3, 2 * environment.episode_length // 3, environment.episode_length}
    frames: list[Path] = []
    frame_dir = output_dir / "best_seed_frames"
    frames.append(save_role_world_snapshot(environment, assignments, frame_dir / "step_000.png", f"Seed {seed} — step 0"))
    done = False
    step = 0
    while not done:
        actions = {
            worker: policies[assignments[worker]].select_action(
                observations[worker],
                policy_mask(assignments[worker], masks[worker], environment, worker),
                epsilon=0.0,
            )
            for worker in environment.worker_ids
        }
        observations, masks, _, done, _ = environment.step(actions)
        step += 1
        if step in targets:
            frames.append(
                save_role_world_snapshot(
                    environment,
                    assignments,
                    frame_dir / f"step_{step:03d}.png",
                    f"Seed {seed} — step {step}",
                )
            )
    figure, axes = plt.subplots(1, len(frames), figsize=(5 * len(frames), 5))
    for axis, frame in zip(np.atleast_1d(axes), frames):
        axis.imshow(plt.imread(frame))
        axis.axis("off")
    figure.suptitle(f"Evolução da seed de maior utilidade média ({seed})", fontweight="bold")
    figure.tight_layout()
    path = output_dir / "best_utility_seed_timeline.png"
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return path


def save_best_seed_agent_trajectories(
    config: Mapping[str, Any],
    seed: int,
    policies: Mapping[str, ConvSharedDQNAgent],
    selected_agents: Mapping[str, str],
    output_dir: Path,
) -> tuple[Path, Path, Path]:
    """Desenha trajetórias e frequências detalhadas dos agentes selecionados."""
    environment = MixedPolicyEvaluationEnvironment(config["environment"], seed=seed)
    observations, masks = environment.reset()
    assignments = assign_roles(
        environment.worker_ids, float(config["population"]["builder_fraction"]), seed
    )
    builders = {worker for worker, role in assignments.items() if role == "builder"}
    environment.market.collected_only_sellers = set(builders)
    environment.market.fee_exempt_agents = set(builders)
    world = environment.env.world
    height, width = world.maps.size
    initial_canvas = np.zeros((height, width), dtype=np.int8)
    for name, value in (("Wood", 1), ("Stone", 2), ("House", 3), ("Food", 4)):
        if name in world.maps.keys():
            initial_canvas[np.asarray(world.maps.get(name)) > 0] = value
    trajectories = {
        role: [tuple(int(value) for value in environment.env.get_agent(worker).loc)]
        for role, worker in selected_agents.items()
    }
    action_counts = {
        role: np.zeros(environment.action_dim, dtype=np.int64) for role in ROLES
    }
    done = False
    while not done:
        actions = {
            worker: policies[assignments[worker]].select_action(
                observations[worker],
                policy_mask(assignments[worker], masks[worker], environment, worker),
                epsilon=0.0,
            )
            for worker in environment.worker_ids
        }
        for role, worker in selected_agents.items():
            action_counts[role][actions[worker]] += 1
        observations, masks, _, done, _ = environment.step(actions)
        for role, worker in selected_agents.items():
            trajectories[role].append(
                tuple(int(value) for value in environment.env.get_agent(worker).loc)
            )

    build_component = environment.env.get_component("ConfigurableBuild")
    built_houses: dict[str, list[tuple[int, int]]] = {role: [] for role in ROLES}
    for step_builds in build_component.builds:
        for build_event in step_builds:
            builder = str(build_event["builder"])
            for role, worker in selected_agents.items():
                if builder == worker:
                    built_houses[role].append(
                        tuple(int(value) for value in build_event["loc"])
                    )

    cmap = ListedColormap(["#f5f1e8", "#3a923a", "#7b7f87", "#d99036", "#e85d04"])
    colors = {"builder": "#1967d2", "speculator": "#d93025"}
    figure, axes = plt.subplots(1, 2, figsize=(13, 6))
    for axis, role in zip(axes, ROLES):
        worker = selected_agents[role]
        path_points = np.asarray(trajectories[role], dtype=np.int32)
        axis.imshow(initial_canvas, cmap=cmap, vmin=0, vmax=4, interpolation="nearest")
        axis.plot(
            path_points[:, 1],
            path_points[:, 0],
            color=colors[role],
            linewidth=1.8,
            alpha=0.75,
            label="Trajetória",
        )
        axis.scatter(
            path_points[0, 1],
            path_points[0, 0],
            s=120,
            marker="o",
            facecolor="white",
            edgecolor=colors[role],
            linewidth=2.5,
            zorder=4,
            label="Início",
        )
        axis.scatter(
            path_points[-1, 1],
            path_points[-1, 0],
            s=170,
            marker="*",
            facecolor=colors[role],
            edgecolor="black",
            linewidth=1,
            zorder=5,
            label="Fim",
        )
        if built_houses[role]:
            house_points = np.asarray(built_houses[role], dtype=np.int32)
            axis.scatter(
                house_points[:, 1],
                house_points[:, 0],
                s=65,
                marker="s",
                facecolor="#ffd54f",
                edgecolor=colors[role],
                linewidth=1.5,
                zorder=3,
                label=f"Casas construídas ({len(house_points)})",
            )
        axis.set_xlim(-0.5, width - 0.5)
        axis.set_ylim(height - 0.5, -0.5)
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_title(f"{role.capitalize()} — agente {worker}")
        axis.legend(loc="upper left", fontsize=8)
    resource_legend = [
        Patch(facecolor="#e85d04", label="Comida inicial"),
        Patch(facecolor="#3a923a", label="Madeira inicial"),
        Patch(facecolor="#7b7f87", label="Pedra inicial"),
        Patch(facecolor="#d99036", label="Casa inicial (mapa congelado)"),
        Line2D(
            [0],
            [0],
            marker="s",
            color="w",
            label="Casa do agente ao final",
            markerfacecolor="#ffd54f",
            markeredgecolor="#1967d2",
            markersize=8,
        ),
    ]
    figure.legend(handles=resource_legend, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.01))
    figure.suptitle(
        f"Trajetórias na seed de maior utilidade média ({seed})",
        fontweight="bold",
    )
    figure.tight_layout(rect=(0, 0.05, 1, 0.95))
    path = output_dir / "best_utility_seed_agent_trajectories.png"
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)

    action_labels = (
        "NO-OP",
        "Mover norte",
        "Mover sul",
        "Mover oeste",
        "Mover leste",
        "Build",
        "BuyWood",
        "BuyStone",
        "SellWood",
        "SellStone",
    )
    action_rows: list[dict[str, Any]] = []
    for role in ROLES:
        total = max(int(action_counts[role].sum()), 1)
        for action_index, action_label in enumerate(action_labels):
            count = int(action_counts[role][action_index])
            action_rows.append(
                {
                    "seed": seed,
                    "role": role,
                    "agent": selected_agents[role],
                    "action_index": action_index,
                    "action": action_label,
                    "count": count,
                    "frequency": count / total,
                }
            )
    action_csv_path = output_dir / "best_utility_seed_agent_action_frequency.csv"
    _write_csv(action_csv_path, action_rows)

    positions = np.arange(len(action_labels))
    width_bar = 0.38
    action_figure, action_axis = plt.subplots(figsize=(12, 5.5))
    for offset, role in enumerate(ROLES):
        frequencies = action_counts[role] / max(int(action_counts[role].sum()), 1)
        action_axis.bar(
            positions + (offset - 0.5) * width_bar,
            frequencies,
            width_bar,
            color=colors[role],
            label=f"{role} — agente {selected_agents[role]}",
        )
    action_axis.set_xticks(positions)
    action_axis.set_xticklabels(action_labels, rotation=35, ha="right")
    action_axis.set_ylabel("Frequência no episódio")
    action_axis.set_title(
        f"Ações dos agentes destacados na melhor seed ({seed})",
        fontweight="bold",
    )
    action_axis.grid(axis="y", alpha=0.25)
    action_axis.legend()
    action_figure.tight_layout()
    action_plot_path = output_dir / "best_utility_seed_agent_action_frequency.png"
    action_figure.savefig(action_plot_path, dpi=160, bbox_inches="tight")
    plt.close(action_figure)
    return path, action_plot_path, action_csv_path


def run_evaluation(config: Mapping[str, Any], config_path: Path | None = None) -> Path:
    total_agents = int(config["environment"]["n_agents"])
    builder_fraction = float(config["population"]["builder_fraction"])
    seeds = [int(seed) for seed in config["evaluation"]["seeds"]]
    if total_agents < 2 or not seeds:
        raise ValueError("São necessários pelo menos dois agentes e uma seed.")
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = config["experiment"].get("run_name") or (
        f"{config['experiment']['run_prefix']}-{timestamp}"
    )
    output_dir = Path(config["experiment"]["artifact_dir"]) / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    tracker = MLflowTracker(
        database_path=Path(config["experiment"]["tracking_database"]),
        artifact_dir=Path(config["experiment"]["mlflow_artifact_dir"]),
        experiment_name=str(config["experiment"]["name"]),
        run_name=run_name,
    )
    try:
        tracker.log_config(config)
        if config_path:
            tracker.log_artifact(config_path, "configuration")
        probe = MixedPolicyEvaluationEnvironment(config["environment"], seed=seeds[0])
        probe.reset()
        policies = load_policies(config, probe)
        all_episode_rows: list[dict[str, Any]] = []
        all_time_rows: list[dict[str, Any]] = []
        first_assignments: dict[str, str] | None = None
        for index, seed in enumerate(seeds):
            logger.info(
                "Avaliando seed %d/%d (%d)", index + 1, len(seeds), seed
            )
            episode_rows, time_rows, assignments = evaluate_seed(config, seed, policies)
            first_assignments = first_assignments or assignments
            all_episode_rows.extend(episode_rows)
            all_time_rows.extend(time_rows)
            seed_summary = summarize(episode_rows)
            tracker.log_metrics(
                {
                    f"seed_{row['role']}_{metric}": value
                    for row in seed_summary
                    for metric, value in row.items()
                    if metric.endswith("_mean")
                },
                step=index,
            )
            logger.info(
                "Seed %d/%d concluída", index + 1, len(seeds)
            )

        role_counts = {
            role: sum(value == role for value in first_assignments.values())
            for role in ROLES
        }
        composition = {
            "population_total_agents": total_agents,
            "population_builder_count": role_counts["builder"],
            "population_speculator_count": role_counts["speculator"],
            "population_builder_fraction_configured": builder_fraction,
            "population_builder_fraction_effective": role_counts["builder"] / total_agents,
            "population_speculator_fraction_effective": role_counts["speculator"] / total_agents,
            "evaluation_seed_count": len(seeds),
        }
        tracker.log_metrics(composition, step=0)
        tracker.set_tags(
            {
                "mode": "frozen_mixed_policy_evaluation",
                "total_agents": total_agents,
                "builder_fraction": composition["population_builder_fraction_effective"],
                "speculator_fraction": composition[
                    "population_speculator_fraction_effective"
                ],
            }
        )
        summary_rows = summarize(all_episode_rows)
        for row in summary_rows:
            tracker.log_metrics(
                {
                    f"final_{row['role']}_{key}": value
                    for key, value in row.items()
                    if key.endswith("_mean")
                },
                step=len(seeds),
            )
        aggregated = aggregate_timeseries(all_time_rows)
        for row in aggregated:
            tracker.log_metrics(
                {
                    f"timeseries_{row['role']}_{key}": value
                    for key, value in row.items()
                    if key not in {"step", "role"}
                },
                step=int(row["step"]),
            )

        episode_path = output_dir / "agent_seed_metrics.csv"
        timeseries_path = output_dir / "mean_timeseries_by_role.csv"
        summary_path = output_dir / "summary_by_role.csv"
        seed_role_path = output_dir / "summary_by_seed_and_role.csv"
        plot_path = output_dir / "policy_comparison.png"
        economic_plot_path = output_dir / "economic_comparison_by_seed.png"
        utility_plot_path = output_dir / "mean_utility_by_group.png"
        coin_plot_path = output_dir / "mean_coin_by_group.png"
        utility_components_path = output_dir / "utility_components_by_group.png"
        food_plot_path = output_dir / "mean_food_collected_by_group.png"
        action_plot_path = output_dir / "mean_action_frequency_by_group.png"
        final_resources_plot_path = output_dir / "final_resource_inventory_by_group.png"
        starvation_plot_path = output_dir / "mean_starvation_by_seed.png"
        survival_plot_path = output_dir / "survival_rate_by_seed.png"
        parameter_path = output_dir / "evaluation_parameters.csv"
        parameter_table_path = output_dir / "evaluation_parameters.png"
        composition_path = output_dir / "population_composition.csv"
        _write_csv(episode_path, all_episode_rows)
        _write_csv(timeseries_path, aggregated)
        _write_csv(summary_path, summary_rows)
        _write_csv(seed_role_path, summarize_by_seed_and_role(all_episode_rows))
        _write_csv(composition_path, [composition])
        parameter_rows = evaluation_parameter_rows(config)
        _write_csv(parameter_path, parameter_rows)
        save_comparison_plot(aggregated, plot_path)
        save_economic_plot(all_episode_rows, economic_plot_path)
        save_role_timeseries_plot(
            aggregated,
            "utility",
            "Utilidade média acumulada por grupo",
            "Utilidade média",
            utility_plot_path,
        )
        save_role_timeseries_plot(
            aggregated,
            "coin",
            "Quantidade média de moedas por grupo",
            "Moedas médias",
            coin_plot_path,
        )
        save_utility_components_plot(aggregated, utility_components_path)
        save_group_bar_plot(
            summary_rows,
            "food_collected",
            "Alimento coletado por grupo",
            "Unidades por agente-episódio",
            food_plot_path,
        )
        save_action_frequency_plot(
            all_episode_rows,
            int(config["environment"]["episode_length"]),
            action_plot_path,
        )
        save_final_resource_inventory_plot(all_episode_rows, final_resources_plot_path)
        save_seed_metric_plot(
            all_episode_rows,
            "starvation_steps_mean",
            "Fome média por seed",
            "Steps médios em fome",
            starvation_plot_path,
        )
        save_seed_metric_plot(
            all_episode_rows,
            "survived_mean",
            "Taxa de sobrevivência por seed",
            "Proporção sem fome",
            survival_plot_path,
        )
        save_parameter_table(parameter_rows, parameter_table_path)
        utility_by_seed = defaultdict(list)
        for row in all_episode_rows:
            utility_by_seed[int(row["seed"])].append(float(row["utility"]))
        best_seed = max(utility_by_seed, key=lambda seed: np.mean(utility_by_seed[seed]))
        best_seed_timeline_path = save_best_seed_timeline(
            config, best_seed, policies, output_dir
        )
        best_seed_rows = [
            row for row in all_episode_rows if int(row["seed"]) == best_seed
        ]
        selected_agents = {
            role: str(
                max(
                    (row for row in best_seed_rows if row["role"] == role),
                    key=lambda row: float(row["utility"]),
                )["agent"]
            )
            for role in ROLES
        }
        (
            best_seed_trajectories_path,
            best_seed_agent_actions_path,
            best_seed_agent_actions_csv_path,
        ) = save_best_seed_agent_trajectories(
            config, best_seed, policies, selected_agents, output_dir
        )
        for path in (
            episode_path,
            timeseries_path,
            summary_path,
            seed_role_path,
            plot_path,
            economic_plot_path,
            utility_plot_path,
            coin_plot_path,
            utility_components_path,
            food_plot_path,
            action_plot_path,
            final_resources_plot_path,
            starvation_plot_path,
            survival_plot_path,
            parameter_path,
            parameter_table_path,
            best_seed_timeline_path,
            best_seed_trajectories_path,
            best_seed_agent_actions_path,
            best_seed_agent_actions_csv_path,
            composition_path,
        ):
            tracker.log_artifact(path, "evaluation")
        for role in ROLES:
            tracker.log_artifact(_required_checkpoint(config, role), "checkpoints")
        tracker.close("FINISHED")
        return output_dir
    except Exception:
        tracker.close("FAILED")
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="Avalia população DQN mista congelada.")
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("config.yaml")
    )
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    configure_logging(args.log_level)
    output = run_evaluation(load_config(args.config), args.config)
    print(output)


if __name__ == "__main__":
    main()

