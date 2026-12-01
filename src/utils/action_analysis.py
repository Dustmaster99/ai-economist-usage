"""Análise e visualização dos grupos de ação do ambiente."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Mapping, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ACTION_GROUPS = ("NoOp", "Build", "Trade", "Gather")
MARKET_ACTION_GROUPS = (
    "BuyFood",
    "SellFood",
    "BuyWood",
    "SellWood",
    "BuyStone",
    "SellStone",
    "OtherMarket",
)


def action_group(environment: object, worker_id: str, action: int) -> Optional[str]:
    """Converte uma ação global em um dos quatro grupos acompanhados."""
    if action == 0:
        return "NoOp"
    action_name = environment.env.get_agent(worker_id).single_action_map[action][0]
    if action_name.startswith(("Build", "ConfigurableBuild")):
        return "Build"
    if action_name.startswith(
        (
            "ContinuousDoubleAuction",
            "FixedPriceMarket",
            "VariableBuilderMarket",
            "SpeculativeMarket",
        )
    ):
        return "Trade"
    if action_name.startswith("Gather"):
        return "Gather"
    raise ValueError(f"Grupo desconhecido para a ação {action}: {action_name}")


def action_groups_for_worker(environment: object, worker_id: str) -> np.ndarray:
    """Retorna o grupo de cada índice para exploração balanceada."""
    return np.asarray(
        [action_group(environment, worker_id, action) for action in range(environment.action_dim)]
    )


def market_action_group(environment: object, worker_id: str, action: int) -> Optional[str]:
    """Detalha somente ações de mercado em compra/venda de comida e demais ordens."""
    if action == 0:
        return None
    action_name = environment.env.get_agent(worker_id).single_action_map[action][0]
    if action_name == "ContinuousDoubleAuction.Buy_Food":
        return "BuyFood"
    if action_name == "ContinuousDoubleAuction.Sell_Food":
        return "SellFood"
    if action_name.startswith("ContinuousDoubleAuction"):
        return "OtherMarket"
    if action_name == "FixedPriceMarket":
        market_action = environment.env.get_agent(worker_id).single_action_map[action][1]
        return {
            1: "BuyWood",
            2: "SellWood",
            3: "BuyStone",
            4: "SellStone",
        }[market_action]
    if action_name == "VariableBuilderMarket":
        market_action = environment.env.get_agent(worker_id).single_action_map[action][1]
        return {
            1: "BuyWood",
            2: "BuyStone",
            3: "SellWood",
            4: "SellStone",
        }[market_action]
    if action_name == "SpeculativeMarket":
        market_action = environment.env.get_agent(worker_id).single_action_map[action][1]
        return {
            1: "BuyWood",
            2: "BuyStone",
            3: "SellWood",
            4: "SellStone",
        }[market_action]
    return None


def add_action_metrics(
    metrics: dict[str, float],
    group_counts: Mapping[str, np.ndarray],
    market_counts: Mapping[str, np.ndarray],
) -> None:
    """Inclui contagens e frequências por agente nas métricas do episódio."""
    for worker_id, counts in group_counts.items():
        total_actions = float(np.sum(counts))
        for index, group in enumerate(ACTION_GROUPS):
            prefix = f"actions_worker_{worker_id}_{group.lower()}"
            metrics[f"{prefix}_count"] = float(counts[index])
            metrics[f"{prefix}_frequency"] = (
                float(counts[index] / total_actions) if total_actions else 0.0
            )
        for index, group in enumerate(MARKET_ACTION_GROUPS):
            prefix = f"actions_worker_{worker_id}_{group.lower()}"
            metrics[f"{prefix}_count"] = float(market_counts[worker_id][index])
            metrics[f"{prefix}_frequency"] = (
                float(market_counts[worker_id][index] / total_actions)
                if total_actions
                else 0.0
            )


def save_action_group_csv(
    history: Mapping[str, Sequence[np.ndarray]],
    output_path: Path,
    market_history: Optional[Mapping[str, Sequence[np.ndarray]]] = None,
) -> Path:
    """Salva contagens e frequências dos grupos por agente e episódio."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["episode", "agent", "total_actions"]
    for group in ACTION_GROUPS:
        fieldnames.extend((f"{group.lower()}_count", f"{group.lower()}_frequency"))
    for group in MARKET_ACTION_GROUPS:
        fieldnames.extend((f"{group.lower()}_count", f"{group.lower()}_frequency"))

    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for worker_id, episodes in history.items():
            for episode, counts in enumerate(episodes):
                total = float(np.sum(counts))
                row = {
                    "episode": episode,
                    "agent": worker_id,
                    "total_actions": int(total),
                }
                for index, group in enumerate(ACTION_GROUPS):
                    row[f"{group.lower()}_count"] = int(counts[index])
                    row[f"{group.lower()}_frequency"] = (
                        float(counts[index] / total) if total else 0.0
                    )
                detailed = (
                    market_history[worker_id][episode]
                    if market_history is not None
                    else np.zeros(len(MARKET_ACTION_GROUPS), dtype=np.int64)
                )
                for index, group in enumerate(MARKET_ACTION_GROUPS):
                    row[f"{group.lower()}_count"] = int(detailed[index])
                    row[f"{group.lower()}_frequency"] = (
                        float(detailed[index] / total) if total else 0.0
                    )
                writer.writerow(row)
    return output_path


def save_action_group_heatmap(
    history: Mapping[str, Sequence[np.ndarray]], output_path: Path
) -> Path:
    """Gera um heatmap por agente com episódios no eixo horizontal."""
    worker_ids = list(history)
    figure, axes = plt.subplots(
        len(worker_ids),
        1,
        figsize=(14, 3.5 * len(worker_ids)),
        squeeze=False,
        sharex=True,
    )
    image = None
    for row, worker_id in enumerate(worker_ids):
        counts = np.asarray(history[worker_id], dtype=np.float32).T
        totals = counts.sum(axis=0, keepdims=True)
        frequencies = np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0)
        axis = axes[row, 0]
        image = axis.imshow(
            frequencies,
            aspect="auto",
            interpolation="nearest",
            vmin=0,
            vmax=1,
            cmap="viridis",
        )
        axis.set_yticks(range(len(ACTION_GROUPS)))
        axis.set_yticklabels(ACTION_GROUPS)
        axis.set_ylabel(f"Agente {worker_id}")
    axes[-1, 0].set_xlabel("Episódio")
    figure.suptitle("Frequência das ações executadas por grupo")
    if image is not None:
        figure.colorbar(image, ax=axes[:, 0].tolist(), label="Frequência", pad=0.02)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return output_path
