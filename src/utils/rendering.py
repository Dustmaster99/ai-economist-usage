"""Renderização reutilizável de mundos do AI Economist."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402


def save_world_snapshot(env: object, path: Path, title: Optional[str] = None) -> Path:
    """Salva uma visão consistente de recursos, casas e trabalhadores."""
    world = env.world
    height, width = world.maps.size
    canvas = np.zeros((height, width), dtype=np.int8)
    if "Wood" in world.maps.keys():
        canvas[np.asarray(world.maps.get("Wood")) > 0] = 1
    if "Stone" in world.maps.keys():
        canvas[np.asarray(world.maps.get("Stone")) > 0] = 2
    if "House" in world.maps.keys():
        canvas[np.asarray(world.maps.get("House")) > 0] = 3
    if "Food" in world.maps.keys():
        canvas[np.asarray(world.maps.get("Food")) > 0] = 4

    figure, axis = plt.subplots(figsize=(6, 6))
    cmap = ListedColormap(["#f5f1e8", "#3a923a", "#7b7f87", "#d99036", "#e85d04"])
    axis.imshow(canvas, cmap=cmap, vmin=0, vmax=4, interpolation="nearest")
    colors = ["#1967d2", "#d93025", "#9334e6", "#00897b"]
    for index, agent in enumerate(world.agents):
        row, column = agent.loc
        axis.scatter(column, row, s=150, c=colors[index % len(colors)], edgecolors="white")
        axis.text(column, row, str(agent.idx), ha="center", va="center", color="white")
    axis.set_xlim(-0.5, width - 0.5)
    axis.set_ylim(height - 0.5, -0.5)
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_title(title or f"Mundo no passo {world.timestep}")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(figure)
    return path


def save_contact_sheet(image_paths: Iterable[Path], output_path: Path, title: str) -> Path:
    """Combina quadros de um episódio em uma sequência horizontal."""
    paths = list(image_paths)
    figure, axes = plt.subplots(1, len(paths), figsize=(4 * len(paths), 4))
    axes = np.atleast_1d(axes)
    for axis, path in zip(axes, paths):
        axis.imshow(plt.imread(path))
        axis.set_title(path.stem.split("_")[-1])
        axis.axis("off")
    figure.suptitle(title)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=130, bbox_inches="tight")
    plt.close(figure)
    return output_path
