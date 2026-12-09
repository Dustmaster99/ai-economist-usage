"""Implementação retrocompatível de Gather com filtro opcional de recursos."""

from __future__ import annotations

from typing import Any, Optional, Sequence

from ai_economist.foundation.base.base_component import component_registry
from ai_economist.foundation.components.move import Gather
from numpy.random import rand


class ConfigurableGather(Gather):
    """Mantém nome, ações e máscaras de Gather, filtrando somente a coleta."""

    name = "Gather"

    def __init__(
        self,
        *args: Any,
        collectible_resources: Optional[Sequence[str]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.collectible_resources = (
            None
            if collectible_resources is None
            else frozenset(str(value) for value in collectible_resources)
        )
        if self.collectible_resources == frozenset():
            raise ValueError("collectible_resources deve conter pelo menos um recurso.")

    def component_step(self) -> None:
        world = self.world
        gathers = []
        for agent in world.get_random_order_agents():
            if self.name not in agent.action:
                return
            action = agent.get_component_action(self.name)
            row, column = (int(value) for value in agent.loc)

            if action == 0:
                new_row, new_column = row, column
            elif action <= 4:
                if action == 1:
                    new_row, new_column = row, column - 1
                elif action == 2:
                    new_row, new_column = row, column + 1
                elif action == 3:
                    new_row, new_column = row - 1, column
                else:
                    new_row, new_column = row + 1, column
                new_row, new_column = world.set_agent_loc(
                    agent, new_row, new_column
                )
                if (new_row != row) or (new_column != column):
                    agent.state["endogenous"]["Labor"] += self.move_labor
            else:
                raise ValueError(f"Ação de movimento desconhecida: {action}")

            for resource, health in world.location_resources(
                new_row, new_column
            ).items():
                if (
                    self.collectible_resources is not None
                    and resource not in self.collectible_resources
                ) or health < 1:
                    continue
                gathered = 1 + (rand() < agent.state["bonus_gather_prob"])
                agent.state["inventory"][resource] += gathered
                world.consume_resource(resource, new_row, new_column)
                agent.state["endogenous"]["Labor"] += self.collect_labor
                gathers.append(
                    {
                        "agent": agent.idx,
                        "resource": resource,
                        "n": gathered,
                        "loc": [new_row, new_column],
                    }
                )

        self.gathers.append(gathers)


component_registry.add(ConfigurableGather)


def ensure_configurable_gather_registered() -> None:
    if component_registry.get("Gather") is not ConfigurableGather:
        component_registry.add(ConfigurableGather)
