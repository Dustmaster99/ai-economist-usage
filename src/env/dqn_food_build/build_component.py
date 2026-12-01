"""Componente Build com custos de recursos configuráveis."""

from ai_economist.foundation.base.base_component import component_registry
from ai_economist.foundation.components.build import Build


class ConfigurableBuild(Build):
    """Constrói uma casa consumindo quantidades configuráveis de madeira e pedra."""

    name = "ConfigurableBuild"

    def __init__(self, *args, wood_cost=1, stone_cost=1, **kwargs):
        super().__init__(*args, **kwargs)
        self.resource_cost = {
            "Wood": float(wood_cost),
            "Stone": float(stone_cost),
        }
        if self.resource_cost["Wood"] <= 0 or self.resource_cost["Stone"] <= 0:
            raise ValueError("wood_cost e stone_cost devem ser maiores que zero.")


if not component_registry.has(ConfigurableBuild.name):
    component_registry.add(ConfigurableBuild)


def ensure_configurable_build_registered() -> None:
    if not component_registry.has(ConfigurableBuild.name):
        raise RuntimeError("ConfigurableBuild não foi registrado.")
