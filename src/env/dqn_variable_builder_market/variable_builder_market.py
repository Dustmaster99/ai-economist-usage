"""Mercado de compra com preços variáveis e contabilidade por custo histórico."""

from __future__ import annotations

from typing import Any

import numpy as np
from ai_economist.foundation.base.base_component import BaseComponent, component_registry


class VariableBuilderMarket(BaseComponent):
    """Vende insumos apenas para completar uma casa; não oferece ações de revenda."""

    name = "VariableBuilderMarket"
    component_type = "Trade"
    required_entities = ["Wood", "Stone", "Coin", "Food"]
    agent_subclasses = ["BasicMobileAgent"]

    BUY_WOOD = 1
    BUY_STONE = 2
    SELL_WOOD = 3
    SELL_STONE = 4

    def __init__(
        self,
        *args: Any,
        wood_fundamental_price: float = 1,
        stone_fundamental_price: float = 1,
        minimum_price: float = 0.5,
        maximum_price: float = 2,
        mean_reversion: float = 0.08,
        volatility: float = 0.05,
        quantity_per_action: float = 1,
        starting_wood_stock: float = 100,
        starting_stone_stock: float = 100,
        wood_build_cost: float = 2,
        stone_build_cost: float = 2,
        build_payment: float = 10,
        minimum_food_for_trade: float = 5,
        stock_observation_scale: float = 100,
        collected_resource_valuation: str = "fundamental_price",
        block_unprofitable_purchases: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.fundamental_prices = {
            "Wood": float(wood_fundamental_price),
            "Stone": float(stone_fundamental_price),
        }
        self.minimum_price = float(minimum_price)
        self.maximum_price = float(maximum_price)
        self.mean_reversion = float(mean_reversion)
        self.volatility = float(volatility)
        self.quantity = float(quantity_per_action)
        self.starting_stock = {
            "Wood": float(starting_wood_stock),
            "Stone": float(starting_stone_stock),
        }
        self.build_costs = {
            "Wood": float(wood_build_cost),
            "Stone": float(stone_build_cost),
        }
        self.build_payment = float(build_payment)
        self.minimum_food_for_trade = float(minimum_food_for_trade)
        self.stock_observation_scale = float(stock_observation_scale)
        self.collected_resource_valuation = str(collected_resource_valuation)
        self.block_unprofitable_purchases = bool(block_unprofitable_purchases)

        if self.collected_resource_valuation not in {"zero", "fundamental_price"}:
            raise ValueError(
                "collected_resource_valuation deve ser 'zero' ou 'fundamental_price'."
            )
        if any(value <= 0 for value in self.fundamental_prices.values()):
            raise ValueError("Preços fundamentais devem ser positivos.")
        if not 0 < self.minimum_price <= self.maximum_price:
            raise ValueError("Os limites de preço são inválidos.")
        if not 0 <= self.mean_reversion <= 1 or self.volatility < 0:
            raise ValueError("mean_reversion ou volatility inválido.")
        if self.quantity <= 0 or any(value <= 0 for value in self.build_costs.values()):
            raise ValueError("Quantidades e custos de construção devem ser positivos.")

        self.prices: dict[str, float] = {}
        self.stock: dict[str, float] = {}
        self.ledger: dict[str, dict[str, dict[str, float]]] = {}
        self.trades: list[list[dict[str, Any]]] = []
        self.price_history: list[dict[str, float]] = []
        self.build_accounting: list[list[dict[str, float]]] = []

    def get_n_actions(self, agent_cls_name: str) -> int | None:
        return 4 if agent_cls_name == "BasicMobileAgent" else None

    def get_additional_state_fields(self, agent_cls_name: str) -> dict[str, Any]:
        return {}

    def _collected_unit_value(self, resource: str) -> float:
        if self.collected_resource_valuation == "zero":
            return 0.0
        return self.fundamental_prices[resource]

    def _resource_ledger(self, agent: Any, resource: str) -> dict[str, float]:
        return self.ledger[str(agent.idx)][resource]

    def _consume_inventory(self, agent: Any, resource: str, quantity: float) -> float:
        entry = self._resource_ledger(agent, resource)
        remaining = float(quantity)
        cost = 0.0
        for pool_name in ("purchased", "collected"):
            pool_qty = entry[f"{pool_name}_qty"]
            take = min(pool_qty, remaining)
            if take > 0:
                pool_value = entry[f"{pool_name}_value"]
                unit_cost = pool_value / pool_qty if pool_qty > 0 else 0.0
                cost += take * unit_cost
                entry[f"{pool_name}_qty"] -= take
                entry[f"{pool_name}_value"] -= take * unit_cost
                remaining -= take
        return cost

    def _reconcile_inventory(self) -> list[dict[str, float]]:
        builds: list[dict[str, float]] = []
        for agent in self.world.agents:
            consumed_cost = 0.0
            consumed_units = 0.0
            for resource in ("Wood", "Stone"):
                entry = self._resource_ledger(agent, resource)
                current = float(agent.state["inventory"][resource])
                delta = current - entry["tracked_inventory"]
                if delta > 1e-9:
                    value = delta * self._collected_unit_value(resource)
                    entry["collected_qty"] += delta
                    entry["collected_value"] += value
                elif delta < -1e-9:
                    consumed = -delta
                    consumed_cost += self._consume_inventory(agent, resource, consumed)
                    consumed_units += consumed
                entry["tracked_inventory"] = current
            if consumed_units > 0:
                builds.append(
                    {
                        "agent": str(agent.idx),
                        "input_cost": consumed_cost,
                        "margin": self.build_payment - consumed_cost,
                    }
                )
        return builds

    def _update_prices(self) -> None:
        for resource, fundamental in self.fundamental_prices.items():
            current = self.prices[resource]
            shock = float(np.random.normal(0.0, self.volatility))
            updated = current + self.mean_reversion * (fundamental - current) + shock
            self.prices[resource] = float(
                np.clip(updated, self.minimum_price, self.maximum_price)
            )

    def food_is_safe(self, agent: Any) -> bool:
        return float(agent.state["inventory"]["Food"]) >= self.minimum_food_for_trade

    def missing_units(self, agent: Any, resource: str) -> float:
        inventory = float(agent.state["inventory"][resource])
        return max(0.0, self.build_costs[resource] - inventory)

    def _inventory_cost_for_units(
        self, agent: Any, resource: str, requested: float
    ) -> float:
        """Avalia somente as unidades que entrariam na próxima construção."""
        entry = self._resource_ledger(agent, resource)
        remaining = float(requested)
        cost = 0.0
        for pool_name in ("purchased", "collected"):
            pool_qty = entry[f"{pool_name}_qty"]
            take = min(pool_qty, remaining)
            if take > 0:
                pool_value = entry[f"{pool_name}_value"]
                cost += take * (pool_value / pool_qty if pool_qty > 0 else 0.0)
                remaining -= take
        return cost

    def projected_build_input_cost(self, agent: Any) -> float:
        total = 0.0
        for resource in ("Wood", "Stone"):
            available = min(
                float(agent.state["inventory"][resource]),
                self.build_costs[resource],
            )
            total += self._inventory_cost_for_units(agent, resource, available)
            total += self.missing_units(agent, resource) * self.prices[resource]
        return total

    def projected_build_margin(self, agent: Any) -> float:
        return self.build_payment - self.projected_build_input_cost(agent)

    def can_buy(self, agent: Any, resource: str) -> bool:
        price = self.prices[resource]
        profitable = self.projected_build_margin(agent) > 0
        return bool(
            self.food_is_safe(agent)
            and self.missing_units(agent, resource) >= self.quantity
            and self.stock[resource] >= self.quantity
            and float(agent.state["inventory"]["Coin"]) >= price * self.quantity
            and (profitable or not self.block_unprofitable_purchases)
        )

    def can_sell(self, agent: Any, resource: str) -> bool:
        """Vende somente coleta excedente, preservando material para uma casa."""
        entry = self._resource_ledger(agent, resource)
        inventory = float(agent.state["inventory"][resource])
        return bool(
            self.food_is_safe(agent)
            and entry["collected_qty"] >= self.quantity
            and inventory - self.quantity >= self.build_costs[resource]
        )

    def component_step(self) -> None:
        builds = self._reconcile_inventory()
        events: list[dict[str, Any]] = []
        action_specs = {
            self.BUY_WOOD: ("buy", "Wood"),
            self.BUY_STONE: ("buy", "Stone"),
            self.SELL_WOOD: ("sell", "Wood"),
            self.SELL_STONE: ("sell", "Stone"),
        }
        for agent in self.world.get_random_order_agents():
            action = agent.get_component_action(self.name)
            if action in (None, 0):
                continue
            if action not in action_specs:
                raise ValueError(f"Ação de mercado desconhecida: {action}")
            side, resource = action_specs[action]
            allowed = (
                self.can_buy(agent, resource)
                if side == "buy"
                else self.can_sell(agent, resource)
            )
            if not allowed:
                continue
            price = self.prices[resource]
            payment = price * self.quantity
            entry = self._resource_ledger(agent, resource)
            if side == "buy":
                agent.state["inventory"]["Coin"] -= payment
                agent.state["inventory"][resource] += self.quantity
                self.stock[resource] -= self.quantity
                entry["purchased_qty"] += self.quantity
                entry["purchased_value"] += payment
                entry["tracked_inventory"] += self.quantity
            else:
                collected_unit_value = (
                    entry["collected_value"] / entry["collected_qty"]
                    if entry["collected_qty"] > 0
                    else 0.0
                )
                agent.state["inventory"][resource] -= self.quantity
                agent.state["inventory"]["Coin"] += payment
                self.stock[resource] += self.quantity
                entry["collected_qty"] -= self.quantity
                entry["collected_value"] -= self.quantity * collected_unit_value
                entry["tracked_inventory"] -= self.quantity
            events.append(
                {
                    "agent": str(agent.idx),
                    "side": side,
                    "resource": resource,
                    "quantity": self.quantity,
                    "price": price,
                    "payment": payment,
                }
            )
        # A negociação usa o preço observado em s_t; a cotação seguinte pertence a s_(t+1).
        self._update_prices()
        self.trades.append(events)
        self.build_accounting.append(builds)
        self.price_history.append(dict(self.prices))

    def generate_observations(self) -> dict[str, dict[str, float]]:
        return {
            agent.idx: {
                "wood_price": self.prices["Wood"],
                "stone_price": self.prices["Stone"],
                "can_buy_wood": float(self.can_buy(agent, "Wood")),
                "can_buy_stone": float(self.can_buy(agent, "Stone")),
                "can_sell_wood": float(self.can_sell(agent, "Wood")),
                "can_sell_stone": float(self.can_sell(agent, "Stone")),
            }
            for agent in self.world.agents
        }

    def generate_masks(self, completions: int = 0) -> dict[str, np.ndarray]:
        return {
            agent.idx: np.asarray(
                [
                    self.can_buy(agent, "Wood"),
                    self.can_buy(agent, "Stone"),
                    self.can_sell(agent, "Wood"),
                    self.can_sell(agent, "Stone"),
                ],
                dtype=np.bool_,
            )
            for agent in self.world.agents
        }

    def additional_reset_steps(self) -> None:
        self.prices = dict(self.fundamental_prices)
        self.stock = dict(self.starting_stock)
        self.trades = []
        self.price_history = [dict(self.prices)]
        self.build_accounting = []
        self.ledger = {}
        for agent in self.world.agents:
            self.ledger[str(agent.idx)] = {}
            for resource in ("Wood", "Stone"):
                quantity = float(agent.state["inventory"][resource])
                self.ledger[str(agent.idx)][resource] = {
                    "purchased_qty": 0.0,
                    "purchased_value": 0.0,
                    "collected_qty": quantity,
                    "collected_value": quantity * self._collected_unit_value(resource),
                    "tracked_inventory": quantity,
                }

    def agent_book_inventory_value(self, agent: Any) -> float:
        return float(
            sum(
                self._resource_ledger(agent, resource)["purchased_value"]
                + self._resource_ledger(agent, resource)["collected_value"]
                for resource in ("Wood", "Stone")
            )
        )

    def purchased_quantity(self, agent: Any, resource: str) -> float:
        return float(self._resource_ledger(agent, resource)["purchased_qty"])

    def average_acquisition_price(self, agent: Any, resource: str) -> float:
        entry = self._resource_ledger(agent, resource)
        quantity = entry["purchased_qty"] + entry["collected_qty"]
        value = entry["purchased_value"] + entry["collected_value"]
        return float(value / quantity if quantity > 0 else 0.0)

    def unrealized_profit(self, agent: Any, resource: str) -> float:
        quantity = float(agent.state["inventory"][resource])
        return quantity * (
            self.prices[resource] - self.average_acquisition_price(agent, resource)
        )

    def get_metrics(self) -> dict[str, float]:
        events = [event for step in self.trades for event in step]
        builds = [event for step in self.build_accounting for event in step]
        metrics = {
            "wood_price": self.prices["Wood"],
            "stone_price": self.prices["Stone"],
            "wood_stock": self.stock["Wood"],
            "stone_stock": self.stock["Stone"],
            "buy_count": float(len(events)),
            "build_input_cost_mean": float(
                np.mean([event["input_cost"] for event in builds]) if builds else 0
            ),
            "build_margin_mean": float(
                np.mean([event["margin"] for event in builds]) if builds else 0
            ),
            "positive_margin_builds": float(sum(event["margin"] > 0 for event in builds)),
            "negative_margin_builds": float(sum(event["margin"] <= 0 for event in builds)),
        }
        for side in ("buy", "sell"):
            for resource in ("Wood", "Stone"):
                selected = [
                    event
                    for event in events
                    if event["side"] == side and event["resource"] == resource
                ]
                prefix = f"{side}_{resource.lower()}"
                metrics[f"{prefix}_count"] = float(len(selected))
                metrics[f"{prefix}_price_mean"] = float(
                    np.mean([event["price"] for event in selected]) if selected else 0
                )
        return metrics

    def get_dense_log(self) -> dict[str, Any]:
        return {
            "trades": self.trades,
            "prices": self.price_history,
            "build_accounting": self.build_accounting,
        }


if not component_registry.has(VariableBuilderMarket.name):
    component_registry.add(VariableBuilderMarket)


def ensure_variable_builder_market_registered() -> None:
    if not component_registry.has(VariableBuilderMarket.name):
        raise RuntimeError("VariableBuilderMarket não foi registrado.")

