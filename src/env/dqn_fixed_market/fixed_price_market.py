"""Mercado central de estoque finito para madeira e pedra."""

from __future__ import annotations

from typing import Any

import numpy as np
from ai_economist.foundation.base.base_component import (
    BaseComponent,
    component_registry,
)


class FixedPriceMarket(BaseComponent):
    """Executa compras e vendas unitárias imediatamente, sem livro de ordens."""

    name = "FixedPriceMarket"
    component_type = "Trade"
    required_entities = ["Wood", "Stone", "Coin", "Food"]
    agent_subclasses = ["BasicMobileAgent"]

    BUY_WOOD = 1
    SELL_WOOD = 2
    BUY_STONE = 3
    SELL_STONE = 4

    def __init__(
        self,
        *args: Any,
        wood_price: float = 1,
        stone_price: float = 1,
        quantity_per_action: float = 1,
        starting_wood_stock: float = 0,
        starting_stone_stock: float = 0,
        wood_reserve: float = 2,
        stone_reserve: float = 2,
        minimum_food_for_trade: float = 5,
        stock_observation_scale: float = 10,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.prices = {"Wood": float(wood_price), "Stone": float(stone_price)}
        self.quantity = float(quantity_per_action)
        self.starting_stock = {
            "Wood": float(starting_wood_stock),
            "Stone": float(starting_stone_stock),
        }
        self.reserves = {
            "Wood": float(wood_reserve),
            "Stone": float(stone_reserve),
        }
        self.minimum_food_for_trade = float(minimum_food_for_trade)
        self.stock_observation_scale = float(stock_observation_scale)
        if any(price <= 0 for price in self.prices.values()):
            raise ValueError("Os preços fixos devem ser positivos.")
        if self.quantity <= 0:
            raise ValueError("quantity_per_action deve ser positivo.")
        if any(stock < 0 for stock in self.starting_stock.values()):
            raise ValueError("O estoque inicial do mercado não pode ser negativo.")
        if any(reserve < 0 for reserve in self.reserves.values()):
            raise ValueError("As reservas de venda não podem ser negativas.")
        if self.stock_observation_scale <= 0:
            raise ValueError("stock_observation_scale deve ser positivo.")

        self.stock: dict[str, float] = {}
        self.trades: list[list[dict[str, Any]]] = []

    def get_n_actions(self, agent_cls_name: str) -> int | None:
        return 4 if agent_cls_name == "BasicMobileAgent" else None

    def get_additional_state_fields(self, agent_cls_name: str) -> dict[str, Any]:
        return {}

    def food_is_safe(self, agent: Any) -> bool:
        return float(agent.state["inventory"]["Food"]) >= self.minimum_food_for_trade

    def can_buy(self, agent: Any, resource: str) -> bool:
        cost = self.prices[resource] * self.quantity
        return bool(
            self.food_is_safe(agent)
            and self.stock[resource] >= self.quantity
            and float(agent.state["inventory"]["Coin"]) >= cost
        )

    def can_sell(self, agent: Any, resource: str) -> bool:
        inventory = float(agent.state["inventory"][resource])
        return bool(
            self.food_is_safe(agent)
            and inventory - self.quantity >= self.reserves[resource]
        )

    def component_step(self) -> None:
        events = []
        action_specs = {
            self.BUY_WOOD: ("buy", "Wood"),
            self.SELL_WOOD: ("sell", "Wood"),
            self.BUY_STONE: ("buy", "Stone"),
            self.SELL_STONE: ("sell", "Stone"),
        }
        for agent in self.world.get_random_order_agents():
            action = agent.get_component_action(self.name)
            if action in (None, 0):
                continue
            if action not in action_specs:
                raise ValueError(f"Ação de mercado desconhecida: {action}")
            side, resource = action_specs[action]
            price = self.prices[resource]
            payment = price * self.quantity
            if side == "buy" and self.can_buy(agent, resource):
                agent.state["inventory"]["Coin"] -= payment
                agent.state["inventory"][resource] += self.quantity
                self.stock[resource] -= self.quantity
            elif side == "sell" and self.can_sell(agent, resource):
                agent.state["inventory"][resource] -= self.quantity
                agent.state["inventory"]["Coin"] += payment
                self.stock[resource] += self.quantity
            else:
                continue
            events.append(
                {
                    "agent": agent.idx,
                    "side": side,
                    "resource": resource,
                    "quantity": self.quantity,
                    "price": price,
                    "payment": payment,
                }
            )
        self.trades.append(events)

    def generate_observations(self) -> dict[str, dict[str, float]]:
        observations = {}
        for agent in self.world.agents:
            observations[agent.idx] = {
                "market_wood_stock": self.stock["Wood"],
                "market_stone_stock": self.stock["Stone"],
                "can_buy_wood": float(self.can_buy(agent, "Wood")),
                "can_sell_wood": float(self.can_sell(agent, "Wood")),
                "can_buy_stone": float(self.can_buy(agent, "Stone")),
                "can_sell_stone": float(self.can_sell(agent, "Stone")),
            }
        return observations

    def generate_masks(self, completions: int = 0) -> dict[str, np.ndarray]:
        return {
            agent.idx: np.asarray(
                [
                    self.can_buy(agent, "Wood"),
                    self.can_sell(agent, "Wood"),
                    self.can_buy(agent, "Stone"),
                    self.can_sell(agent, "Stone"),
                ],
                dtype=np.bool_,
            )
            for agent in self.world.agents
        }

    def additional_reset_steps(self) -> None:
        self.stock = dict(self.starting_stock)
        self.trades = []

    def get_metrics(self) -> dict[str, float]:
        metrics = {
            "wood_stock": self.stock["Wood"],
            "stone_stock": self.stock["Stone"],
        }
        for side in ("buy", "sell"):
            for resource in ("Wood", "Stone"):
                selected = [
                    event
                    for timestep in self.trades
                    for event in timestep
                    if event["side"] == side and event["resource"] == resource
                ]
                key = f"{side}_{resource.lower()}"
                metrics[f"{key}_count"] = float(len(selected))
                metrics[f"{key}_volume"] = float(
                    sum(event["quantity"] for event in selected)
                )
                metrics[f"{key}_coin"] = float(
                    sum(event["payment"] for event in selected)
                )
        for agent in self.world.agents:
            agent_events = [
                event
                for timestep in self.trades
                for event in timestep
                if event["agent"] == agent.idx
            ]
            metrics[f"{agent.idx}/trade_count"] = float(len(agent_events))
            metrics[f"{agent.idx}/net_coin"] = float(
                sum(
                    event["payment"] * (1 if event["side"] == "sell" else -1)
                    for event in agent_events
                )
            )
        return metrics

    def get_dense_log(self) -> list[list[dict[str, Any]]]:
        return self.trades


if not component_registry.has(FixedPriceMarket.name):
    component_registry.add(FixedPriceMarket)


def ensure_fixed_price_market_registered() -> None:
    if not component_registry.has(FixedPriceMarket.name):
        raise RuntimeError("FixedPriceMarket não foi registrado.")

