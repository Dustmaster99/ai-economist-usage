"""Mercado variável com compra, venda, custo médio e limite de posição."""

from __future__ import annotations

from typing import Any

import numpy as np
from ai_economist.foundation.base.base_component import component_registry

from src.env.dqn_variable_builder_market.variable_builder_market import (
    VariableBuilderMarket,
)


class SpeculativeMarket(VariableBuilderMarket):
    """Permite arbitragem temporal, mas não venda a descoberto."""

    name = "SpeculativeMarket"
    BUY_WOOD = 1
    BUY_STONE = 2
    SELL_WOOD = 3
    SELL_STONE = 4

    def __init__(
        self,
        *args: Any,
        max_position_per_resource: float = 10,
        transaction_fee_rate: float = 0.01,
        profitable_cycle_bonus: float = 0.0,
        terminal_open_position_penalty: float = 0.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.max_position = float(max_position_per_resource)
        self.transaction_fee_rate = float(transaction_fee_rate)
        self.profitable_cycle_bonus = float(profitable_cycle_bonus)
        self.terminal_open_position_penalty = float(terminal_open_position_penalty)
        if self.max_position <= 0:
            raise ValueError("max_position_per_resource deve ser positivo.")
        if not 0 <= self.transaction_fee_rate < 1:
            raise ValueError("transaction_fee_rate deve estar em [0, 1).")
        if self.profitable_cycle_bonus < 0 or self.terminal_open_position_penalty < 0:
            raise ValueError("Bônus e penalidade de posição devem ser não negativos.")
        self.realized_profit: dict[str, float] = {}
        self.total_fees: dict[str, float] = {}
        self.collected_only_sellers: set[str] = set()
        self.fee_exempt_agents: set[str] = set()
        self.profitable_cycle_reward: dict[str, float] = {}
        self.profitable_cycles: dict[str, int] = {}

    def get_n_actions(self, agent_cls_name: str) -> int | None:
        return 4 if agent_cls_name == "BasicMobileAgent" else None

    def can_buy(self, agent: Any, resource: str) -> bool:
        price = self.prices[resource]
        fee = price * self.quantity * self.transaction_fee_rate
        inventory = float(agent.state["inventory"][resource])
        return bool(
            self.food_is_safe(agent)
            and inventory + self.quantity <= self.max_position
            and self.stock[resource] >= self.quantity
            and float(agent.state["inventory"]["Coin"])
            >= price * self.quantity + fee
        )

    def can_sell(self, agent: Any, resource: str) -> bool:
        return bool(
            self.food_is_safe(agent)
            and float(agent.state["inventory"][resource]) >= self.quantity
        )

    def component_step(self) -> None:
        self._reconcile_inventory()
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
                raise ValueError(f"Ação especulativa desconhecida: {action}")
            side, resource = action_specs[action]
            allowed = (
                self.can_buy(agent, resource)
                if side == "buy"
                else self.can_sell(agent, resource)
            )
            if not allowed:
                continue
            idx = str(agent.idx)
            price = self.prices[resource]
            gross = price * self.quantity
            fee = (
                0.0
                if idx in self.fee_exempt_agents
                else gross * self.transaction_fee_rate
            )
            entry = self._resource_ledger(agent, resource)
            if side == "buy":
                agent.state["inventory"]["Coin"] -= gross + fee
                agent.state["inventory"][resource] += self.quantity
                self.stock[resource] -= self.quantity
                entry["purchased_qty"] += self.quantity
                entry["purchased_value"] += gross
                entry["tracked_inventory"] += self.quantity
                realized = -fee
            else:
                if idx in self.collected_only_sellers:
                    pool_qty = entry["collected_qty"]
                    pool_value = entry["collected_value"]
                    unit_cost = pool_value / pool_qty if pool_qty > 0 else 0.0
                    cost = self.quantity * unit_cost
                    entry["collected_qty"] -= self.quantity
                    entry["collected_value"] -= cost
                else:
                    cost = self._consume_inventory(agent, resource, self.quantity)
                agent.state["inventory"][resource] -= self.quantity
                agent.state["inventory"]["Coin"] += gross - fee
                self.stock[resource] += self.quantity
                entry["tracked_inventory"] -= self.quantity
                realized = gross - fee - cost
                if realized > 0:
                    self.profitable_cycle_reward[idx] += self.profitable_cycle_bonus
                    self.profitable_cycles[idx] += 1
            self.realized_profit[idx] += realized
            self.total_fees[idx] += fee
            events.append(
                {
                    "agent": idx,
                    "side": side,
                    "resource": resource,
                    "quantity": self.quantity,
                    "price": price,
                    "gross": gross,
                    "fee": fee,
                    "realized_profit": realized,
                }
            )
        # Primeiro executa no preço observado, depois produz o preço do próximo estado.
        self._update_prices()
        self.trades.append(events)
        self.build_accounting.append([])
        self.price_history.append(dict(self.prices))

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

    def additional_reset_steps(self) -> None:
        super().additional_reset_steps()
        self.realized_profit = {str(agent.idx): 0.0 for agent in self.world.agents}
        self.total_fees = {str(agent.idx): 0.0 for agent in self.world.agents}
        self.collected_only_sellers = set()
        self.fee_exempt_agents = set()
        self.profitable_cycle_reward = {
            str(agent.idx): 0.0 for agent in self.world.agents
        }
        self.profitable_cycles = {str(agent.idx): 0 for agent in self.world.agents}

    def marked_to_market_wealth(self, agent: Any) -> float:
        return float(
            agent.total_endowment("Coin")
            + self.prices["Wood"] * agent.total_endowment("Wood")
            + self.prices["Stone"] * agent.total_endowment("Stone")
        )

    def get_metrics(self) -> dict[str, float]:
        events = [event for step in self.trades for event in step]
        metrics = {
            "wood_price": self.prices["Wood"],
            "stone_price": self.prices["Stone"],
            "wood_stock": self.stock["Wood"],
            "stone_stock": self.stock["Stone"],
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
        for agent in self.world.agents:
            idx = str(agent.idx)
            metrics[f"{idx}/realized_trading_profit"] = self.realized_profit[idx]
            metrics[f"{idx}/transaction_fees"] = self.total_fees[idx]
            metrics[f"{idx}/profitable_cycles"] = float(self.profitable_cycles[idx])
            metrics[f"{idx}/profitable_cycle_reward"] = self.profitable_cycle_reward[idx]
        return metrics


if not component_registry.has(SpeculativeMarket.name):
    component_registry.add(SpeculativeMarket)


def ensure_speculative_market_registered() -> None:
    if not component_registry.has(SpeculativeMarket.name):
        raise RuntimeError("SpeculativeMarket não foi registrado.")

