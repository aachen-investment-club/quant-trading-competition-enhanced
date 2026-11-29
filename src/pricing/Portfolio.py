"""
Portfolio management module for trading simulation.

This module defines the Portfolio class, which manages cash, positions,
and trade history, enforces leverage limits, and provides execution methods.
"""

from __future__ import annotations
import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .Market import Market

logger = logging.getLogger("local_eval")


class Portfolio:
    def __init__(
        self,
        cash: float,
        market: Market,
        leverage_limit: float = 10.0,
        fee_rate: float = 0.0,
    ) -> None:
        """
        Initialize the portfolio.
        
        Args:
            cash: Initial starting cash (e.g. 100,000.0)
            market: Market instance providing quotes
            leverage_limit: Maximum allowed leverage (default 10.0)
            fee_rate: Transaction fee rate per trade (e.g. 0.0004 for 4 bps, default 0.0)
        """
        self.cash: float = float(cash)
        self.market: Market = market
        self.positions: dict[str, int] = {}  # product -> quantity (positive=long, negative=short)
        self.leverage_limit: float = float(leverage_limit)
        self.fee_rate: float = float(fee_rate)

        # Performance and tracking metrics
        self.trade_count: int = 0
        self.total_volume: float = 0.0
        self.total_fees: float = 0.0
        self.trade_history: list[dict[str, Any]] = []

    def _get_price(self, product: str) -> float:
        """Retrieve the last market price for a given product."""
        if product not in self.market.quotes:
            raise ValueError(f"No quote available for {product}")
        price = self.market.quotes[product].get("price")
        if price is None:
            raise ValueError(f"Price for {product} is None")
        return float(price)

    def _get_timestep(self, product: str) -> Any:
        """Retrieve the current market timestep for the product quote."""
        if product not in self.market.quotes:
            raise ValueError(f"No quote available for {product}")
        return self.market.quotes[product].get("timestep")

    def _gross_exposure(self) -> float:
        """Compute gross exposure = sum(|position| * price)"""
        total = 0.0
        for product, qty in self.positions.items():
            if qty != 0:
                price = self._get_price(product)
                total += abs(qty) * price
        return total

    def _net_asset_value(self) -> float:
        """Compute portfolio net asset value = cash + sum(qty * price)"""
        value = self.cash
        for product, qty in self.positions.items():
            if qty != 0:
                price = self._get_price(product)
                value += qty * price
        return value

    def _leverage(self) -> float:
        """Compute current leverage = gross exposure / net asset value"""
        gross = self._gross_exposure()
        net_value = self._net_asset_value()
        return gross / max(net_value, 1e-8)

    def _check_leverage(self, new_cash: float, new_positions: dict[str, int]) -> bool:
        """Check whether the proposed portfolio state respects leverage limits."""
        gross = sum(abs(qty) * self._get_price(p) for p, qty in new_positions.items() if qty != 0)
        net_value = new_cash + sum(qty * self._get_price(p) for p, qty in new_positions.items() if qty != 0)
        leverage = gross / max(net_value, 1e-8)
        return leverage <= self.leverage_limit

    def buy(self, product: str, quantity: int) -> bool:
        """
        Attempt to buy `quantity` units of `product`.
        
        Args:
            product: Asset symbol
            quantity: Integer quantity to buy (must be > 0)
        """
        if quantity <= 0:
            return False

        timestep = self._get_timestep(product)
        price = self._get_price(product)
        cost = price * quantity
        fee = cost * self.fee_rate

        new_cash = self.cash - cost - fee
        new_positions = self.positions.copy()
        new_positions[product] = new_positions.get(product, 0) + quantity

        if not self._check_leverage(new_cash, new_positions):
            logger.warning(f"{timestep} | Trade rejected: leverage limit exceeded for BUY {quantity} {product}")
            return False

        self.cash = new_cash
        self.positions = new_positions
        self.trade_count += 1
        self.total_volume += cost
        self.total_fees += fee
        self.trade_history.append({
            "action": "BUY",
            "product": product,
            "quantity": quantity,
            "price": price,
            "cost": cost,
            "fee": fee,
            "timestep": timestep,
        })
        logger.info(f"{timestep} | BOUGHT {quantity} {product} @ {price:.4f} | cash={self.cash:.2f}")
        return True

    def sell(self, product: str, quantity: int) -> bool:
        """
        Attempt to sell `quantity` units of `product` (shorts allowed).
        
        Args:
            product: Asset symbol
            quantity: Integer quantity to sell (must be > 0)
        """
        if quantity <= 0:
            return False

        timestep = self._get_timestep(product)
        price = self._get_price(product)
        proceeds = price * quantity
        fee = proceeds * self.fee_rate

        new_cash = self.cash + proceeds - fee
        new_positions = self.positions.copy()
        new_positions[product] = new_positions.get(product, 0) - quantity

        if not self._check_leverage(new_cash, new_positions):
            logger.warning(f"{timestep} | Trade rejected: leverage limit exceeded for SELL {quantity} {product}")
            return False

        self.cash = new_cash
        self.positions = new_positions
        self.trade_count += 1
        self.total_volume += proceeds
        self.total_fees += fee
        self.trade_history.append({
            "action": "SELL",
            "product": product,
            "quantity": quantity,
            "price": price,
            "proceeds": proceeds,
            "fee": fee,
            "timestep": timestep,
        })
        logger.info(f"{timestep} | SOLD {quantity} {product} @ {price:.4f} | cash={self.cash:.2f}")
        return True

    def summary(self) -> dict[str, Any]:
        """Return a snapshot of the portfolio state and trading statistics."""
        return {
            "cash": self.cash,
            "positions": self.positions,
            "gross_exposure": self._gross_exposure(),
            "net_value": self._net_asset_value(),
            "leverage": self._leverage(),
            "leverage_limit": self.leverage_limit,
            "trade_count": self.trade_count,
            "total_volume": self.total_volume,
            "total_fees": self.total_fees,
        }

    def __str__(self) -> str:
        return str(self.summary())
