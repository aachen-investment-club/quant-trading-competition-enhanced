from __future__ import annotations
from typing import Any

class Market:
    def __init__(self, universe: list[str]) -> None:
        self.universe: list[str] = list(universe)
        self.quotes: dict[str, dict[str, Any]] = {}  # {product: {id, timestep, price, data}}
        
    def update(self, quote: dict[str, Any]) -> None:
        if quote.get("id") != "Clock":
            self.quotes[quote["id"]] = quote

    def get_price(self, product: str) -> float | None:
        """Helper to get latest price for a product."""
        quote = self.quotes.get(product)
        if quote is not None:
            return quote.get("price")
        return None

    def get_timestep(self, product: str) -> Any:
        """Helper to get latest timestep for a product."""
        quote = self.quotes.get(product)
        if quote is not None:
            return quote.get("timestep")
        return None

    def get_quote(self, product: str) -> dict[str, Any] | None:
        """Helper to get full quote data for a product."""
        return self.quotes.get(product)

    def get_spread(self, product: str) -> float | None:
        """
        Helper to get the current spread (as a fractional rate, e.g. 0.0002 = 2 bps) for a product.
        Checks for 'spread', 'spread_bps', or calculates from 'ask' and 'bid' if present.
        """
        quote = self.quotes.get(product)
        if not quote:
            return None

        # 1. Direct fractional spread (e.g. 0.0002)
        if "spread" in quote and quote["spread"] is not None:
            return float(quote["spread"])

        # 2. Spread in basis points (e.g. 2.0 bps -> 0.0002)
        if "spread_bps" in quote and quote["spread_bps"] is not None:
            return float(quote["spread_bps"]) / 10000.0

        data = quote.get("data")
        if isinstance(data, dict):
            if "spread" in data and data["spread"] is not None:
                return float(data["spread"])
            if "spread_bps" in data and data["spread_bps"] is not None:
                return float(data["spread_bps"]) / 10000.0
            if "best_ask_price" in data and "best_bid_price" in data:
                ask = float(data["best_ask_price"])
                bid = float(data["best_bid_price"])
                mid = (ask + bid) / 2.0
                if mid > 0:
                    return float((ask - bid) / mid)
            if "ask" in data and "bid" in data:
                ask = float(data["ask"])
                bid = float(data["bid"])
                mid = (ask + bid) / 2.0
                if mid > 0:
                    return float((ask - bid) / mid)

        return None

    def __str__(self) -> str:
        return str(self.quotes)
