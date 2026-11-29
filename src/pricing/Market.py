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

    def __str__(self) -> str:
        return str(self.quotes)
