"""
BaseStrategy module for competition trading strategies.
Provides a standard lifecycle interface for rule-based and ML strategies.
"""

from __future__ import annotations
from pathlib import Path
from typing import Any
import logging

from .Market import Market
from .Portfolio import Portfolio

logger = logging.getLogger("local_eval")


class BaseStrategy:
    """
    Abstract base class for all competition trading strategies.
    Handles loading of model artifacts and defines the required `on_quote` interface.
    """

    def __init__(
        self,
        universe: list[str] | None = None,
        model_dir: str | Path | None = None,
    ) -> None:
        self.universe: list[str] = list(universe) if universe else []
        self.model_dir: Path | None = Path(model_dir) if model_dir else None
        self.model: Any = None
        self.metadata: dict[str, Any] = {}
        self.load_model()

    def load_model(self) -> None:
        """
        Hook called during initialization to load model weights/artifacts
        (e.g. ONNX runtime session, LightGBM Booster, Scikit-learn model, etc.).
        Subclasses should override this method if using machine learning.
        """
        pass

    def on_quote(self, market: Market, portfolio: Portfolio) -> None:
        """
        Main decision-making loop called at every timestep.
        Must be implemented by subclasses.
        
        Args:
            market: Current Market snapshot containing latest quotes
            portfolio: Participant's Portfolio instance for checking positions and placing orders
        """
        raise NotImplementedError("Subclasses must implement on_quote(market, portfolio)")
