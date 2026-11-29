"""
Engine.py

Core simulation engine for evaluating competition strategies against batched market data.
Computes risk-adjusted performance metrics including Sharpe ratio, Sortino ratio,
Max Drawdown, turnover, and total PnL.
"""

from __future__ import annotations
import math
import logging
import inspect
from pathlib import Path
from typing import Any, Callable

from .pricing.Portfolio import Portfolio
from .pricing.Market import Market

logger = logging.getLogger("local_eval")


def calculate_sharpe_ratio(nav_history: list[float], periods_per_year: int = 252 * 24 * 60) -> float:
    """
    Calculates the annualized Sharpe ratio from a list of portfolio NAVs.
    Assumes risk-free rate is 0. Works with or without pandas/numpy.
    """
    if not nav_history or len(nav_history) < 2:
        return 0.0

    returns = []
    for i in range(1, len(nav_history)):
        prev = nav_history[i - 1]
        curr = nav_history[i]
        if prev > 0:
            returns.append((curr - prev) / prev)
        else:
            returns.append(0.0)

    if not returns:
        return 0.0

    mean_ret = sum(returns) / len(returns)
    variance = sum((r - mean_ret) ** 2 for r in returns) / len(returns)
    std_dev = math.sqrt(variance)

    if std_dev == 0.0:
        return 0.0

    annualized_mean = mean_ret * periods_per_year
    annualized_std = std_dev * math.sqrt(periods_per_year)

    if annualized_std == 0.0:
        return 0.0

    return float(annualized_mean / annualized_std)


def calculate_sortino_ratio(nav_history: list[float], periods_per_year: int = 252 * 24 * 60) -> float:
    """
    Calculates the annualized Sortino ratio using downside standard deviation.
    Assumes risk-free rate is 0.
    """
    if not nav_history or len(nav_history) < 2:
        return 0.0

    returns = []
    downside_returns = []
    for i in range(1, len(nav_history)):
        prev = nav_history[i - 1]
        curr = nav_history[i]
        r = (curr - prev) / prev if prev > 0 else 0.0
        returns.append(r)
        if r < 0:
            downside_returns.append(r ** 2)
        else:
            downside_returns.append(0.0)

    if not returns or not downside_returns:
        return 0.0

    mean_ret = sum(returns) / len(returns)
    downside_std = math.sqrt(sum(downside_returns) / len(downside_returns))

    if downside_std == 0.0:
        return 0.0

    annualized_mean = mean_ret * periods_per_year
    annualized_downside_std = downside_std * math.sqrt(periods_per_year)

    if annualized_downside_std == 0.0:
        return 0.0

    return float(annualized_mean / annualized_downside_std)


def calculate_max_drawdown(nav_history: list[float]) -> float:
    """
    Calculates maximum peak-to-trough drawdown as a fraction (e.g. 0.15 = 15% drawdown).
    """
    if not nav_history or len(nav_history) < 2:
        return 0.0

    peak = nav_history[0]
    max_dd = 0.0

    for nav in nav_history:
        if nav > peak:
            peak = nav
        if peak > 0:
            dd = (peak - nav) / peak
            if dd > max_dd:
                max_dd = dd

    return float(max_dd)


def compute_all_metrics(
    nav_history: list[float],
    portfolio: Portfolio,
    initial_cash: float,
    periods_per_year: int = 252 * 24 * 60,
) -> dict[str, Any]:
    """Calculate complete metric summary for evaluation and leaderboard reporting."""
    final_nav = nav_history[-1] if nav_history else initial_cash
    total_pnl = final_nav - initial_cash
    total_return_pct = (total_pnl / initial_cash * 100.0) if initial_cash > 0 else 0.0

    sharpe = calculate_sharpe_ratio(nav_history, periods_per_year=periods_per_year)
    sortino = calculate_sortino_ratio(nav_history, periods_per_year=periods_per_year)
    max_dd = calculate_max_drawdown(nav_history)

    return {
        "sharpe_ratio": round(sharpe, 4),
        "sortino_ratio": round(sortino, 4),
        "max_drawdown": round(max_dd, 4),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "initial_cash": round(initial_cash, 2),
        "final_nav": round(final_nav, 2),
        "total_pnl": round(total_pnl, 2),
        "total_return_pct": round(total_return_pct, 2),
        "trade_count": portfolio.trade_count,
        "total_volume": round(portfolio.total_volume, 2),
        "total_fees": round(portfolio.total_fees, 2),
        "total_spread_costs": round(getattr(portfolio, "total_spread_costs", 0.0), 2),
        "total_trade_costs": round(portfolio.total_fees + getattr(portfolio, "total_spread_costs", 0.0), 2),
        "final_leverage": round(portfolio._leverage(), 2),
    }


class Engine:
    def __init__(
        self,
        universe: list[str],
        data_batches: list[list[dict[str, Any]]],
        strategy_builder: Callable[..., Any],
        initial_cash: float = 100000.0,
        fee_rate: float = 0.0005,        # 0.05% Binance fee (without BNB discount)
        default_spread: float = 0.0002,  # 2 bps default spread
        model_dir: str | Path | None = None,
        periods_per_year: int = 252 * 24 * 60,
    ) -> None:
        self.initial_cash = float(initial_cash)
        self.universe = list(universe)
        self.data_batches = data_batches
        self.total_data_points = sum(len(b) for b in data_batches)
        self.periods_per_year = periods_per_year
        self.model_dir = Path(model_dir) if model_dir else None

        # Setup market and portfolio
        self.market = Market(self.universe)
        self.portfolio = Portfolio(
            cash=self.initial_cash,
            market=self.market,
            leverage_limit=10.0,
            fee_rate=fee_rate,
            default_spread=default_spread,
        )

        # Build trader strategy
        try:
            sig = inspect.signature(strategy_builder)
            params = sig.parameters
            if "model_dir" in params:
                self.strategy = strategy_builder(self.universe, model_dir=self.model_dir)
            else:
                self.strategy = strategy_builder(self.universe)

            # If strategy has a model_dir attribute and it was not set, set it
            if hasattr(self.strategy, "model_dir") and self.model_dir:
                self.strategy.model_dir = self.model_dir
                if hasattr(self.strategy, "load_model"):
                    self.strategy.load_model()

            logger.debug(f"Successfully initialized strategy: {type(self.strategy).__name__}")
        except Exception as e:
            logger.error(f"ERROR: Failed to build trader: {e}")
            raise

        self.nav_history: list[float] = [self.initial_cash]
        self.results: dict[str, Any] = {}

    def run(self) -> dict[str, Any]:
        """
        Execute backtest across all data batches.
        Returns a dictionary of all performance metrics.
        """
        if not hasattr(self.strategy, "on_quote"):
            logger.error("ERROR: The trader object does not have an 'on_quote' method.")
            return {}

        logger.debug(f"Running simulation with {len(self.data_batches)} timesteps...")

        for quote_batch in self.data_batches:
            # 1. Update market state with incoming batch quotes
            for q in quote_batch:
                self.market.update(q)

            # 2. Invoke trader logic once per timestep
            try:
                self.strategy.on_quote(self.market, self.portfolio)
            except Exception as e:
                logger.error(f"Error during on_quote: {e}")

            # 3. Snapshot NAV
            self.nav_history.append(self.portfolio._net_asset_value())

        # 4. Compute final performance metrics
        self.results = compute_all_metrics(
            nav_history=self.nav_history,
            portfolio=self.portfolio,
            initial_cash=self.initial_cash,
            periods_per_year=self.periods_per_year,
        )
        self.results["nav_history"] = self.nav_history
        return self.results
