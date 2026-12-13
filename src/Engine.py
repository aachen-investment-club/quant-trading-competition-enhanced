"""
Engine.py

Core simulation engine for evaluating competition strategies against batched market data.
Computes risk-adjusted performance metrics.

Primary Evaluation Metric:
    Score = average(x_d) / std(x_d)
    where x_d = R_d - n_d * M_d
    x_d = net excess return on day d
    R_d = model's return on day d, after fees and spread
    n_d = net position on day d as a share of capital (longs minus shorts)
    M_d = market return on day d (average of all eligible coins)
"""

from __future__ import annotations
import math
import logging
import inspect
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .pricing.Portfolio import Portfolio
from .pricing.Market import Market

logger = logging.getLogger("local_eval")


def extract_day_key(ts: Any, bar_idx: int = 0) -> str:
    """Extract YYYY-MM-DD or Day_XXXX identifier from timestep."""
    if isinstance(ts, str):
        if len(ts) >= 10 and ts[4] == "-" and ts[7] == "-":
            return ts[:10]
        try:
            val = float(ts)
            if val > 1e11:  # ms
                return datetime.fromtimestamp(val / 1000, timezone.utc).strftime("%Y-%m-%d")
            elif val > 1e8:  # seconds
                return datetime.fromtimestamp(val, timezone.utc).strftime("%Y-%m-%d")
        except ValueError:
            pass
        return ts[:10]
    elif isinstance(ts, (int, float)):
        if ts > 1e11:
            return datetime.fromtimestamp(ts / 1000, timezone.utc).strftime("%Y-%m-%d")
        elif ts > 1e8:
            return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d")
        else:
            return f"Day_{int(ts) // 1440:04d}"
    return f"Day_{bar_idx // 1440:04d}"


def calculate_excess_return_score(daily_snapshots: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Computes the competition's primary evaluation metric:
        Score = average(x_d) / std(x_d)
        x_d = R_d - n_d * M_d

    Args:
        daily_snapshots: List of timestep records, each containing:
            - 'day': str (e.g. '2027-01-01')
            - 'nav': float (portfolio NAV after fees & spread)
            - 'net_position_share': float (longs - shorts / NAV)
            - 'prices': dict[str, float] (universe coin prices at this timestep)
            
    Returns:
        Dictionary containing:
            - score: float (primary evaluation score)
            - avg_daily_excess_return: float
            - std_daily_excess_return: float
            - daily_excess_returns: list[float] (x_d per day)
            - daily_model_returns: list[float] (R_d per day)
            - daily_market_returns: list[float] (M_d per day)
            - daily_net_positions: list[float] (n_d per day)
            - live_days: list[str] (names of evaluated days)
            - live_days_count: int
    """
    if not daily_snapshots:
        return {
            "score": 0.0,
            "avg_daily_excess_return": 0.0,
            "std_daily_excess_return": 0.0,
            "daily_excess_returns": [],
            "daily_model_returns": [],
            "daily_market_returns": [],
            "daily_net_positions": [],
            "live_days": [],
            "live_days_count": 0,
        }

    # Group snapshots by day
    days_order = []
    by_day: dict[str, list[dict[str, Any]]] = {}
    for snap in daily_snapshots:
        d = snap["day"]
        if d not in by_day:
            by_day[d] = []
            days_order.append(d)
        by_day[d].append(snap)

    # If only 1 calendar day is present, partition into sub-periods (e.g. 4 intra-day sessions)
    # so that local test runs on 1-day sample data can still compute and verify the score
    if len(days_order) == 1 and len(daily_snapshots) >= 4:
        all_snaps = daily_snapshots
        chunk_size = max(1, len(all_snaps) // 4)
        by_day = {}
        days_order = []
        for i in range(4):
            session_key = f"Session_{i+1}"
            days_order.append(session_key)
            start_i = i * chunk_size
            end_i = (i + 1) * chunk_size if i < 3 else len(all_snaps)
            by_day[session_key] = all_snaps[start_i:end_i]

    x_list = []
    R_list = []
    M_list = []
    n_list = []
    valid_days = []

    prev_nav_end = None

    for d in days_order:
        snaps = by_day[d]
        if not snaps:
            continue

        # 1. Model return on day d (R_d): after fees and spread
        nav_start = prev_nav_end if prev_nav_end is not None else snaps[0]["nav"]
        nav_end = snaps[-1]["nav"]
        prev_nav_end = nav_end

        R_d = nav_end / nav_start - 1 if nav_start > 0 else -1.0

        # 2. Net position on day d as share of capital (n_d = longs minus shorts / NAV)
        net_shares = [s["net_position_share"] for s in snaps]
        n_d = sum(net_shares) / max(len(net_shares), 1)

        # 3. Market return on day d (M_d): simple average of all eligible coins
        first_prices = snaps[0]["prices"]
        last_prices = snaps[-1]["prices"]

        coin_returns = []
        for coin, p_start in first_prices.items():
            if coin in last_prices and p_start > 0:
                p_end = last_prices[coin]
                coin_returns.append((p_end - p_start) / p_start)

        M_d = (sum(coin_returns) / len(coin_returns)) if coin_returns else 0.0

        # 4. Net excess return on day d: x_d = R_d - n_d * M_d
        x_d = R_d - (n_d * M_d)

        x_list.append(x_d)
        R_list.append(R_d)
        M_list.append(M_d)
        n_list.append(n_d)
        valid_days.append(d)

    # 5. Score = average(x_d) / std(x_d)
    D = len(x_list)
    if D == 0:
        return {
            "score": 0.0,
            "avg_daily_excess_return": 0.0,
            "std_daily_excess_return": 0.0,
            "daily_excess_returns": [],
            "daily_model_returns": [],
            "daily_market_returns": [],
            "daily_net_positions": [],
            "live_days": [],
            "live_days_count": 0,
        }

    avg_x = sum(x_list) / D

    if D >= 2:
        variance_x = sum((x - avg_x) ** 2 for x in x_list) / (D - 1)
        std_x = math.sqrt(variance_x)
    else:
        std_x = 0.0

    score = (avg_x / std_x) if std_x > 0.0 else 0.0

    return {
        "score": round(score, 4),
        "avg_daily_excess_return": round(avg_x, 6),
        "std_daily_excess_return": round(std_x, 6),
        "daily_excess_returns": [round(x, 6) for x in x_list],
        "daily_model_returns": [round(r, 6) for r in R_list],
        "daily_market_returns": [round(m, 6) for m in M_list],
        "daily_net_positions": [round(n, 6) for n in n_list],
        "live_days": valid_days,
        "live_days_count": len(valid_days),
    }


def calculate_sharpe_ratio(nav_history: list[float], periods_per_year: int = 252 * 24 * 60) -> float:
    """Calculates annualized Sharpe ratio (secondary reference metric)."""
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
    """Calculates annualized Sortino ratio."""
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
    """Calculates maximum peak-to-trough drawdown."""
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
    excess_metrics: dict[str, Any] | None = None,
    periods_per_year: int = 252 * 24 * 60,
) -> dict[str, Any]:
    """Calculate complete metric summary for evaluation and leaderboard reporting."""
    final_nav = nav_history[-1] if nav_history else initial_cash
    total_pnl = final_nav - initial_cash
    total_return_pct = (total_pnl / initial_cash * 100.0) if initial_cash > 0 else 0.0

    sharpe = calculate_sharpe_ratio(nav_history, periods_per_year=periods_per_year)
    sortino = calculate_sortino_ratio(nav_history, periods_per_year=periods_per_year)
    max_dd = calculate_max_drawdown(nav_history)

    res = {
        # Primary Competition Score
        "score": excess_metrics.get("score", 0.0) if excess_metrics else 0.0,
        "avg_daily_excess_return": excess_metrics.get("avg_daily_excess_return", 0.0) if excess_metrics else 0.0,
        "std_daily_excess_return": excess_metrics.get("std_daily_excess_return", 0.0) if excess_metrics else 0.0,
        "live_days_count": excess_metrics.get("live_days_count", 0) if excess_metrics else 0,
        "daily_excess_returns": excess_metrics.get("daily_excess_returns", []) if excess_metrics else [],
        "daily_model_returns": excess_metrics.get("daily_model_returns", []) if excess_metrics else [],
        "daily_market_returns": excess_metrics.get("daily_market_returns", []) if excess_metrics else [],
        "daily_net_positions": excess_metrics.get("daily_net_positions", []) if excess_metrics else [],
        "live_days": excess_metrics.get("live_days", []) if excess_metrics else [],

        # Secondary / Reference Metrics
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
    return res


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
        self.bankrupt = False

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

    def _get_price(self, product: str) -> float:
        price = self.market.get_price(product)
        return float(price) if price is not None else 0.0

    def run(self) -> dict[str, Any]:
        """
        Execute backtest across all data batches.
        Returns a dictionary of all performance metrics, led by the primary Score.
        """
        if not hasattr(self.strategy, "on_quote"):
            logger.error("ERROR: The trader object does not have an 'on_quote' method.")
            return {}

        logger.debug(f"Running simulation with {len(self.data_batches)} timesteps...")
        daily_snapshots: list[dict[str, Any]] = []

        for bar_idx, quote_batch in enumerate(self.data_batches):
            # 1. Update market state with incoming batch quotes
            for q in quote_batch:
                self.market.update(q)

            # 2. Invoke trader logic once per timestep
            try:
                self.strategy.on_quote(self.market, self.portfolio)
            except Exception as e:
                logger.error(f"Error during on_quote: {e}")

            # 3. Snapshot NAV and net exposure
            nav = self.portfolio._net_asset_value()
            if nav <= 0:
                logger.error(f"Account wiped out at timestep {bar_idx} (NAV ${nav:,.0f}). Stopping.")
                self.nav_history.append(0.0)
                self.bankrupt = True
                break
            self.nav_history.append(nav)

            # Determine timestep and day key
            ts = quote_batch[0].get("timestep") if quote_batch else bar_idx
            day_key = extract_day_key(ts, bar_idx)

            # Net position: longs minus shorts
            gross_longs = sum(qty * self._get_price(p) for p, qty in self.portfolio.positions.items() if qty > 0)
            gross_shorts = sum(abs(qty) * self._get_price(p) for p, qty in self.portfolio.positions.items() if qty < 0)
            net_position = gross_longs - gross_shorts
            net_position_share = net_position / max(nav, 1e-8)

            prices = {p: self._get_price(p) for p in self.universe if self.market.get_price(p) is not None}

            daily_snapshots.append({
                "day": day_key,
                "nav": nav,
                "net_position_share": net_position_share,
                "prices": prices,
            })

        # 4. Compute primary excess return score
        excess_metrics = calculate_excess_return_score(daily_snapshots)

        # 5. Compute full metric summary
        self.results = compute_all_metrics(
            nav_history=self.nav_history,
            portfolio=self.portfolio,
            initial_cash=self.initial_cash,
            excess_metrics=excess_metrics,
            periods_per_year=self.periods_per_year,
        )
        self.results["bankrupt"] = self.bankrupt
        if self.bankrupt:
            self.results["score"] = -999.0   # wiped out = ranked last
        self.results["nav_history"] = self.nav_history
        return self.results
