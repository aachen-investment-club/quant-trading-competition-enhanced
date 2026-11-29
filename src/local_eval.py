#!/usr/bin/env python3
"""
local_eval.py

Runs a local backtest evaluation identical to the cloud evaluator Lambda.
Validates submission compatibility, runs Engine, and reports comprehensive metrics.

Usage:
    python src/local_eval.py [path_to_submission_py_or_dir] [path_to_data_file]
"""

import logging
import sys
import os
import importlib.util
import csv
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

# Ensure project root is in python path
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from src.Engine import Engine

# --- Logger Setup ---
os.makedirs("logs", exist_ok=True)
timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
log_filename = os.path.join("logs", f"local_eval_{timestamp}.log")

logger = logging.getLogger("local_eval")
logger.setLevel(logging.DEBUG)
logger.propagate = False

# Clear existing handlers if any
logger.handlers.clear()

file_handler = logging.FileHandler(log_filename)
file_handler.setLevel(logging.DEBUG)
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)

formatter = logging.Formatter(fmt="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
file_handler.setFormatter(formatter)
console_handler.setFormatter(formatter)
logger.addHandler(file_handler)
logger.addHandler(console_handler)


def validate_environment() -> None:
    """
    Informs participant of the cloud runtime capabilities.
    The AWS Lambda Container evaluator natively supports standard ML runtimes:
    numpy, pandas, scipy, scikit-learn, lightgbm, onnxruntime, joblib, and boto3.
    """
    print("\n" + "=" * 65)
    print("  AIC QUANT MODEL COMPETITION — LOCAL EVALUATION HARNESS")
    print("  Cloud Evaluator Target: AWS Lambda Container")
    print("  Supported ML Runtimes: onnxruntime, lightgbm, scikit-learn, joblib")
    print("=" * 65 + "\n")


def read_data_file(data_path: str | Path) -> tuple[list[str], list[list[dict[str, Any]]]]:
    """
    Read test market data from CSV or Parquet into batched quotes.
    Supports wide format and long format.
    """
    data_path = Path(data_path)
    logger.debug(f"Loading data from: {data_path}")

    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found at: {data_path}")

    # 1. Parquet file support
    if data_path.suffix == ".parquet":
        try:
            import pandas as pd
            df = pd.read_parquet(data_path)
            # Long format (symbol/product_id, ts/timestep, price/close)
            time_col = "ts" if "ts" in df.columns else ("timestep" if "timestep" in df.columns else "open_time")
            sym_col = "symbol" if "symbol" in df.columns else "product_id"
            price_col = "close" if "close" in df.columns else "price"

            if sym_col in df.columns:
                universe = sorted(df[sym_col].unique().tolist())
                batched_data = []
                for ts, group in df.groupby(time_col):
                    batch = []
                    for _, row in group.iterrows():
                        batch.append({
                            "id": str(row[sym_col]),
                            "timestep": ts,
                            "price": float(row[price_col]),
                            "data": row.to_dict(),
                        })
                    batch.append({"id": "Clock", "timestep": ts})
                    batched_data.append(batch)
                return universe, batched_data
            else:
                # Wide format
                universe = sorted([c for c in df.columns if c != time_col])
                batched_data = []
                for _, row in df.iterrows():
                    ts = row[time_col]
                    batch = []
                    for sym in universe:
                        if pd.notna(row[sym]):
                            batch.append({
                                "id": sym,
                                "timestep": ts,
                                "price": float(row[sym]),
                                "data": {"price": float(row[sym])},
                            })
                    if batch:
                        batch.append({"id": "Clock", "timestep": ts})
                        batched_data.append(batch)
                return universe, batched_data
        except ImportError:
            logger.warning("pandas/pyarrow not installed. Please use CSV for standard library mode.")

    # 2. CSV file support
    all_rows = []
    with open(data_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        all_rows = list(reader)

    if not all_rows:
        raise ValueError(f"Data file {data_path} is empty")

    headers = list(all_rows[0].keys())
    time_col = "timestep" if "timestep" in headers else ("timestamp" if "timestamp" in headers else headers[0])

    if "product_id" in headers or "symbol" in headers:
        # Long format
        sym_col = "product_id" if "product_id" in headers else "symbol"
        price_col = "mid_price" if "mid_price" in headers else ("close" if "close" in headers else "price")
        universe = sorted(list(set(row[sym_col] for row in all_rows)))

        batched_data = []
        current_batch = []
        last_ts = None

        for row in all_rows:
            try:
                price = float(row[price_col])
                ts = row[time_col]
                quote = {"id": row[sym_col], "timestep": ts, "price": price, "data": row}
                if last_ts is None:
                    last_ts = ts
                if ts != last_ts:
                    if current_batch:
                        current_batch.append({"id": "Clock", "timestep": last_ts})
                        batched_data.append(current_batch)
                    current_batch = [quote]
                    last_ts = ts
                else:
                    current_batch.append(quote)
            except (ValueError, KeyError):
                continue

        if current_batch:
            current_batch.append({"id": "Clock", "timestep": last_ts})
            batched_data.append(current_batch)

        return universe, batched_data

    else:
        # Wide format
        universe = sorted([h for h in headers if h != time_col])
        batched_data = []
        for row in all_rows:
            ts = row.get(time_col)
            current_batch = []
            for ric in universe:
                val = row.get(ric)
                if val and val not in ("", "NaN", "null"):
                    try:
                        price = float(val)
                        quote = {"id": ric, "timestep": ts, "price": price, "data": {"Price Close": price}}
                        current_batch.append(quote)
                    except ValueError:
                        pass
            if current_batch:
                current_batch.append({"id": "Clock", "timestep": ts})
                batched_data.append(current_batch)

        return universe, batched_data


def load_submission(submission_path: str | Path) -> tuple[Any, Path | None]:
    """
    Dynamically load participant submission.py and detect weights directory.
    Returns (build_trader_function, weights_dir).
    """
    sub_path = Path(submission_path)
    if sub_path.is_dir():
        submission_file = sub_path / "submission.py"
        weights_dir = sub_path / "weights"
    else:
        submission_file = sub_path
        weights_dir = sub_path.parent / "weights"

    if not submission_file.exists():
        raise FileNotFoundError(f"submission.py not found at: {submission_file}")

    logger.debug(f"Loading submission file: {submission_file}")
    validate_environment()

    # Inject mock pricing modules so imports succeed seamlessly
    import src.pricing as pricing_mod
    import src.pricing.Market as market_mod
    import src.pricing.Portfolio as portfolio_mod
    import src.pricing.BaseStrategy as base_strat_mod

    sys.modules["pricing"] = pricing_mod
    sys.modules["pricing.Market"] = market_mod
    sys.modules["pricing.Portfolio"] = portfolio_mod
    sys.modules["pricing.BaseStrategy"] = base_strat_mod

    # Also make src.features available as features
    import src.features as features_mod
    sys.modules["features"] = features_mod

    spec = importlib.util.spec_from_file_location("submission", str(submission_file))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module spec for: {submission_file}")

    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    if not hasattr(mod, "build_trader"):
        raise AttributeError("submission.py must define 'build_trader(universe)'")

    return mod.build_trader, (weights_dir if weights_dir.exists() else None)


def print_evaluation_summary(results: dict[str, Any]) -> None:
    """Prints a clean ASCII table summary of the backtest results."""
    score = results.get("score", 0.0)
    avg_excess = results.get("avg_daily_excess_return", 0.0) * 100.0
    std_excess = results.get("std_daily_excess_return", 0.0) * 100.0
    live_days = results.get("live_days_count", 0)

    sharpe = results.get("sharpe_ratio", 0.0)
    sortino = results.get("sortino_ratio", 0.0)
    max_dd = results.get("max_drawdown_pct", 0.0)
    pnl = results.get("total_pnl", 0.0)
    ret_pct = results.get("total_return_pct", 0.0)
    final_nav = results.get("final_nav", 0.0)
    trades = results.get("trade_count", 0)
    fees = results.get("total_fees", 0.0)
    spread_costs = results.get("total_spread_costs", 0.0)
    total_costs = results.get("total_trade_costs", fees + spread_costs)
    volume = results.get("total_volume", 0.0)

    print("\n" + "=" * 60)
    print("          📊 LOCAL EVALUATION PERFORMANCE SUMMARY")
    print("=" * 60)
    print(f"  🏆 Competition Score (Main) :  {score:>12.4f}  [avg(x_d)/std(x_d)]")
    print(f"  Mean Daily Excess Return (x):  {avg_excess:>11.4f}%")
    print(f"  Std Daily Excess Return     :  {std_excess:>11.4f}%")
    print(f"  Live Evaluated Days Count   :  {live_days:>12d}")
    print("-" * 60)
    print(f"  Annualized Sharpe (Reference): {sharpe:>12.4f}")
    print(f"  Annualized Sortino Ratio    :  {sortino:>12.4f}")
    print(f"  Maximum Drawdown            :  {max_dd:>11.2f}%")
    print(f"  Total Return                :  {ret_pct:>11.2f}%")
    print(f"  Net PnL                     :  ${pnl:>11.2f}")
    print(f"  Final Net Asset Value       :  ${final_nav:>11.2f}")
    print("-" * 60)
    print(f"  Executed Trades Count       :  {trades:>12d}")
    print(f"  Total Traded Volume         :  ${volume:>11.2f}")
    print(f"  Binance Fees (0.05%)        :  ${fees:>11.2f}")
    print(f"  Spread Costs                :  ${spread_costs:>11.2f}")
    print(f"  Total Trade Costs           :  ${total_costs:>11.2f}")
    print("=" * 60 + "\n")


def generate_sample_data_if_missing(data_path: Path) -> None:
    """Generate minimal synthetic sample data spanning 7 days."""
    data_path.parent.mkdir(parents=True, exist_ok=True)
    universe = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
    import random
    random.seed(42)

    prices = {"BTCUSDT": 65000.0, "ETHUSDT": 3500.0, "SOLUSDT": 150.0}
    fieldnames = ["timestep", "product_id", "mid_price", "volume"]

    with open(data_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for d in range(1, 8):
            day_str = f"2027-01-{d:02d}"
            for h in range(12):
                ts = f"{day_str}T{h*2:02d}:00:00Z"
                for sym in universe:
                    pct = (random.random() - 0.498) * 0.005
                    prices[sym] *= (1.0 + pct)
                    writer.writerow({
                        "timestep": ts,
                        "product_id": sym,
                        "mid_price": round(prices[sym], 2),
                        "volume": round(random.uniform(10.0, 500.0), 2),
                    })


def main() -> None:
    # 1. Parse arguments
    sub_arg = sys.argv[1] if len(sys.argv) > 1 else "submission/submission.py"
    data_arg = sys.argv[2] if len(sys.argv) > 2 else "data/comp_data.csv"

    data_path = Path(data_arg)
    if not data_path.exists():
        logger.info(f"Test data file not found at {data_path}. Generating synthetic sample dataset...")
        generate_sample_data_if_missing(data_path)

    # 2. Load submission & test data
    builder_fn, weights_dir = load_submission(sub_arg)
    universe, data_batches = read_data_file(data_path)

    logger.info(f"Loaded {len(universe)} products across {len(data_batches)} timesteps.")

    # 3. Initialize Engine & Execute
    engine = Engine(
        universe=universe,
        data_batches=data_batches,
        strategy_builder=builder_fn,
        initial_cash=100000.0,
        fee_rate=0.0005,        # 0.05% Binance futures taker fee (without BNB discount)
        default_spread=0.0002,  # 2 bps default spread (half-spread 0.01% per trade leg)
        model_dir=weights_dir,
    )
    results = engine.run()

    # 4. Report
    print_evaluation_summary(results)
    logger.info(f"Log written to {log_filename}")


if __name__ == "__main__":
    main()
