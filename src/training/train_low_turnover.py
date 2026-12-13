#!/usr/bin/env python3
"""
Trains the ranking model for submission/submission.py (LowTurnoverTrader).

    python src/training/train_low_turnover.py          (from the repo root)

The trader decides every 4 hours: it ranks the coins by the model's prediction of their next-4-hour
return relative to the market, buys the top ones and shorts the bottom ones. This script trains exactly
that prediction, with the feature code imported from submission.py, so training and live trading match.

Data split by time:  train | validation | last TEST_DAYS days (left untouched for the local backtest).
Output: submission/weights/ranker.joblib and ranker_info.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from submission.submission import FEATURES, GROSS, N_SIDE, REBALANCE_EVERY, choose  # noqa: E402

KLINES_DIR = ROOT / "data" / "parquet" / "klines_1m"
WEIGHTS_DIR = ROOT / "submission" / "weights"
EXCLUDE = {"PAXGUSDT"}       # tokenized gold, not a normal crypto coin
TEST_DAYS = 7                # last week: kept for the local backtest
VALID_SHARE = 0.3            # last 30% of the remaining time: validation
COST_PER_TRADE = 0.0008      # per side: 0.05% fee + ~0.03% half spread (rough)
HORIZON = REBALANCE_EVERY    # predict the return until the next decision


def load_coin(path: Path) -> pd.DataFrame:
    """Hourly features and the target for one coin, computed like the trader does it live."""
    close = pd.read_parquet(path, columns=["ts", "close"]).drop_duplicates("ts").set_index("ts")["close"]
    close = close.reindex(pd.date_range(close.index.min(), close.index.max(), freq="1min")).ffill()
    lc = np.log(close)
    hourly = lc[lc.index.minute == 0]                       # the price at each full hour
    df = pd.DataFrame(index=hourly.index)
    df["ret_1h"] = hourly - hourly.shift(1)
    df["ret_4h"] = hourly - hourly.shift(4)
    df["ret_12h"] = hourly - hourly.shift(12)
    df["vol_12h"] = hourly.diff().rolling(12).std(ddof=0)
    # Target: from 1 minute after the decision (order delay) until HORIZON minutes later
    df["fut"] = (lc.shift(-(1 + HORIZON)) - lc.shift(-1)).reindex(hourly.index)
    return df


def simulate(frame: pd.DataFrame, score_col: str) -> pd.Series:
    """The trader's decisions on `frame` (same choose() as live): every REBALANCE_EVERY minutes.
    Returns the daily result (market part removed, costs paid)."""
    step_hours = REBALANCE_EVERY // 60
    w_prev, rows, longs, shorts = {}, [], set(), set()
    for ts, g in frame[frame["ts"].dt.hour % step_hours == 0].groupby("ts"):
        if len(g) < 2 * N_SIDE:
            continue
        g = g.sort_values(score_col)
        longs, shorts = choose(list(g["coin"]), longs, shorts)
        w = {c: -GROSS / (2 * N_SIDE) for c in shorts}
        w.update({c: GROSS / (2 * N_SIDE) for c in longs})
        target = g.set_index("coin")["target"]
        turnover = sum(abs(w.get(c, 0) - w_prev.get(c, 0)) for c in set(w) | set(w_prev))
        rows.append({"ts": ts, "pnl": sum(wi * target[c] for c, wi in w.items()) - turnover * COST_PER_TRADE,
                     "turnover": turnover})
        w_prev = w
    sim = pd.DataFrame(rows).set_index("ts")
    print(f"    ({score_col}: on average {100 * sim['turnover'].mean():.0f}% of the account traded per decision)")
    return sim["pnl"].resample("1D").sum()


def report(name: str, daily: pd.Series) -> dict:
    score = daily.mean() / daily.std() if daily.std() > 0 else 0.0
    print(f"  {name:28s} avg/day {100 * daily.mean():+.3f}%   daily score {score:+.3f} "
          f"(~yearly Sharpe {score * np.sqrt(365):+.2f})   over {len(daily)} days")
    return {"avg_daily_%": round(100 * daily.mean(), 4), "daily_score": round(float(score), 4)}


def main() -> None:
    t0 = time.perf_counter()
    coins = sorted(p.stem for p in KLINES_DIR.glob("*.parquet") if p.stem not in EXCLUDE)
    data = pd.concat({c: load_coin(KLINES_DIR / f"{c}.parquet") for c in coins}, names=["coin", "ts"]).reset_index()
    data = data.dropna(subset=FEATURES)

    # Relative to the market: subtract the average over all coins at the same hour (same as make_relative)
    rel = FEATURES[:3]
    data[rel] = data[rel] - data.groupby("ts")[rel].transform("mean")
    data["target"] = data["fut"] - data.groupby("ts")["fut"].transform("mean")

    test_start = data["ts"].max().floor("D") - pd.Timedelta(days=TEST_DAYS)
    horizon = pd.Timedelta(minutes=HORIZON + 1)
    hist = data[data["ts"] < test_start - horizon].dropna(subset=["target"])   # targets must end before the test week
    valid_start = hist["ts"].min() + (hist["ts"].max() - hist["ts"].min()) * (1 - VALID_SHARE)
    train = hist[hist["ts"] < valid_start - horizon]
    valid = hist[hist["ts"] >= valid_start].copy()
    print(f"{len(coins)} coins | train {train['ts'].min():%Y-%m-%d} -> {valid_start:%Y-%m-%d} "
          f"| validation -> {test_start:%Y-%m-%d} | test week {test_start:%Y-%m-%d} + {TEST_DAYS} days (not used)")

    try:
        from lightgbm import LGBMRegressor
        model = LGBMRegressor(n_estimators=200, learning_rate=0.03, num_leaves=7, min_child_samples=200,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingRegressor
        model = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.03, max_leaf_nodes=7, min_samples_leaf=200)
    model.fit(train[FEATURES].to_numpy(), train["target"].to_numpy())

    valid["model"] = model.predict(valid[FEATURES].to_numpy())
    valid["fallback"] = -valid["ret_4h"]
    half = valid["ts"] < valid["ts"].min() + (valid["ts"].max() - valid["ts"].min()) / 2
    ics = [valid.loc[m, "model"].corr(valid.loc[m, "target"]) for m in (half, ~half)]
    print(f"\nValidation IC (model vs. next 4h relative return): 1st half {ics[0]:+.4f}, 2nd half {ics[1]:+.4f}"
          f"{'' if np.sign(ics[0]) == np.sign(ics[1]) else '   <- sign flips: not stable'}")
    print("Validation, simulated strategy after costs (market part removed):")
    res_model = report("model", simulate(valid, "model"))
    res_fallback = report("fallback rule (4h reversal)", simulate(valid, "fallback"))

    import joblib
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, WEIGHTS_DIR / "ranker.joblib")
    info = {"features": FEATURES, "horizon_min": HORIZON, "n_side": N_SIDE, "gross": GROSS,
            "train_period": [str(train["ts"].min()), str(valid_start)],
            "validation_period": [str(valid_start), str(test_start)],
            "validation_ic_halves": [round(float(x), 4) for x in ics],
            "validation_model": res_model, "validation_fallback": res_fallback}
    (WEIGHTS_DIR / "ranker_info.json").write_text(json.dumps(info, indent=2))
    print(f"\nSaved {WEIGHTS_DIR / 'ranker.joblib'} and ranker_info.json ({time.perf_counter() - t0:.0f}s)")
    print("If the model is not better than the fallback rule, delete ranker.joblib: the trader then uses the rule.")


if __name__ == "__main__":
    main()