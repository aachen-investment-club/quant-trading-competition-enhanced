"""
feature_engineering.py

Provides feature extraction for both offline model training (on historical DataFrames)
and streaming real-time inference (inside on_quote backtest/eval loop).
"""

from __future__ import annotations
import math
from collections import deque
from typing import Any

FEATURE_NAMES = [
    "return_1",
    "return_5",
    "return_15",
    "ma_ratio_5_15",
    "ma_ratio_5_50",
    "rsi_14",
    "volatility_20",
    "volume_ratio_15",
]


def _compute_rsi_from_list(prices: list[float], window: int = 14) -> float:
    """Calculate RSI on a list of historical prices using standard Wilder's/simple smoothing."""
    if len(prices) <= window:
        return 50.0  # Neutral midpoint default

    gains = []
    losses = []
    for i in range(1, len(prices)):
        delta = prices[i] - prices[i - 1]
        if delta >= 0:
            gains.append(delta)
            losses.append(0.0)
        else:
            gains.append(0.0)
            losses.append(abs(delta))

    recent_gains = gains[-window:]
    recent_losses = losses[-window:]
    avg_gain = sum(recent_gains) / window
    avg_loss = sum(recent_losses) / window

    if avg_loss == 0.0:
        return 100.0 if avg_gain > 0 else 50.0

    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def _compute_volatility_from_list(prices: list[float], window: int = 20) -> float:
    """Calculate rolling standard deviation of 1-step returns."""
    if len(prices) < window + 1:
        return 0.0

    slice_prices = prices[-(window + 1):]
    returns = []
    for i in range(1, len(slice_prices)):
        p0 = slice_prices[i - 1]
        p1 = slice_prices[i]
        if p0 > 0:
            returns.append((p1 - p0) / p0)
        else:
            returns.append(0.0)

    if not returns:
        return 0.0

    mean_ret = sum(returns) / len(returns)
    variance = sum((r - mean_ret) ** 2 for r in returns) / len(returns)
    return math.sqrt(variance)


class StreamingFeatureExtractor:
    """
    Maintains a rolling buffer of quotes for each product and generates
    real-time technical features identical to offline training features.
    """

    def __init__(self, max_history: int = 120) -> None:
        self.max_history = max_history
        self.prices: dict[str, deque[float]] = {}
        self.volumes: dict[str, deque[float]] = {}

    def update(self, product: str, price: float, volume: float = 0.0) -> None:
        """Add the latest price and volume for a product."""
        if product not in self.prices:
            self.prices[product] = deque(maxlen=self.max_history)
            self.volumes[product] = deque(maxlen=self.max_history)

        self.prices[product].append(float(price))
        self.volumes[product].append(float(volume))

    def has_enough_data(self, product: str, min_steps: int = 50) -> bool:
        """Check if buffer has accumulated sufficient bars for feature extraction."""
        return product in self.prices and len(self.prices[product]) >= min_steps

    def get_features(self, product: str) -> list[float]:
        """
        Compute feature vector for `product` matching FEATURE_NAMES order:
        [return_1, return_5, return_15, ma_ratio_5_15, ma_ratio_5_50, rsi_14, volatility_20, volume_ratio_15]
        """
        if product not in self.prices or len(self.prices[product]) < 2:
            return [0.0] * len(FEATURE_NAMES)

        p = list(self.prices[product])
        v = list(self.volumes[product])
        n = len(p)
        curr_p = p[-1]

        # Multi-period returns
        ret_1 = (curr_p - p[-2]) / p[-2] if n >= 2 and p[-2] > 0 else 0.0
        ret_5 = (curr_p - p[-6]) / p[-6] if n >= 6 and p[-6] > 0 else 0.0
        ret_15 = (curr_p - p[-16]) / p[-16] if n >= 16 and p[-16] > 0 else 0.0

        # Moving average ratios
        ma_5 = sum(p[-min(5, n):]) / min(5, n)
        ma_15 = sum(p[-min(15, n):]) / min(15, n)
        ma_50 = sum(p[-min(50, n):]) / min(50, n)

        ma_ratio_5_15 = (ma_5 / ma_15 - 1.0) if ma_15 > 0 else 0.0
        ma_ratio_5_50 = (ma_5 / ma_50 - 1.0) if ma_50 > 0 else 0.0

        # RSI & Volatility
        rsi = (_compute_rsi_from_list(p, window=14) - 50.0) / 50.0  # Normalized to [-1, 1]
        vol = _compute_volatility_from_list(p, window=20)

        # Volume ratio
        vol_slice_15 = v[-min(15, len(v)):]
        curr_v = v[-1] if v else 0.0
        avg_v = (sum(vol_slice_15) / len(vol_slice_15)) if vol_slice_15 else 1.0
        volume_ratio = (curr_v / (avg_v + 1e-6)) - 1.0

        return [
            ret_1,
            ret_5,
            ret_15,
            ma_ratio_5_15,
            ma_ratio_5_50,
            rsi,
            vol,
            volume_ratio,
        ]


def compute_technical_features(df_or_dicts: Any) -> Any:
    """
    Offline batch computation of technical features.
    Accepts a pandas DataFrame with columns ['price', 'volume'] (and optional 'product_id'),
    or a list of dictionary quotes. Returns a DataFrame or dict of feature arrays.
    """
    try:
        import pandas as pd
        import numpy as np

        if isinstance(df_or_dicts, pd.DataFrame):
            df = df_or_dicts.copy()
            close = df["price"] if "price" in df.columns else df["close"]
            vol = df["volume"] if "volume" in df.columns else pd.Series(1.0, index=df.index)

            # Returns
            df["return_1"] = close.pct_change(1).fillna(0.0)
            df["return_5"] = close.pct_change(5).fillna(0.0)
            df["return_15"] = close.pct_change(15).fillna(0.0)

            # Moving averages
            ma5 = close.rolling(5, min_periods=1).mean()
            ma15 = close.rolling(15, min_periods=1).mean()
            ma50 = close.rolling(50, min_periods=1).mean()

            df["ma_ratio_5_15"] = (ma5 / ma15 - 1.0).fillna(0.0)
            df["ma_ratio_5_50"] = (ma5 / ma50 - 1.0).fillna(0.0)

            # RSI 14
            delta = close.diff()
            gain = delta.clip(lower=0)
            loss = -delta.clip(upper=0)
            avg_gain = gain.rolling(14, min_periods=1).mean()
            avg_loss = loss.rolling(14, min_periods=1).mean()
            rs = avg_gain / (avg_loss + 1e-9)
            raw_rsi = 100 - (100 / (1 + rs))
            df["rsi_14"] = ((raw_rsi - 50.0) / 50.0).fillna(0.0)

            # Volatility 20
            df["volatility_20"] = df["return_1"].rolling(20, min_periods=1).std().fillna(0.0)

            # Volume ratio 15
            vol_ma15 = vol.rolling(15, min_periods=1).mean()
            df["volume_ratio_15"] = (vol / (vol_ma15 + 1e-6) - 1.0).fillna(0.0)

            return df
    except ImportError:
        pass

    # Fallback if pandas is not installed (e.g. standard library testing)
    extractor = StreamingFeatureExtractor()
    results = []
    for item in df_or_dicts:
        p = item.get("price", item.get("close", 0.0))
        v = item.get("volume", 0.0)
        prod = item.get("product_id", item.get("id", "ASSET"))
        extractor.update(prod, p, v)
        feats = extractor.get_features(prod)
        row = dict(zip(FEATURE_NAMES, feats))
        row["price"] = p
        row["volume"] = v
        results.append(row)
    return results


def compute_target_labels(
    prices: list[float] | Any,
    forward_steps: int = 5,
    threshold: float = 0.0005,
) -> list[int]:
    """
    Generate target classification labels (+1 for Long, -1 for Short, 0 for Flat/Neutral)
    based on forward return over `forward_steps` timesteps.
    """
    labels = []
    n = len(prices)
    for i in range(n):
        if i + forward_steps < n:
            curr_p = prices[i]
            future_p = prices[i + forward_steps]
            if curr_p > 0:
                ret = (future_p - curr_p) / curr_p
                if ret > threshold:
                    labels.append(1)
                elif ret < -threshold:
                    labels.append(-1)
                else:
                    labels.append(0)
            else:
                labels.append(0)
        else:
            labels.append(0)
    return labels
