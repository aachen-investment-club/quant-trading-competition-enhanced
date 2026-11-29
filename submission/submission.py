from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

try:
    from pricing.Market import Market
    from pricing.Portfolio import Portfolio
    from pricing.BaseStrategy import BaseStrategy
except ImportError:
    from src.pricing.Market import Market
    from src.pricing.Portfolio import Portfolio
    from src.pricing.BaseStrategy import BaseStrategy

try:
    from features.feature_engineering import StreamingFeatureExtractor, FEATURE_NAMES
except ImportError:
    from src.features.feature_engineering import StreamingFeatureExtractor, FEATURE_NAMES

logger = logging.getLogger("local_eval")


class MLTrader(BaseStrategy):
    """
    ML-Driven Trading Strategy.
    Loads trained model weights from the submission weights/ folder and
    uses real-time streaming feature extraction to generate trade signals.
    Dynamically sizes positions by target notional value.
    """

    def __init__(
        self,
        universe: list[str] | None = None,
        model_dir: str | Path | None = None,
    ) -> None:
        super().__init__(universe=universe, model_dir=model_dir)
        self.feature_extractor = StreamingFeatureExtractor(max_history=120)
        # Position sizing target per product (in USD)
        self.target_position_notional = 20000.0
        self.min_warmup_steps = 20

    def load_model(self) -> None:
        """Loads trained model weights from weights/ directory."""
        if not self.model_dir:
            self.model_dir = Path(__file__).resolve().parent / "weights"

        self.model_dir = Path(self.model_dir)

        # 1. Try loading joblib (LightGBM or Scikit-Learn)
        joblib_path = self.model_dir / "model.joblib"
        if joblib_path.exists():
            try:
                import joblib
                self.model = joblib.load(joblib_path)
                logger.info(f"Loaded ML model from {joblib_path}")
                return
            except Exception as e:
                logger.warning(f"Could not load {joblib_path}: {e}")

        # 2. Try loading JSON model weights
        json_path = self.model_dir / "model.json"
        if json_path.exists():
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.model = data
                logger.info(f"Loaded JSON model weights from {json_path}")
                return
            except Exception as e:
                logger.warning(f"Could not load {json_path}: {e}")

        # 3. Try ONNX runtime
        onnx_path = self.model_dir / "model.onnx"
        if onnx_path.exists():
            try:
                import onnxruntime as ort
                self.model = ort.InferenceSession(str(onnx_path))
                logger.info(f"Loaded ONNX model from {onnx_path}")
                return
            except Exception as e:
                logger.warning(f"Could not load ONNX model: {e}")

        logger.info("No external weights found. Using built-in momentum fallback logic.")
        self.model = None

    def predict_signal(self, product: str) -> int:
        """
        Runs model inference on latest streaming features.
        Returns:
            +1: Long / Buy signal
            -1: Short / Sell signal
             0: Neutral / Hold
        """
        feats = self.feature_extractor.get_features(product)

        # Case A: Dictionary weights
        if isinstance(self.model, dict):
            weights = self.model.get("weights", [])
            bias = self.model.get("bias", 0.0)
            score = bias + sum(w * x for w, x in zip(weights, feats))
            if score > 0.05:
                return 1
            elif score < -0.05:
                return -1
            return 0

        # Case B: Scikit-learn / LightGBM model
        if hasattr(self.model, "predict"):
            try:
                pred = self.model.predict([feats])[0]
                if pred == 2:
                    return 1
                elif pred == 0:
                    return -1
                return int(pred)
            except Exception:
                pass

        # Case C: Fallback momentum rule if no model loaded
        ret_5 = feats[1]
        ma_ratio = feats[3]
        if ret_5 > 0.002 and ma_ratio > 0.0005:
            return 1
        elif ret_5 < -0.002 and ma_ratio < -0.0005:
            return -1
        return 0

    def on_quote(self, market: Market, portfolio: Portfolio) -> None:
        """Called once per timestep across all products."""
        active_products = self.universe if self.universe else list(market.quotes.keys())

        for product in active_products:
            quote = market.get_quote(product)
            if not quote:
                continue

            price = float(quote.get("price", 0.0))
            if price <= 0:
                continue

            vol = float(quote.get("data", {}).get("volume", 0.0)) if isinstance(quote.get("data"), dict) else 0.0
            self.feature_extractor.update(product, price, vol)

            if not self.feature_extractor.has_enough_data(product, min_steps=self.min_warmup_steps):
                continue

            # Generate ML signal
            signal = self.predict_signal(product)
            current_pos = portfolio.positions.get(product, 0)
            target_qty = max(1, int(self.target_position_notional / price))

            # Execution logic:
            # Signal +1 (BUY): Enter or maintain long position
            if signal > 0 and current_pos <= 0:
                qty_to_buy = target_qty + abs(current_pos)
                portfolio.buy(product, qty_to_buy)

            # Signal -1 (SELL): Enter or maintain short position
            elif signal < 0 and current_pos >= 0:
                qty_to_sell = target_qty + abs(current_pos)
                portfolio.sell(product, qty_to_sell)


def build_trader(universe: list[str] | None = None, model_dir: str | Path | None = None) -> MLTrader:
    """
    Factory function required by the evaluator harness.
    Builds and returns the configured trader strategy.
    """
    if universe is None:
        universe = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
    return MLTrader(universe=universe, model_dir=model_dir)
