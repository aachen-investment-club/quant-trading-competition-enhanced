import unittest
from src.features.feature_engineering import (
    StreamingFeatureExtractor,
    compute_technical_features,
    compute_target_labels,
    FEATURE_NAMES,
)


class TestFeatureEngineering(unittest.TestCase):
    def test_streaming_extractor_warmup(self):
        extractor = StreamingFeatureExtractor(max_history=50)
        self.assertFalse(extractor.has_enough_data("BTC", min_steps=10))

        for i in range(15):
            extractor.update("BTC", 100.0 + i, 50.0)

        self.assertTrue(extractor.has_enough_data("BTC", min_steps=10))
        feats = extractor.get_features("BTC")
        self.assertEqual(len(feats), len(FEATURE_NAMES))

    def test_returns_and_rsi_calculation(self):
        extractor = StreamingFeatureExtractor(max_history=50)
        # Monotonically increasing prices
        for i in range(25):
            extractor.update("BTC", 100.0 + i * 2, 50.0)

        feats = extractor.get_features("BTC")
        # return_1 should be positive
        self.assertGreater(feats[0], 0.0)
        # return_5 should be positive
        self.assertGreater(feats[1], 0.0)
        # RSI normalized should be > 0 (overbought trend)
        self.assertGreater(feats[5], 0.0)

    def test_target_labels(self):
        prices = [100.0, 100.5, 101.0, 102.0, 103.0, 105.0]
        labels = compute_target_labels(prices, forward_steps=2, threshold=0.005)
        self.assertEqual(len(labels), len(prices))
        # First step forward return is (101.0-100.0)/100 = 1% > 0.5% -> label +1
        self.assertEqual(labels[0], 1)


if __name__ == "__main__":
    unittest.main()
