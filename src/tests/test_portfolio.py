import unittest
import logging

from src.pricing.Market import Market
from src.pricing.Portfolio import Portfolio

# Suppress expected warning logs during testing
logging.getLogger("local_eval").setLevel(logging.ERROR)


class TestPortfolio(unittest.TestCase):
    def setUp(self):
        self.market = Market(["AAPL", "TSLA"])
        self.market.update({"id": "AAPL", "price": 100.0, "timestep": 1})
        self.market.update({"id": "TSLA", "price": 200.0, "timestep": 1})
        # Zero fees/spread for pure leverage limit tests
        self.portfolio = Portfolio(cash=10000.0, market=self.market, leverage_limit=2.0, fee_rate=0.0, default_spread=0.0)

    def test_buy_within_leverage(self):
        """Buying within leverage limit should succeed."""
        result = self.portfolio.buy("AAPL", 100)  # cost = 10,000
        self.assertTrue(result)
        summary = self.portfolio.summary()
        self.assertLessEqual(summary["leverage"], self.portfolio.leverage_limit)
        self.assertEqual(summary["cash"], 0.0)
        self.assertEqual(summary["positions"]["AAPL"], 100)

    def test_buy_exceed_leverage(self):
        """Buying too much should fail due to leverage restriction."""
        self.assertTrue(self.portfolio.buy("AAPL", 100))
        result = self.portfolio.buy("AAPL", 150)  # would exceed 2x leverage
        self.assertFalse(result)
        self.assertEqual(self.portfolio.positions["AAPL"], 100)

    def test_short_within_leverage(self):
        """Short selling within leverage limit should succeed."""
        result = self.portfolio.sell("AAPL", 100)  # short 100 shares at 100
        self.assertTrue(result)
        summary = self.portfolio.summary()
        self.assertLessEqual(summary["leverage"], self.portfolio.leverage_limit)
        self.assertEqual(summary["positions"]["AAPL"], -100)
        self.assertAlmostEqual(summary["cash"], 20000.0, delta=1e-3)

    def test_short_exceed_leverage(self):
        """Short selling too much should fail due to leverage limit."""
        result = self.portfolio.sell("AAPL", 300)  # short 300 shares -> leverage > 2x
        self.assertFalse(result)
        self.assertTrue("AAPL" not in self.portfolio.positions or self.portfolio.positions["AAPL"] == 0)

    def test_combined_long_short_two_products(self):
        """Test combined long and short positions across two products."""
        self.assertTrue(self.portfolio.buy("AAPL", 50))  # cost = 5,000
        self.assertTrue(self.portfolio.sell("TSLA", 40))  # proceeds = 8,000
        # Gross = 5,000 + 8,000 = 13,000; NAV = 10,000; Leverage = 1.3x <= 2x
        self.assertLessEqual(self.portfolio._leverage(), 2.0)
        # Attempt to buy more AAPL to exceed leverage
        result = self.portfolio.buy("AAPL", 80)
        self.assertFalse(result)

    def test_fee_calculation(self):
        """Test Binance fee (0.05% without BNB discount) + spread deduction."""
        portfolio = Portfolio(
            cash=10000.0,
            market=self.market,
            leverage_limit=2.0,
            fee_rate=0.0005,        # 0.05% Binance fee
            default_spread=0.0002,  # 2 bps spread (0.01% half-spread per leg)
        )
        # Buy 50 AAPL @ 100 -> Cost = 5000
        # Binance Fee (0.05%) = 5000 * 0.0005 = 2.50
        # Half-spread cost (0.01%) = 5000 * 0.0001 = 0.50
        # Total cost = 3.00
        self.assertTrue(portfolio.buy("AAPL", 50))
        self.assertAlmostEqual(portfolio.cash, 4997.0, delta=1e-3)
        self.assertAlmostEqual(portfolio.total_fees, 2.50, delta=1e-3)
        self.assertAlmostEqual(portfolio.total_spread_costs, 0.50, delta=1e-3)
        summary = portfolio.summary()
        self.assertAlmostEqual(summary["total_trade_costs"], 3.00, delta=1e-3)
        self.assertEqual(portfolio.trade_count, 1)


if __name__ == "__main__":
    unittest.main()
