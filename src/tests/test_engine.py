import unittest
from src.Engine import (
    calculate_sharpe_ratio,
    calculate_sortino_ratio,
    calculate_max_drawdown,
    compute_all_metrics,
    Engine,
)
from src.pricing.Market import Market
from src.pricing.Portfolio import Portfolio


class TestEngineMetrics(unittest.TestCase):
    def test_sharpe_ratio_positive(self):
        # Steadily increasing NAV
        nav = [100.0, 101.0, 102.0, 103.0, 104.0, 105.0]
        sharpe = calculate_sharpe_ratio(nav, periods_per_year=252)
        self.assertGreater(sharpe, 0.0)

    def test_sharpe_ratio_flat(self):
        # Flat NAV (no volatility, no return)
        nav = [100.0, 100.0, 100.0, 100.0]
        sharpe = calculate_sharpe_ratio(nav)
        self.assertEqual(sharpe, 0.0)

    def test_max_drawdown(self):
        # Peak at 120, trough at 90 -> (120-90)/120 = 25%
        nav = [100.0, 120.0, 110.0, 90.0, 100.0]
        dd = calculate_max_drawdown(nav)
        self.assertAlmostEqual(dd, 0.25, delta=1e-4)

    def test_sortino_ratio(self):
        nav = [100.0, 105.0, 103.0, 108.0, 107.0, 112.0]
        sortino = calculate_sortino_ratio(nav, periods_per_year=252)
        self.assertGreater(sortino, 0.0)

    def test_engine_run(self):
        universe = ["BTC"]
        batches = [
            [{"id": "BTC", "price": 100.0, "timestep": 1}],
            [{"id": "BTC", "price": 105.0, "timestep": 2}],
            [{"id": "BTC", "price": 110.0, "timestep": 3}],
        ]

        class DummyTrader:
            def __init__(self, u):
                self.u = u

            def on_quote(self, market, portfolio):
                portfolio.buy("BTC", 10)

        engine = Engine(
            universe=universe,
            data_batches=batches,
            strategy_builder=lambda u: DummyTrader(u),
            initial_cash=10000.0,
        )
        res = engine.run()
        self.assertIn("sharpe_ratio", res)
        self.assertIn("final_nav", res)
        self.assertGreater(res["final_nav"], 10000.0)


if __name__ == "__main__":
    unittest.main()
