import unittest
from src.Engine import (
    calculate_sharpe_ratio,
    calculate_sortino_ratio,
    calculate_max_drawdown,
    calculate_excess_return_score,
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

    def test_excess_return_score_formula(self):
        """
        Tests the primary evaluation metric:
            Score = average(x_d) / std(x_d)
            x_d = R_d - n_d * M_d
        """
        snapshots = [
            # Day 1: R_1 = (102-100)/100 = 0.02, n_1 = 0.5, M_1 = (102-100)/100 = 0.02
            # x_1 = 0.02 - 0.5 * 0.02 = 0.01
            {"day": "2027-01-01", "nav": 100.0, "net_position_share": 0.5, "prices": {"BTC": 100.0}},
            {"day": "2027-01-01", "nav": 102.0, "net_position_share": 0.5, "prices": {"BTC": 102.0}},
            # Day 2: R_2 = (105.06-102)/102 = 0.03, n_2 = 0.5, M_2 = (104.04-102)/102 = 0.02
            # x_2 = 0.03 - 0.5 * 0.02 = 0.02
            {"day": "2027-01-02", "nav": 102.0, "net_position_share": 0.5, "prices": {"BTC": 102.0}},
            {"day": "2027-01-02", "nav": 105.06, "net_position_share": 0.5, "prices": {"BTC": 104.04}},
        ]
        res = calculate_excess_return_score(snapshots)
        # avg(x) = (0.01 + 0.02) / 2 = 0.015
        self.assertAlmostEqual(res["avg_daily_excess_return"], 0.015, delta=1e-5)
        # std(x) with ddof=1: sqrt((0.01-0.015)^2 + (0.02-0.015)^2) = sqrt(0.00005) ~ 0.007071
        self.assertAlmostEqual(res["std_daily_excess_return"], 0.007071, delta=1e-5)
        # score = 0.015 / 0.007071 ~ 2.1213
        self.assertAlmostEqual(res["score"], 2.1213, delta=1e-3)
        self.assertEqual(res["live_days_count"], 2)

    def test_engine_run(self):
        universe = ["BTC"]
        batches = [
            [{"id": "BTC", "price": 100.0, "timestep": "2027-01-01T00:00:00Z"}],
            [{"id": "BTC", "price": 105.0, "timestep": "2027-01-01T12:00:00Z"}],
            [{"id": "BTC", "price": 110.0, "timestep": "2027-01-02T00:00:00Z"}],
            [{"id": "BTC", "price": 115.0, "timestep": "2027-01-02T12:00:00Z"}],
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
            fee_rate=0.0005,
            default_spread=0.0002,
        )
        res = engine.run()
        self.assertIn("score", res)
        self.assertIn("sharpe_ratio", res)
        self.assertIn("final_nav", res)
        self.assertGreater(res["final_nav"], 10000.0)
        self.assertGreater(res["final_nav"], 10000.0)


if __name__ == "__main__":
    unittest.main()
