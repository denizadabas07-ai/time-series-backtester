from datetime import date, timedelta
import unittest

from backtest import evaluate, forecast, load_series


class BacktestTests(unittest.TestCase):
    def test_periodic_series_beats_naive_at_first_horizon(self):
        result = evaluate(load_series("examples/daily.csv"), 14, 7, 3, 3)
        self.assertEqual(result["folds"], 4)
        score = result["per_horizon"]
        self.assertLess(score["seasonal_naive"][0]["mae"], score["naive"][0]["mae"])

    def test_first_fold_cannot_see_future(self):
        values = load_series("examples/daily.csv")
        result = evaluate(values, 14, 7, 3, 3)
        training = [qty for _, qty in values[:14]]
        self.assertEqual(result["origins"][0]["predictions"], forecast(training, 7, 3))
        self.assertEqual(result["origins"][0]["trained_through"], "2026-10-14")

    def test_wape_is_null_with_zero_actuals(self):
        rows = [(date(2026, 1, 1) + timedelta(days=i), 0) for i in range(10)]
        result = evaluate(rows, 5, 3, 2, 1)
        self.assertIsNone(result["per_horizon"]["moving_mean"][0]["wape"])
