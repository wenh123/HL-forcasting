import unittest

import numpy as np
import pandas as pd

from src.extension import build_data, distribution_check, origins
from src.revision_common import test_origins as reference_origins


class ExtensionTests(unittest.TestCase):
    def test_aligned_forecasts_reuse_the_original_training_scaler(self):
        for L, features in [(10, "geometric"), (60, "raw"), (90, "geometric")]:
            data = build_data(L, features)
            df = data["df"]
            scaler = data["sc"]
            old = scaler.x_scaler.mean_.copy()
            loader, bars, truth = origins(df, L, scaler, "2022-03-11", "2025-09-16")
            np.testing.assert_array_equal(old, scaler.x_scaler.mean_)
            reference = reference_origins(data)
            self.assertEqual(len(bars), 852)
            self.assertEqual(bars.Date.iloc[-1], pd.Timestamp("2025-08-04"))
            for k in ("dates", "b0", "aH", "aL", "aC"):
                np.testing.assert_array_equal(truth[k], reference[k][90-L:])
            np.testing.assert_array_equal(loader.dataset[0][0], data["ds_test"][90-L][0])

    def test_later_period_uses_history_and_stops_at_last_complete_target(self):
        data = build_data(10)
        df = data["df"].copy()
        first = df.Date.iloc[-31]
        loader, bars, truth = origins(df, 10, data["sc"], first, df.Date.iloc[-1])
        self.assertEqual(list(bars.Date), [first])
        self.assertEqual(truth["aC"][0, -1], df.Close.iloc[-1])
        df.loc[df.Date > first, "Close"] *= 2
        future, _, _ = origins(df, 10, data["sc"], first, df.Date.iloc[-1])
        np.testing.assert_array_equal(future.dataset[0][0], loader.dataset[0][0])

    def test_distributions_exclude_entry_and_include_exit(self):
        bars = pd.DataFrame(dict(Close=[100., 100., 100., 100.], Dividend=[4., 2., 1., 3.]))
        trades = pd.DataFrame([dict(entry_idx=1, exit_idx=2, entry_price=100., exit_price=100.)])
        returned, held = distribution_check(bars, trades)
        self.assertAlmostEqual(held, 6.)
        self.assertAlmostEqual(returned, 100 * (100.995 / 100.005 - 1))
        self.assertEqual(distribution_check(bars, trades.iloc[:0])[0], 0.)


class PairedTests(unittest.TestCase):
    def test_resample_the_same_dates_for_all_seeds(self):
        from src.summarize_extension import paired_portfolios
        a = np.array([[-.1, 0., 0., .1], [.1, -.2, 0., 0.]])
        b = a[::-1]
        intervals = paired_portfolios(a, b, block=2, draws=40)
        np.testing.assert_allclose(intervals, 0., atol=1e-12)
        inactive = np.zeros_like(a)
        result = paired_portfolios(a, inactive, block=2, draws=40)
        self.assertAlmostEqual(result[1, 0], 15.)
        self.assertAlmostEqual(result[0, 0], -6.5)

    def test_misaligned_portfolios_fail(self):
        from src.summarize_extension import paired_portfolios
        with self.assertRaises(ValueError):
            paired_portfolios(np.ones((2, 15)), np.ones((1, 15)), block=5, draws=2)


class ExitTests(unittest.TestCase):
    def test_matched_exits_wait_until_the_next_filter_entry(self):
        from src.extension_diagnostics import matched_exits
        n = 72
        df = pd.DataFrame(dict(Date=pd.date_range("2025-01-01", periods=n),
                               High=110., Low=99., Close=100., Open=100., ATR=7.))
        path = np.stack([np.linspace(101, 105, 30), np.full(30, 95.)], axis=1)
        pairs = matched_exits(df, np.tile(path, (n, 1, 1)))
        self.assertEqual(len(pairs), 3)
        self.assertEqual(pairs.predicted_exit.iloc[0], df.Date.iloc[4])
        self.assertEqual(pairs.atr_exit.iloc[0], df.Date.iloc[30])
        self.assertEqual(pairs.entry.iloc[1], df.Date.iloc[32])
        self.assertEqual(pairs.planned.iloc[-1], df.Date.iloc[-1])
