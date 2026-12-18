"""Checks using only synthetic arrays. No downloads, licensed files or fits."""

import unittest

import numpy as np
import pandas as pd

from src.backtest import block_indices
from src.diagnostic_summary import benchmark, bootstrap, contrasts
from src.diagnostics import FUNDS, fix, replay


class DiagnosticsTests(unittest.TestCase):
    def test_repair_bound_and_feedback_shortcut(self):
        p = np.array([[[8.0, 11.0]], [[12.0, 9.0]], [[10.0, 10.0]]])
        fixed = fix(p)
        np.testing.assert_array_equal(fixed[2], p[2])
        np.testing.assert_array_equal(fix(fixed), fixed)
        actual = np.array([[[12.0, 12.0]], [[8.0, 8.0]]])
        change = abs(abs(fixed[:2] - actual).mean(0) - abs(p[:2] - actual).mean(0))
        self.assertTrue((change <= abs(fixed[:2] - p[:2]).mean(0)).all())
        feedback, control, affected, _, _ = replay(fixed, None, None, None, None, "plain")
        self.assertEqual(affected, 0)
        np.testing.assert_array_equal(feedback, control)

    def test_table5_equal_folds_and_midpoint_bound(self):
        rows = []
        for i, symbol in enumerate(FUNDS):
            for bias in [1.0, 3.0]:
                for model in ["hard", "ridge", "persistence", "historical"]:
                    a = bias + (100 if i == 0 else i)
                    gap = 5.0
                    loss = (abs(a + gap) + abs(a - gap)) / 2
                    rows.append(
                        dict(symbol=symbol, model=model, loss=loss, mid=a, excess=max(0, gap - a))
                    )
        table = benchmark(pd.DataFrame(rows))
        self.assertEqual(table.loc["extra", "midpoint"], 4.0)
        self.assertEqual(table.loc["SPY", "ceiling"], 0.0)
        self.assertAlmostEqual(table.loc["extra", "ceiling"], 7 / 6)

    def test_bootstrap_matches_date_indexing(self):
        values = np.arange(26).reshape(13, 2)
        idx = block_indices(13, 5, 40, seed=2012)
        np.testing.assert_allclose(bootstrap(values, 5, 2012, 40), values[idx].mean(1))

    def test_contrast_direction(self):
        models = [
            "hard",
            "soft",
            "plain",
            "historical",
            "persistence",
            "ridge",
            "hard_mean",
            "soft_feedback",
            "plain_feedback",
        ]
        data = {m + k: [0.0] for m in models for k in ("", "_width", "_first", "_last")}
        for head in ("soft", "plain"):
            data[head + "_after"] = [1.0]
            data[head + "_paired"] = [2.0]
        data["hard_width"] = [3.0]
        row = contrasts(pd.DataFrame(data)).iloc[0]
        self.assertEqual(row["hard-historical_width"], 3.0)
        self.assertEqual(row["soft_feedback-paired"], -2.0)
        self.assertEqual(row["plain_after-raw"], 1.0)
