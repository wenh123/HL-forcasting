import unittest
from unittest.mock import patch

import pandas as pd

from src.walk_forward import fold_data, verify_fit


class AssetTests(unittest.TestCase):
    def test_asset_history_and_future_isolation(self):
        dates = pd.bdate_range('2008-01-01', '2014-01-01')
        frame = pd.DataFrame(dict(Date=dates, Open=99., High=110., Low=89.,
                                  Close=100., Volume=1000, Dividend=1.))
        with patch("src.walk_forward.read_daily", return_value=frame) as read:
            original = fold_data(2012, "GLD", "market")
            read.assert_called_once_with("market", "GLD")
            frame.loc[dates.year >= 2012, 'High'] = 900.
            changed = fold_data(2012, "GLD", "market")
        self.assertEqual(original["train_df"].Date.min(), dates[1])
        self.assertEqual(original["val_df"].Date.max().year, 2011)
        self.assertNotIn("Dividend", original["df"])
        for part in ("train_df", "val_df"):
            pd.testing.assert_frame_equal(original[part], changed[part])

    def test_checkpoint_identity(self):
        info = {"year": 2012, "kind": "hard", "seed": 42}
        verify_fit(info, "SPY", 2012, "hard", 42)
        with self.assertRaises(ValueError):
            verify_fit(info, "QQQ", 2012, "hard", 42)
        with self.assertRaises(ValueError):
            verify_fit(dict(info, symbol="GLD"), "IWM", 2012, "hard", 42)

    def test_market_required(self):
        with self.assertRaises(ValueError):
            fold_data(2012, "QQQ")


class PanelTests(unittest.TestCase):
    def test_same_dates_for_all_symbols(self):
        from src.walk_panel import panel_effects
        from src.walk_forward import SEEDS
        import numpy as np

        dates = pd.bdate_range('2012-01-03', periods=10)
        loss = pd.DataFrame({k: 2. for k in ("hard_mean", "plain_median", "soft_median",
                            "persistence", *(f"hard_{s}" for s in SEEDS))}, index=dates)
        loss["origin_close"] = 100.
        daily = pd.DataFrame({"hard_median_predicted": 0., "hard_median_atr": 0.}, index=dates[1:])
        delta = np.linspace(-1., 1., 10)
        samples = [(loss.assign(hard_median=2. + sign * delta), daily) for sign in (1, -1, 0)]
        point, draws = panel_effects(samples, 2012, 3, 32)
        np.testing.assert_allclose(point, 0., atol=1e-12)
        np.testing.assert_allclose(draws, 0., atol=1e-12)
        samples[2] = (loss.iloc[::-1], daily)
        with self.assertRaises(ValueError):
            panel_effects(samples, 2012, 3, 32)
