import unittest

import torch

from src.model import DecoderOnlyTSModel, OrderedReturns
from src.walk_forward import fold_data, H, L


class OrderedTests(unittest.TestCase):
    def test_extreme_values_and_gradients(self):
        mean = torch.tensor([.008, -.009, .0002])
        std = torch.tensor([.012, .014, .015])
        head = OrderedReturns(mean, std)
        z = torch.tensor([[1000., -1000., -1000.], [-1000., 1000., 1000.],
                          [.1, -.2, .3]], requires_grad=True)
        pred = head(z)
        h, l, c = (pred * std + mean + 1).unbind(-1)
        self.assertTrue(((h >= c) & (c >= l) & (l > 0)).all())
        pred.square().sum().backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertTrue((z.grad[-1].abs() > 0).all())

    def test_teacher_forcing_and_recursive_decoding_use_same_head(self):
        model = DecoderOnlyTSModel(d_model=16, nhead=2, num_layers=1, d_ff=32)
        model.out = torch.nn.Sequential(model.out, OrderedReturns(
            torch.tensor([.008, -.009, .0002]), torch.tensor([.012, .014, .015])))
        model.eval()
        x = torch.randn(2, 10, 5)
        predicted = model.predict(x, 5)
        torch.testing.assert_close(model(x, predicted), predicted, rtol=1e-4, atol=1e-5)

    def test_seven_disjoint_folds(self):
        for year in range(2012, 2026, 2):
            d = fold_data(year)
            self.assertEqual(d["train_df"].Date.max().year, year-3)
            self.assertEqual(d["val_df"].Date.min().year, year-2)
            self.assertEqual(d["val_df"].Date.max().year, year-1)
            self.assertEqual(d["sc"].x_scaler.n_samples_seen_, len(d["train_df"]))
            for index in ("train", "val"):
                ds = d["ds_"+index]
                self.assertEqual(ds.indices[-1]+H, len(ds.X)-1)
                self.assertEqual(ds.indices[0], L-1)


class EnsembleTests(unittest.TestCase):
    def test_three_member_vote_and_median_screen(self):
        import numpy as np
        from src.walk_score import ensembles, vote_mask
        prices = np.array([[[101., 103.]], [[99., 98.]], [[100., 100.]]])
        valid = np.repeat(prices[None], 5, axis=0)
        valid[:2, 1, 0, 1] = 100.
        for count, expected in ((2, True), (3, False)):
            valid[:count, 1, 0, 1] = 100.
            paths = ensembles(valid)
            self.assertEqual(paths["mean"].shape, (3, 1, 2))
            self.assertEqual(bool(vote_mask(valid, np.array([100.]))[0]), expected)
            for h, l, c in paths.values():
                self.assertTrue(((h >= c) & (l <= c)).all())

    def test_ineligible_origin_is_skipped_even_with_favorable_fill(self):
        import numpy as np
        import pandas as pd
        from src.backtest import backtest_plan_predhl_pure
        bars = pd.DataFrame(dict(Date=pd.date_range("2020-01-01", periods=4),
                                 Open=100., High=100., Low=100., Close=100.))
        paths = np.array([[[101., 99.], [103., 97.], [105., 96.]]])
        params = dict(hold=3, mode="sell_at_peak")
        self.assertEqual(len(backtest_plan_predhl_pure(bars, paths, **params)), 1)
        self.assertTrue(backtest_plan_predhl_pure(bars, paths, eligible=[False], **params).empty)

    def test_selection_uses_validation_mae(self):
        from src.walk_score import choose_pool
        self.assertEqual(choose_pool({"median": 1.01, "mean": 1.00}), "mean")
        self.assertEqual(choose_pool({"mean": 1.00, "median": 1.00}), "median")


class FoldContrastTests(unittest.TestCase):
    def test_shared_dates_cancel_identical_strategies(self):
        import numpy as np
        import pandas as pd
        from src.walk_summary import effects, SEEDS
        same = np.linspace(1., 2., 10)
        loss = pd.DataFrame({name: same for name in [
            "persistence", "soft_median", "plain_median", "hard_median", "hard_mean",
            *(f"hard_{seed}" for seed in SEEDS)]})
        loss["origin_close"] = 100.
        r = np.linspace(-.04, .04, 9)
        portfolios = pd.DataFrame(dict(hard_median_predicted=r, hard_median_atr=r))
        point, draws = effects(loss, portfolios, 2012, 3, 25)
        np.testing.assert_allclose(point, 0, atol=1e-10)
        np.testing.assert_allclose(draws, 0, atol=1e-10)

    def test_ensemble_differs_from_average_member_error(self):
        import numpy as np
        from src.walk_score import ensembles, loss_series
        from src.walk_summary import SEEDS
        truth = dict(aH=np.array([[102.]]), aL=np.array([[98.]]))
        members = np.array([[[[102.+s]], [[98.+s]], [[100.+s]]]
                            for s in range(-(len(SEEDS)//2), len(SEEDS)//2+1)])
        errors = [loss_series(x, truth).item() for x in members]
        self.assertAlmostEqual(np.mean(errors), 1.2)
        self.assertEqual(loss_series(ensembles(members)["median"], truth).item(), 0.)

    def test_fold_selection_is_lexicographic(self):
        from src.walk_forward import select_soft
        rows = [dict(kind="soft05", LER_raw_pct=1., AvgHL_MAE=1.),
                dict(kind="soft20", LER_raw_pct=0., AvgHL_MAE=2.)]
        self.assertEqual(select_soft(rows), "soft20")
        rows[0]["LER_raw_pct"] = 0.
        self.assertEqual(select_soft(rows), "soft05")
        rows[1]["AvgHL_MAE"] = 1.
        self.assertEqual(select_soft(list(reversed(rows))), "soft05")
