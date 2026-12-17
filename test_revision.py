import unittest

import numpy as np
import pandas as pd
import torch

from src.backtest import backtest_plan_predhl_pure, collect_summary
from src.model import DecoderOnlyTSModel


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.bars = pd.DataFrame(dict(
            Date=pd.date_range('2020-01-01', periods=6),
            Open=[100]*6, High=[100,101,101,101,108,100],
            Low=[100,100,99,99,100,100], Close=[100]*6))
        self.path = np.array([[[102,97],[105,98],[104,97],[103,98],[103,97]]], dtype=float)

    def trades(self, mode='sell_at_peak', **kw):
        return backtest_plan_predhl_pure(self.bars, self.path, 5, mode=mode, **kw)

    def test_irrevocable_close_order(self):
        first = self.trades().iloc[0]
        self.bars.loc[1,['Close','High']] = 106
        second = self.trades().iloc[0]
        self.assertEqual(first.entry_idx, second.entry_idx)
        self.assertEqual(second.entry_price, 106)
        self.assertEqual(first.pred_tp_price, second.pred_tp_price)

    def test_no_triggers_after_planned_exit(self):
        for start in (1,3):
            t = self.trades(min_hold_days=start).iloc[0]
            self.assertEqual((t.exit_idx,t.exit_price), (2,100))

    def test_stop_gap_and_double_touch(self):
        self.bars.loc[2,['Open','High','Low','Close']] = [90,92,85,90]
        self.assertEqual(self.trades().iloc[0].exit_price, 90)
        self.bars.loc[2,['Open','High','Low','Close']] = [100,109,91,100]
        t = self.trades().iloc[0]
        self.assertEqual(t.exit_price, t.pred_sl_price)
        self.assertAlmostEqual(t.pred_sl_price, 98*1.001)
        self.assertEqual(self.trades(same_day_priority='tp').iloc[0].exit_price, t.pred_tp_price)

    def test_first_and_last_extrema_do_not_create_same_day_trades(self):
        self.path[0,0,0] = 110
        self.path[0,-1,1] = 90
        for mode in ('sell_at_peak','trough_then_peak'):
            self.assertTrue(self.trades(mode).empty)

    def test_zero_trades_still_reports_benchmark(self):
        self.bars.loc[5,'Close'] = 99
        metrics = collect_summary({5:pd.DataFrame()},'G3',self.bars)[0]
        self.assertEqual(metrics['Trades'], 0)
        self.assertAlmostEqual(metrics['B&H(%)'], -1)

class ForecastTests(unittest.TestCase):
    def test_full_prefix_shift_and_recursive_consistency(self):
        model = DecoderOnlyTSModel(d_model=16,nhead=2,d_ff=24,max_len=4).eval()
        x = torch.randn(2,10,5)
        y = torch.randn(2,5,3)
        sizes = []
        model.blocks[0].register_forward_pre_hook(lambda _,a: sizes.append(a[0].size(1)))
        a = model(x,y)
        self.assertEqual(sizes, [15])
        y[:,2:] += 4
        torch.testing.assert_close(a[:,:3],model(x,y)[:,:3])
        p = model.predict(x,5)
        torch.testing.assert_close(p,model(x,p),atol=1e-5,rtol=1e-5)


    def test_common_dates_and_train_only_scaling(self):
        from src.revision_common import build_data, test_origins
        starts = []
        for L in (10, 60, 90):
            data = build_data(L)
            origins = test_origins(data)
            dates = origins["dates"][90-L:]
            self.assertEqual(len(dates), 852)
            starts.append(dates[0])
            self.assertEqual(data["sc"].x_scaler.n_samples_seen_, len(data["train_df"]))
            self.assertLess(data["val_df"].Date.max(), dates[0])
            self.assertEqual(origins["aC"][-1,-1], data["test_df"].Close.iloc[-1])
        self.assertEqual(len(set(starts)), 1)

    def test_no_open_anchor_by_default(self):
        from src.inference import enforce_ohlc_physical_constraints
        high, low, close = [np.array([[v]]) for v in (107,105,106)]
        self.assertEqual(enforce_ohlc_physical_constraints(high,low,close)[1].item(),105)
        self.assertEqual(enforce_ohlc_physical_constraints(high,low,close,np.array([[100]]))[1].item(),100)


class EvaluationTests(unittest.TestCase):
    def test_reject_test_rows_and_use_common_score(self):
        from src.run_study import choose_validation
        rows = pd.DataFrame(dict(split=['val']*3, weight=[.5,.05,.2],
                                 loss=['smooth_l1','mse','smooth_l1'],
                                 LER_raw_pct=[0.,4.,0.], AvgHL_MAE=[10.,3.,9.]))
        self.assertEqual(choose_validation(rows)['weight'], .2)
        rows.loc[1,'split'] = 'test'
        with self.assertRaises(ValueError):
            choose_validation(rows)

    def test_identical_paths_have_zero_paired_intervals(self):
        from src.backtest import paired_ci
        r = np.linspace(-.01,.02,101)
        np.testing.assert_allclose(paired_ci(r,r,10,100),0)

    def test_trade_and_equity_reconcile(self):
        from src.backtest import compute_net_trade_returns, equity_curve_from_trades
        dates = pd.date_range('2020-01-01', periods=8)
        bars = pd.DataFrame(dict(Date=dates, Open=100., High=101., Low=99., Close=100.))
        paths = np.tile([[102,98],[105,96],[103,97]],(8,1,1))
        for policy in ('filter','fixed','atr','predicted'):
            trades = backtest_plan_predhl_pure(bars,paths,3,mode='sell_at_peak',boundary=policy)
            self.assertEqual(trades.entry_idx.tolist(), [1,4])
            self.assertTrue((trades.origin < trades.entry_date).all())
            self.assertTrue((trades.entry_date < trades.exit_date).all())
            eq = equity_curve_from_trades(trades,bars,slippage_bps=5)
            net = compute_net_trade_returns(trades,0.,5,None,None)
            self.assertAlmostEqual((1+net/100).prod(),eq.equity.iloc[-1]/eq.equity.iloc[0])

    def test_screen_after_buffer_and_no_early_trigger(self):
        bars = pd.DataFrame(dict(Date=pd.date_range('2021-03-01',periods=6),
                                 Open=100.,High=120.,Low=80.,Close=100.))
        path = np.array([[[100,99],[101,98],[102,97],[105,98],[104,99]]],dtype=float)
        t = backtest_plan_predhl_pure(bars,path,5,mode='sell_at_peak',min_hold_days=3)
        self.assertEqual(t.iloc[0].exit_idx,4)
        path[0,:,1] = 99.99
        for policy in ('filter','fixed','atr','predicted'):
            self.assertTrue(backtest_plan_predhl_pure(
                bars,path,5,mode='sell_at_peak',boundary=policy).empty)

    def test_scalers_and_validation_ignore_test_changes_and_extra_columns(self):
        import tempfile
        from pathlib import Path
        from src.data import make_dataloaders
        from src.config import CSV_PATH
        bars = pd.read_csv(CSV_PATH, sep='|', nrows=500)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'prices.csv'
            bars.to_csv(path, sep='|', index=False)
            _, val, test, sc = make_dataloaders(path, 10, 30)
            bars['Adj Close'] = 0.
            bars['tomorrow'] = bars.Close.shift(-1)
            bars.loc[450:, 'Volume'] *= 100
            bars.to_csv(path, sep='|', index=False)
            _, val2, test2, sc2 = make_dataloaders(path, 10, 30)
            np.testing.assert_array_equal(sc.x_scaler.mean_, sc2.x_scaler.mean_)
            np.testing.assert_array_equal(val.dataset.X, val2.dataset.X)
            self.assertFalse(np.array_equal(test.dataset.X, test2.dataset.X))
            self.assertEqual(len(sc2.x_cols), 5)

    def test_hold_longer_than_forecast_rejected(self):
        from src.inference import select_model
        with self.assertRaises(ValueError):
            select_model({(10, 5): None}, {}, {}, {}, [30], 'test',
                         'close', 'close', 3, 0., .5, torch.device('cpu'))
