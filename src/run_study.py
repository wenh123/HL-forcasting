"""Separate validation selection from common-date, multi-seed evaluation."""
import argparse
import hashlib
import json
import platform
import time

import sklearn
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import config
from .backtest import (block_indices, compute_net_trade_returns, equity_curve_from_trades,
                       evaluate_regime_performance, paired_ci)
from .inference import calc_atr, enforce_ohlc_physical_constraints
from .reporting import build_summary_df, run_all_strategies
from .revision_common import (BETA, EPOCHS, H, LS, SEEDS, build_data,
                              fit_model, forecast, price_metrics, summarize)

GRID = [('mse', 0.), ('mse', .05), ('smooth_l1', .05),
        ('smooth_l1', .2), ('smooth_l1', .5), ('smooth_l1', 1.)]


def choose_validation(rows):
    """Table 2: minimize raw validation LER, then H/L MAE, then penalty."""
    if set(rows.split) != {'val'}:
        raise ValueError('Selection requires validation forecasts only')
    keys = ['LER_raw_pct', 'AvgHL_MAE', 'weight']
    if not np.isfinite(rows[keys]).all().all():
        raise ValueError('Nonfinite validation scores')
    best = rows.sort_values(keys, kind='stable').iloc[0]
    return {'loss': best.loss, 'weight': float(best.weight)}


def validate(data, out, epochs):
    rows = []
    for loss, weight in GRID:
        model, info = fit_model('decoder', 10, 42, data, epochs, loss, weight)
        paths, origins = forecast(model, data, 'val', 10)
        rows.append(dict(split='val', L=10, seed=42, loss=loss, weight=weight,
                         **info, **price_metrics(*paths, origins)))
    frame = pd.DataFrame(rows)
    frame.to_csv(out / 'validation.csv', index=False)
    return choose_validation(frame)


def compare(bars, high, low, close, out, trigger, costs, priority, block, draws):
    out.mkdir(parents=True, exist_ok=True)
    results = run_all_strategies(
        bars, np.stack([high, low], axis=-1), close, 0, 1, [H], 1, False,
        'close', 'close', trigger, config.TP_BUFFER_BPS, config.SL_BUFFER_BPS, priority)
    summary = build_summary_df(results, bars, config.COLS_ORDER, trigger)
    returns = {}
    trades, regimes, sensitivity = [], [], []
    for name, group in results.items():
        t = group[H]
        if not t.empty:
            net = compute_net_trade_returns(t, config.FEE_BPS, config.SLIPPAGE_BPS, None, None)
            trades.append(t.assign(Strategy=name, net_return_pct=net))
        eq = equity_curve_from_trades(t, bars)
        returns[name] = eq.equity.pct_change().iloc[1:].to_numpy()
        regimes.append(evaluate_regime_performance(bars, t, eq).assign(Strategy=name))
        for cost in costs:
            curve = equity_curve_from_trades(t, bars, slippage_bps=cost).equity
            sensitivity.append(dict(Strategy=name, slippage_bps=cost,
                                    return_pct=100*(curve.iloc[-1]/curve.iloc[0]-1),
                                    mdd_pct=100*(curve/curve.cummax()-1).min()))
    if trades:
        pd.concat(trades, ignore_index=True).to_csv(out / 'trades.csv', index=False)
    pd.concat(regimes, ignore_index=True).to_csv(out / 'regimes.csv', index=False)
    pd.DataFrame(sensitivity).to_csv(out / 'costs.csv', index=False)
    daily = pd.DataFrame(returns, index=bars.Date.iloc[1:])
    daily['B&H'] = bars.Close.pct_change().iloc[1:].to_numpy()
    daily.to_csv(out / 'daily_returns.csv')
    intervals = []
    if len(daily) >= block:
        for signal in ('Peak', 'Trough2Peak'):
            for control in ('HL', 'Filter', 'Fixed', 'ATR'):
                a, b = 'PredHL Pure ' + signal, control + ' ' + signal
                ci = paired_ci(returns[a], returns[b], block, draws)
                for metric, (lo, hi) in zip(('return_pp','absolute_mdd_pp','Sharpe'), ci):
                    intervals.append(dict(strategy=a, control=b, metric=metric,
                                          lower95=lo, upper95=hi, block=block, draws=draws))
        pd.DataFrame(intervals).to_csv(out / 'paired_ci.csv', index=False)
    return summary.assign(start=bars.Date.iloc[0], end=bars.Date.iloc[-1])


def evaluate(args, settings):
    metrics, tables = [], []
    for L in args.lookbacks:
        data = build_data(L, csv_path=args.csv, date_splits=args.split_dates)
        for kind in args.models:
            for seed in args.seeds:
                model, info = fit_model(kind, L, seed, data, args.epochs, **settings)
                started = time.perf_counter()
                paths, o = forecast(model, data, 'test', max(args.lookbacks))
                info['inference_s'] = time.perf_counter() - started
                bars = data['df'].iloc[o['pos']].reset_index(drop=True)
                bars['ATR'] = calc_atr(data['df']).iloc[o['pos']].to_numpy()
                key = dict(model=kind, L=L, seed=seed)
                run = args.out / f'{kind}_L{L}_s{seed}'
                high, low, close = paths
                if not np.isfinite(paths).all() or np.min(paths) <= 0:
                    raise ValueError(f'Invalid forecast prices for {key}')
                row = {**key, **info, **price_metrics(*paths, o),
                       'first_origin': bars.Date.iloc[0], 'last_origin': bars.Date.iloc[-1]}
                last = np.repeat(bars[['High','Low','Close']].to_numpy().T[:, :, None], H, axis=2)
                row['persistence_MAE'] = price_metrics(*last, o)['AvgHL_MAE']
                # Pair loss at each forecast origin before resampling, not across horizons.
                if len(bars) >= args.block:
                    loss_diff = (np.abs(high - o['aH']) + np.abs(low - o['aL'])
                                 - np.abs(last[0] - o['aH']) - np.abs(last[1] - o['aL'])).mean(1) / 2
                    idx = block_indices(len(bars), args.block, args.draws)
                    row['mae_diff_lo95'], row['mae_diff_hi95'] = np.quantile(
                        loss_diff[idx].mean(1), [.025, .975])
                modes = ['close'] if not args.envelopes else ['close', 'raw', 'origin_open']
                for mode in modes:
                    opening = bars.Open.to_numpy()[:, None] if mode == 'origin_open' else None
                    h, l, _ = paths if mode == 'raw' else enforce_ohlc_physical_constraints(
                        high, low, close, opening)
                    row[mode+'_changed_pct'] = 100*((h != high) | (l != low)).mean()
                    row[mode+'_mean_width'] = (h-l).mean()
                    stress = bars.Date.between(config.OOS_START, config.OOS_END).to_numpy()
                    for period, mask in [('full', np.ones(len(bars), bool)), ('stress2022', stress)]:
                        if mask.sum() < 2:
                            continue
                        for trigger in args.triggers:
                            folder = run / mode / period / f'day{trigger}'
                            table = compare(bars.loc[mask].reset_index(drop=True), h[mask], l[mask],
                                            close[mask], folder, trigger, args.costs, args.priority,
                                            args.block, args.draws)
                            tables.append(table.assign(**key, envelope=mode, period=period,
                                                       trigger_day=trigger))
                metrics.append(row)
                pd.DataFrame(metrics).to_csv(args.out / 'forecasts.csv', index=False)
                all_runs = pd.concat(tables, ignore_index=True)
                all_runs.to_csv(args.out / 'trading.csv', index=False)
    forecast_cols = ['AvgHL_MAE', 'Close_MAE', 'AvgHL_RMSE', 'Width_MAE', 'LER_raw_pct',
                     'MaxHigh_MAE', 'MinLow_MAE', 'LastPeak_pct', 'persistence_MAE']
    summarize(pd.DataFrame(metrics), ['model', 'L'], forecast_cols).to_csv(
        args.out / 'forecast_summary.csv', index=False)
    groups = ['model', 'L', 'period', 'envelope', 'trigger_day', 'Strategy']
    cols = ['TotalReturn(%)', 'B&H(%)', 'MaxDrawdown(%)', 'Sharpe', 'TimeInMarketPct', 'Trades']
    summary = summarize(all_runs, groups, cols)
    summary.to_csv(args.out / 'trading_summary.csv', index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['validate','evaluate'])
    parser.add_argument('--csv', default=config.CSV_PATH)
    parser.add_argument('--split-dates', nargs=2, metavar=('TRAIN_END','VAL_END'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--selection', type=Path, help='Validation selection.json, or omit for paper defaults')
    parser.add_argument('--models', nargs='+', choices=['decoder','encdec','itrans'], default=['decoder'])
    parser.add_argument('--lookbacks', nargs='+', type=int, default=LS)
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--threads', type=int, default=3)
    parser.add_argument('--block', type=int, default=30)
    parser.add_argument('--draws', type=int, default=1000)
    parser.add_argument('--triggers', type=int, nargs='+', default=[3])
    parser.add_argument('--costs', type=float, nargs='+', default=[.5,2,5,10])
    parser.add_argument('--priority', choices=['sl','tp'], default='sl')
    parser.add_argument('--envelopes', action='store_true', help='Also test raw and origin-open paths')
    args = parser.parse_args()
    if min(args.epochs, args.block, args.draws, args.threads, *args.lookbacks, *args.triggers) < 1:
        parser.error('Counts and look-backs must be positive')
    for values in (args.lookbacks, args.seeds, args.models, args.triggers):
        if len(set(values)) != len(values):
            parser.error('Duplicate settings would inflate sample counts')
    if any(not 0 <= c < 10000 for c in args.costs):
        parser.error('Invalid trading cost')
    torch.set_num_threads(args.threads)
    data = build_data(10, csv_path=args.csv, date_splits=args.split_dates)
    protocol = dict(sha256=hashlib.sha256(Path(args.csv).read_bytes()).hexdigest(),
                    split_dates=args.split_dates, epochs=args.epochs, H=H, beta=BETA,
                    train_end=str(data['train_df'].Date.iloc[-1].date()),
                    val_end=str(data['val_df'].Date.iloc[-1].date()))
    settings = dict(loss='smooth_l1', weight=.2)
    if args.selection:
        selected = json.loads(args.selection.read_text())
        if args.stage != 'evaluate' or selected['protocol'] != protocol:
            parser.error('Validation protocol mismatch')
        settings = selected['settings']
        if (settings['loss'], settings['weight']) not in GRID:
            parser.error('Invalid selection')
    args.out.mkdir(parents=True, exist_ok=False)
    environment = dict(python=platform.python_version(), machine=platform.machine(),
                       torch=torch.__version__, numpy=np.__version__, pandas=pd.__version__,
                       sklearn=sklearn.__version__, threads=torch.get_num_threads())
    (args.out / 'environment.json').write_text(json.dumps(environment, indent=2))
    if args.stage == 'validate':
        settings = validate(data, args.out, args.epochs)
        (args.out / 'selection.json').write_text(json.dumps(dict(protocol=protocol, settings=settings), indent=2))
    else:
        manifest = dict(protocol=protocol, settings=settings, args={**vars(args), 'csv': Path(args.csv).name},
                        torch=torch.__version__)
        (args.out / 'run.json').write_text(json.dumps(manifest, default=str, indent=2))
        evaluate(args, settings)


if __name__ == '__main__':
    main()
