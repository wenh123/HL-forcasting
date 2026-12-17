"""Audit common dates and summarize the frozen extension across paired initializations."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import block_indices
from .extension import ASSETS, JOBS, SEEDS
from .revision_common import summarize

KEY = ["symbol", "period", "kind", "L"]
BLOCKS = (15, 30, 60)
DRAWS = 2000


def statistics(returns):
    paths = np.cumprod(1 + returns, axis=-1)
    peaks = np.maximum(1., np.maximum.accumulate(paths, axis=-1))
    return 100 * np.array([paths[..., -1] - 1, (1 - paths / peaks).max(axis=-1)])


def paired_portfolios(a, b, block, draws):
    """Rows are seeds. Share each resampled date sequence between both rules and all seeds."""
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError("Expected aligned seed by date arrays")
    idx = block_indices(a.shape[1], block, draws)
    sampled = sum(statistics(x[idx]) - statistics(y[idx]) for x, y in zip(a, b)) / len(a)
    observed = (statistics(a) - statistics(b)).mean(axis=1)
    return np.column_stack([observed, np.quantile(sampled, [.025, .975], axis=1).T])


def read_portfolios(folder, dates):
    summary = pd.read_csv(folder / "summary.csv")
    daily = pd.read_csv(folder / "daily_returns.csv", index_col="Date")
    np.testing.assert_array_equal(daily.index, dates[1:])
    if len(summary) != 12 or not summary.Strategy.is_unique or not np.isfinite(daily).all().all():
        raise ValueError(f"Invalid portfolio data in {folder}")
    file = folder / "trades.csv"
    trades = pd.read_csv(file) if file.exists() else pd.DataFrame(columns=["Strategy"])
    for i, row in summary.iterrows():
        name = row.Strategy
        t = trades.loc[trades.Strategy == name]
        if len(t) != row.Trades:
            raise ValueError(f"Trade count mismatch in {folder}")
        if name.startswith("PredHL Pure"):
            outside = ((t.entry_price <= t.screen_sl) | (t.entry_price >= t.screen_tp)).sum() if len(t) else 0
            summary.loc[i, "outside_at_fill"] = outside
        if len(t):
            if (t.exit_idx <= t.entry_idx).any() or (t.entry_idx.values[1:] <= t.exit_idx.values[:-1]).any():
                raise ValueError(f"Invalid trade times in {folder}")
            if not name.startswith(("HL ", "Close ")):
                valid = (t.origin < t.entry_date) & (t.screen_sl < t.reference) & (t.reference < t.screen_tp)
                if not valid.all():
                    raise ValueError(f"Invalid screening in {folder}")
        # A descriptive, ex-post exposure control, with no trading costs on the benchmark.
        fraction = (t.exit_idx - t.entry_idx).sum() / len(daily) if len(t) else 0.
        scaled = statistics(daily["B&H"].to_numpy() * fraction)
        summary.loc[i, ["scaled_return_pct", "scaled_abs_mdd_pct"]] = scaled
        total, mdd = statistics(daily[name].to_numpy())
        from_trades = 100 * ((1 + t.net_return_pct / 100).prod() - 1) if len(t) else 0.
        np.testing.assert_allclose(total, from_trades, atol=1e-7)
        np.testing.assert_allclose([total, -mdd], [row["TotalReturn(%)"], row["MaxDrawdown(%)"]],
                                   atol=.00501)
        summary.loc[i, ["TotalReturn(%)", "MaxDrawdown(%)"]] = [total, -mdd]
    held, drawdown = statistics(daily["B&H"].to_numpy())
    np.testing.assert_allclose(summary["B&H(%)"], held, atol=.00501)
    return summary.assign(idle=(summary.Trades == 0).astype(int), bh_mdd_pct=-drawdown), daily


def audit(root):
    forecasts, portfolios, costs = [], [], []
    calendars, losses, returns = {}, {}, {}
    for kind, L, seed in JOBS:
        run = root / f"{kind}-{L}-{seed}"
        scores = pd.read_csv(run / "scores.csv")
        expected = {("SPY", "historical"), ("SPY", "later")}
        if (kind, L) == ("decoder", 10):
            expected.update((s, "later") for s in ASSETS)
        if len(scores) != len(expected) or set(zip(scores.symbol, scores.period)) != expected:
            raise ValueError(f"Missing or duplicate evaluation period in {run}")
        forecasts.append(scores)
        for row in scores.itertuples():
            if (row.kind, row.L, row.seed) != (kind, L, seed):
                raise ValueError(f"Wrong model in {run}")
            directory = run / row.symbol / row.period
            errors = pd.read_csv(directory / "origin_errors.csv", index_col="Date")
            dates = errors.index.to_numpy()
            np.testing.assert_array_equal(calendars.setdefault(row.period, dates), dates)
            if not errors.index.is_unique or not errors.index.is_monotonic_increasing or len(dates) != row.n_origins:
                raise ValueError(f"Invalid calendar in {directory}")
            np.testing.assert_allclose(errors.Close.mean(), row.Close_MAE)
            if kind != "close":
                np.testing.assert_allclose(errors[["model", "invalid", "persistence"]].mean(),
                                           [row.AvgHL_MAE, row.LER_raw_pct, row.persistence], atol=1e-9)
            if L == 10:
                losses[row.symbol, row.period, kind, seed] = errors
            if kind not in ("decoder", "encdec", "itrans"):
                continue
            windows = {"full": dates}
            if row.period == "historical":
                windows["stress"] = dates[dates <= "2022-10-12"]
            for window, days in windows.items():
                folder = directory / window
                summary, daily = read_portfolios(folder, days)
                group = dict(symbol=row.symbol, period=row.period, kind=kind, L=L, seed=seed, window=window)
                portfolios.append(summary.assign(**group))
                costs.append(pd.read_csv(folder / "costs.csv").assign(**group))
                if (kind, L) == ("decoder", 10):
                    returns[row.symbol, row.period, window, seed] = daily
    fc, trading = pd.concat(forecasts), pd.concat(portfolios)
    fc.to_csv(root / "forecast_by_seed.csv", index=False)
    trading.to_csv(root / "trade_by_seed.csv", index=False)
    pd.concat(costs).to_csv(root / "cost_by_seed.csv", index=False)
    summarize(fc, KEY, ["AvgHL_MAE", "AvgHL_RMSE", "High_MAE", "Low_MAE", "Close_MAE", "Width_MAE",
                        "LastPeak_pct", "LER_raw_pct", "persistence", "skill_pct", "parameters",
                        "inference_s"]).to_csv(root / "forecast_summary.csv", index=False)
    summarize(trading, KEY + ["window", "Strategy"],
              ["TotalReturn(%)", "B&H(%)", "MaxDrawdown(%)", "bh_mdd_pct", "TimeInMarketPct",
               "Trades", "idle", "cash_return_pct", "cash_bh_pct",
               "scaled_return_pct", "scaled_abs_mdd_pct", "outside_at_fill"]).to_csv(root / "trade_summary.csv", index=False)
    return losses, returns


def effects(losses, returns):
    rows = []
    for symbol, period in sorted({k[:2] for k in losses}):
        def values(model, metric):
            return np.stack([losses[symbol, period, model, s][metric].values for s in SEEDS])
        common = dict(symbol=symbol, period=period, window="full", draws=DRAWS)
        comparisons = [("persistence", "model", "mae_usd")]
        if symbol == "SPY":
            for kind in ("raw", "unpenalized", "encdec", "itrans"):
                comparisons.extend([(kind, "model", "mae_usd"), (kind, "invalid", "ler_pp")])
            comparisons.append(("close", "Close", "close_usd"))
        for other, metric, unit in comparisons:
            b = values("decoder", "persistence") if other == "persistence" else values(other, metric)
            difference = (values("decoder", metric) - b).mean(axis=0)
            for block in BLOCKS:
                idx = block_indices(len(difference), block, DRAWS)
                lo, hi = np.quantile(difference[idx].mean(axis=1), [.025, .975])
                rows.append(dict(**common, contrast=f"decoder - {other}", metric=unit, block=block,
                                 estimate=difference.mean(), lo95=lo, hi95=hi))
    for symbol, period, window in sorted({k[:3] for k in returns}):
        def portfolio(rule):
            return np.stack([returns[symbol, period, window, s][rule + " Peak"].values for s in SEEDS])
        for other in ("ATR", "Fixed", "Filter"):
            for block in BLOCKS:
                stats = paired_portfolios(portfolio("PredHL Pure"), portfolio(other), block, DRAWS)
                for metric, (value, lo, hi) in zip(("return_pp", "absolute_mdd_pp"), stats):
                    rows.append(dict(symbol=symbol, period=period, window=window, draws=DRAWS,
                                     contrast=f"PredHL - {other}", metric=metric, block=block,
                                     estimate=value, lo95=lo, hi95=hi))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("extension"))
    root = parser.parse_args().out
    effects(*audit(root)).to_csv(root / "paired_effects.csv", index=False)
