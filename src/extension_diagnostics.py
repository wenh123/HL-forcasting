"""Secondary checks for path repair, peak timing and identical-entry exit comparisons."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .backtest import backtest_plan_predhl_pure, compute_net_trade_returns
from .extension import ASSETS, CUTOFF, H, LAST_BAR, SEEDS, build_data, origins, read_daily
from .inference import enforce_ohlc_physical_constraints


def matched_exits(bars, paths):
    """Fix the schedule to Filter Peak and forgo re-entry until its planned exit."""
    args = dict(hold=H, mode="sell_at_peak", min_hold_days=3, same_day_priority="sl")
    schedule = backtest_plan_predhl_pure(bars, paths, boundary="filter", **args)
    rows = []
    for t in schedule.itertuples():
        i = t.entry_idx - 1
        row = dict(origin=t.origin, entry=t.entry_date, planned=t.exit_date)
        for rule in ("predicted", "atr", "fixed", "filter"):
            pair = backtest_plan_predhl_pure(bars.iloc[i:t.exit_idx + 1], paths[i:i+1],
                                             boundary=rule, **args)
            if len(pair) != 1 or pair.entry_date.iloc[0] != t.entry_date:
                raise ValueError("Schedule mismatch")
            row[rule] = float(compute_net_trade_returns(
                pair, config.FEE_BPS, config.SLIPPAGE_BPS, None, None).iloc[0])
            row[rule + "_exit"] = pair.exit_date.iloc[0]
        rows.append(row)
    return pd.DataFrame(rows)


def diagnostics(root, market):
    sc = build_data(10)["sc"]
    horizons, candidates, matched = [], [], []
    for symbol in ASSETS:
        data = read_daily(market, symbol)
        periods = [("later", "2025-09-17", LAST_BAR)]
        if symbol == "SPY":
            periods.insert(0, ("historical", "2022-03-11", CUTOFF))
        for period, first, end in periods:
            _, bars, truth = origins(data, 10, sc, first, end)
            for seed in SEEDS:
                folder = root / f"decoder-10-{seed}" / symbol / period
                with np.load(folder / "paths.npz") as z:
                    np.testing.assert_array_equal(z["dates"], bars.Date.to_numpy())
                    high, low, close = z["high"], z["low"], z["close"]
                key = dict(symbol=symbol, period=period, seed=seed)
                h, l, _ = enforce_ohlc_physical_constraints(high, low, close)
                errors = {}
                for name, up, down in (("raw", high, low), ("repaired", h, l),
                                       ("persistence", bars.High.values[:, None], bars.Low.values[:, None])):
                    errors[name] = (np.abs(up - truth["aH"]) + np.abs(down - truth["aL"])).mean(0) / 2
                horizons.append(pd.DataFrame(dict(**key, step=np.arange(1, H+1), **errors)))
                peak = h.argmax(1) + 1
                take = h.max(1) * (1 - config.TP_BUFFER_BPS / 1e4)
                stop = np.minimum.accumulate(l[:, 1:], axis=1)[np.arange(len(l)), np.maximum(peak-2, 0)] * (1 + config.SL_BUFFER_BPS / 1e4)
                eligible = (peak > 1) & (stop < truth["b0"]) & (truth["b0"] < take)
                paths = np.stack([h, l], axis=-1)
                pairs = matched_exits(bars, paths)
                source = pd.read_csv(folder / "full" / "summary.csv").set_index("Strategy")
                if len(pairs) != source.loc["Filter Peak", "Trades"]:
                    raise ValueError("Unexpected entry count")
                row = dict(**key, peak_first_pct=100 * (peak == 1).mean(),
                           peak_last_pct=100 * (peak == H).mean(), eligible_pct=100 * eligible.mean(),
                           trades=len(pairs), predicted=0., atr=0., fixed=0., filter=0.)
                if len(pairs):
                    for rule in ("predicted", "atr", "fixed", "filter"):
                        row[rule] = 100 * ((1 + pairs[rule]/100).prod() - 1)
                    np.testing.assert_allclose(row["filter"], source.loc["Filter Peak", "TotalReturn(%)"],
                                               atol=.00501)
                    matched.append(pairs.assign(**key))
                candidates.append(row)
    pd.concat(horizons).to_csv(root / "horizons.csv", index=False)
    pd.DataFrame(candidates).to_csv(root / "candidates.csv", index=False)
    if matched:
        pd.concat(matched).to_csv(root / "matched_exits.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", type=Path, default=Path("market"))
    parser.add_argument("--out", type=Path, default=Path("extension"))
    args = parser.parse_args()
    diagnostics(args.out, args.market)
