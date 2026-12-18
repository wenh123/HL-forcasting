"""Replay the hard median on a common entry calendar and verify saved forecasts."""
import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .extension import ASSETS, origins, read_daily
from .extension_diagnostics import matched_exits
from .inference import enforce_ohlc_physical_constraints
from .summarize_extension import statistics
from .walk_forward import L, H, SEEDS, YEARS, fold_data
from .walk_score import HEADS, RULES, ensembles, loss_series, vote_mask


def check_fold(root, year, frame, symbol, market):
    folder = root / str(year)
    data = fold_data(year, symbol, market)
    _, bars, truth = origins(frame, L, data["sc"], f"{year}-01-01", f"{year+1}-12-31")
    errors = pd.read_csv(folder / "losses.csv")
    daily = pd.read_csv(folder / "daily.csv")
    scores = pd.read_csv(folder / "forecasts.csv").set_index("model")
    portfolios = pd.read_csv(folder / "portfolios.csv").set_index(["model", "rule"])
    np.testing.assert_array_equal(pd.to_datetime(errors.Date), bars.Date)
    np.testing.assert_allclose(errors.origin_close, bars.Close)
    np.testing.assert_allclose(daily.passive, bars.Close.pct_change().iloc[1:], atol=1e-12)
    peaks = []
    with np.load(folder / "predictions.npz") as z:
        np.testing.assert_array_equal(z["dates"], truth["dates"])
        for head in HEADS:
            members = np.stack([z[f"{head}_{seed}"] for seed in SEEDS])
            np.testing.assert_array_equal(vote_mask(members, truth["b0"]), z[head + "_vote"])
            for method, paths in {**dict(zip(SEEDS, members)), **ensembles(members)}.items():
                label = f"{head}_{method}"
                np.testing.assert_allclose(loss_series(paths, truth), errors[label])
                h, l, c = paths
                bad = ((h < c) | (c < l)).sum()
                np.testing.assert_allclose(100 * bad / h.size, scores.loc[label, "LER_raw_pct"])
                if head == "hard" and (bad or l.min() <= 0):
                    raise ValueError("Hard ordering failed in saved paths")
                peaks.append(dict(year=year, model=label, violations=int(bad), triples=h.size,
                                  mean_width_bp=1e4*((h-l)/truth["b0"][:, None]).mean(),
                                  last_step_pct=100*(h.argmax(1) == H-1).mean()))
                if label == "hard_median":
                    signal = np.stack(enforce_ohlc_physical_constraints(h, l, c)[:2], axis=-1)
    pairs = matched_exits(bars, signal)
    if len(pairs) != portfolios.loc[("hard_median", "filter"), "trades"]:
        raise ValueError("Unexpected matched trade count")
    row = dict(year=year, n=len(pairs))
    for rule in RULES:
        row[rule] = 100 * ((1 + pairs[rule]/100).prod()-1) if len(pairs) else 0.
    np.testing.assert_allclose(row["filter"], portfolios.loc[("hard_median", "filter"), "return_pct"], atol=1e-7)
    fraction = portfolios.loc[("hard_median", "predicted"), "exposure"] / 100 * len(bars) / (len(bars)-1)
    row["scaled_return"], row["scaled_mdd"] = statistics(daily.passive.to_numpy() * fraction)
    return row, pairs.assign(year=year), pd.DataFrame(peaks)


def check_walk(root, market, years=YEARS, symbol="SPY"):
    frame = read_daily(market, symbol)
    matched, trades, checks = zip(*(check_fold(root, y, frame, symbol, market) for y in years))
    pd.DataFrame(matched).to_csv(root / "matched_folds.csv", index=False)
    pd.concat(trades, ignore_index=True).to_csv(root / "matched_exits.csv", index=False)
    pd.concat(checks, ignore_index=True).to_csv(root / "order_counts.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--symbol", choices=ASSETS, default="SPY")
    args = parser.parse_args()
    logging.disable(logging.INFO)
    check_walk(args.out, args.market, symbol=args.symbol)
