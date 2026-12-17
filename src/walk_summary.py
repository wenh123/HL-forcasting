"""Audit OOS folds and estimate equal-fold contrasts, preserving paired dates."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import block_indices
from .summarize_extension import BLOCKS, DRAWS, statistics
from .walk_forward import SEEDS, YEARS
from .walk_score import HEADS, RULES

PRIMARY = "hard_median"


def effects(loss, daily, year, block, draws):
    """One calendar per replicate across methods, independent starts across folds."""
    idx = block_indices(len(loss), block, draws, seed=year)
    actual, sampled = {}, {}
    members = [f"hard_{seed}" for seed in SEEDS]
    for name in ("persistence", "soft_median", "plain_median", "hard_mean", "members"):
        b = loss[members].mean(axis=1) if name == "members" else loss[name]
        diff = ((loss[PRIMARY] - b) / loss.origin_close * 10000).to_numpy()
        actual[name] = diff.mean()
        sampled[name] = diff[idx].mean(axis=1)

    idx = block_indices(len(daily), block, draws, seed=year + 100)
    a = daily[PRIMARY + "_predicted"].to_numpy()
    b = daily[PRIMARY + "_atr"].to_numpy()
    observed = statistics(a) - statistics(b)
    bootstrap = statistics(a[idx]) - statistics(b[idx])
    for key, value, series in zip(("return_pp", "abs_mdd_pp"), observed, bootstrap):
        actual[key] = value
        sampled[key] = series
    return pd.Series(actual), pd.DataFrame(sampled)


def aggregate_models(table, choices):
    """Keep individual entries separate from the mean of scores over five fits."""
    rows = []
    for head in HEADS:
        members = table[table.model.isin([f"{head}_{s}" for s in SEEDS])]
        keys = ["rule"] if "rule" in table else []
        if keys:
            mean = members.groupby(keys).mean(numeric_only=True).reset_index()
        else:
            mean = members.mean(numeric_only=True).to_frame().T
        rows.append(mean.assign(model=head + "_members"))
        selected = table[table.model == head + "_" + choices[head]]
        rows.append(selected.assign(model=head + "_selected"))
    return pd.concat([table, *rows], ignore_index=True)


def summarize_folds(root, years=YEARS):
    folds, fc, trade, decisions, comparisons = [], [], [], [], []
    replicates = {b: [] for b in BLOCKS}
    previous = ""
    for year in years:
        folder = root / str(year)
        meta = json.loads((folder / "fold.json").read_text())
        if folds and meta.get("symbol", "SPY") != folds[0].get("symbol", "SPY"):
            raise ValueError("Cannot summarize folds from different assets")
        if meta["year"] != year or not (meta["train_last"] < meta["val_last"] < meta["first"]
                                       < meta["last"] < meta["last_target"] <= f"{year+1}-12-31"):
            raise ValueError(f"Invalid split for {year}")
        if previous >= meta["first"]:
            raise ValueError("Overlapping or unsorted test folds")
        previous = meta["last_target"]
        folds.append(meta)
        choice = pd.read_csv(folder / "validation.csv")
        decisions.append(choice.assign(year=year))
        selected = choice.set_index("head").selected.to_dict()
        scores = pd.read_csv(folder / "forecasts.csv")
        trades = pd.read_csv(folder / "portfolios.csv")
        loss = pd.read_csv(folder / "losses.csv", index_col="Date")
        daily = pd.read_csv(folder / "daily.csv", index_col="Date")
        np.testing.assert_array_equal(loss.index[1:], daily.index)
        if (len(loss) != meta["origins"] or not loss.index.is_unique or not loss.index.is_monotonic_increasing
                or not np.isfinite(loss).all().all() or not np.isfinite(daily).all().all()):
            raise ValueError(f"Invalid date series in {year}")
        if len(scores) != 22 or len(trades) != 96 or trades.duplicated(["model", "rule"]).any():
            raise ValueError(f"Unexpected model count in {year}")
        for row in scores.itertuples():
            np.testing.assert_allclose(row.relative_bp, 10000 * (loss[row.model] / loss.origin_close).mean())
        for row in trades.itertuples():
            np.testing.assert_allclose([row.return_pct, row.abs_mdd],
                                       statistics(daily[f"{row.model}_{row.rule}"].to_numpy()), atol=1e-8)
        if not (scores.loc[scores.model.str.startswith("hard_"), "LER_raw_pct"] == 0).all():
            raise ValueError("Order constraint failed")
        if set(trades.rule) != set(RULES):
            raise ValueError("Missing control")
        held = statistics(daily.passive.to_numpy())
        meta.update(passive_pct=held[0], passive_mdd=held[1])
        trades["idle"] = (trades.trades == 0).astype(float)
        fc.append(aggregate_models(scores, selected).assign(year=year))
        trade.append(aggregate_models(trades, selected).assign(year=year))
        for block in BLOCKS:
            values, draws = effects(loss, daily, year, block, DRAWS)
            replicates[block].append(draws)
            if block == 30:
                comparisons.append(values.rename(year))
    diffs = pd.DataFrame(comparisons)
    summary = []
    for block, series in replicates.items():
        distribution = sum(series) / len(years)
        for key in diffs:
            lo, hi = distribution[key].quantile([.025, .975])
            d = diffs[key]
            summary.append(dict(metric=key, block=block, draws=DRAWS, estimate=d.mean(),
                                lo95=lo, hi95=hi, negative=(d < -1e-9).sum(),
                                positive=(d > 1e-9).sum(), ties=(d.abs() <= 1e-9).sum()))
    pd.DataFrame(folds).to_csv(root / "calendar.csv", index=False)
    pd.concat(decisions).to_csv(root / "choices.csv", index=False)
    diffs.to_csv(root / "fold_contrasts.csv", index_label="year")
    pd.DataFrame(summary).to_csv(root / "intervals.csv", index=False)
    for name, rows, group in (("forecast", fc, ["model"]), ("trading", trade, ["model", "rule"])):
        frame = pd.concat(rows, ignore_index=True)
        frame.to_csv(root / f"{name}_by_fold.csv", index=False)
        frame.drop(columns="year").groupby(group).mean(numeric_only=True).to_csv(root / f"{name}_means.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    summarize_folds(parser.parse_args().out)
