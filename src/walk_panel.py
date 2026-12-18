"""Combine QQQ, IWM and GLD after separate fits, preserving common test dates."""
import argparse
import json
from pathlib import Path

import pandas as pd

from .summarize_extension import BLOCKS, DRAWS
from .walk_forward import YEARS
from .walk_summary import effects

SYMBOLS = ("QQQ", "IWM", "GLD")


def panel_effects(samples, year, block, draws):
    """Average contrasts, synchronizing resamples by year and date position."""
    dates = samples[0][0].index
    if len(samples) != len(SYMBOLS) or not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("Expected three assets and unique, ordered dates")
    points, replicates = [], []
    for loss, daily in samples:
        if not (dates.equals(loss.index) and dates[1:].equals(daily.index)):
            raise ValueError(f"Misaligned calendar in {year}")
        # effects uses the same year-dependent seeds on each aligned series.
        observed, sampled = effects(loss, daily, year, block, draws)
        points.append(observed)
        replicates.append(sampled)
    return sum(points) / len(samples), sum(replicates) / len(samples)


def summarize_panel(root):
    folders = {s: root / s / "results" for s in SYMBOLS}
    points, intervals = [], []
    draws = {b: [] for b in BLOCKS}
    for year in YEARS:
        samples = []
        for symbol, folder in folders.items():
            path = folder / str(year)
            meta = json.loads((path / "fold.json").read_text())
            if (meta["symbol"], meta["year"]) != (symbol, year):
                raise ValueError(f"Wrong asset or fold in {path}")
            samples.append([pd.read_csv(path / name, index_col="Date")
                            for name in ("losses.csv", "daily.csv")])
        for block in BLOCKS:
            point, bootstrap = panel_effects(samples, year, block, DRAWS)
            draws[block].append(bootstrap)
            if block == 30:
                points.append(point.rename(year))
    contrasts = pd.DataFrame(points)
    by_asset = pd.concat([pd.read_csv(path / "fold_contrasts.csv").assign(symbol=s)
                          for s, path in folders.items()])
    expected = by_asset.groupby("year").mean(numeric_only=True)
    pd.testing.assert_frame_equal(contrasts, expected, check_names=False, atol=1e-9)
    for block, samples in draws.items():
        distribution = sum(samples) / len(YEARS)
        for metric in contrasts:
            lo, hi = distribution[metric].quantile([.025, .975])
            d = by_asset[metric]
            intervals.append(dict(metric=metric, block=block, draws=DRAWS, estimate=d.mean(),
                                  lo95=lo, hi95=hi, negative=(d < -1e-9).sum(),
                                  positive=(d > 1e-9).sum(), ties=(d.abs() <= 1e-9).sum()))
    out = root / "panel"
    out.mkdir(exist_ok=True)
    by_asset.to_csv(out / "asset_contrasts.csv", index=False)
    contrasts.to_csv(out / "fold_contrasts.csv", index_label="year")
    pd.DataFrame(intervals).to_csv(out / "intervals.csv", index=False)
    for name, keys in (("forecast", ["model"]), ("trading", ["model", "rule"])):
        rows = pd.concat([pd.read_csv(p / f"{name}_means.csv").assign(symbol=s)
                          for s, p in folders.items()])
        rows.to_csv(out / f"{name}_assets.csv", index=False)
        rows.groupby(keys).mean(numeric_only=True).to_csv(out / f"{name}_means.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    summarize_panel(parser.parse_args().root)
