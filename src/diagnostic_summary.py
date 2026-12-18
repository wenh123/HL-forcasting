"""Rebuild the fixed-midpoint comparison and paired circular bootstrap."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import block_indices
from .diagnostics import FUNDS, YEARS


def contrasts(frame):
    effects = {}
    for suffix in ("", "_width", "_first", "_last"):
        for model in (
            "soft",
            "plain",
            "historical",
            "persistence",
            "ridge",
            "hard_mean",
            "soft_feedback",
            "plain_feedback",
        ):
            effects["hard-" + model + suffix] = frame["hard" + suffix] - frame[model + suffix]
    for head in ("soft", "plain"):
        effects[head + "_feedback-paired"] = frame[head + "_feedback"] - frame[head + "_paired"]
        effects[head + "_after-raw"] = frame[head + "_after"] - frame[head]
    return pd.DataFrame(effects)


def bootstrap(values, block, seed, draws=2000):
    """Sum circular blocks using prefix sums, truncating the last block."""
    n = len(values)
    starts = block_indices(n, block, draws, seed)[:, ::block]
    lengths = np.minimum(block, n - np.arange(0, n, block))
    cumulative = np.vstack([np.zeros(values.shape[1]), np.tile(values, (2, 1)).cumsum(0)])
    return (cumulative[starts + lengths] - cumulative[starts]).sum(1) / n


def benchmark(full):
    table = full.pivot_table(index="symbol", columns="model", values="loss").loc[list(FUNDS)]
    hard = full.loc[full.model == "hard"].groupby("symbol")[["mid", "excess"]].mean()
    result = table[["persistence", "historical", "ridge", "hard"]].copy()
    result["difference"] = result.hard - result.historical
    result["midpoint"] = hard.mid
    result["ceiling"] = hard.excess
    result.loc["extra"] = result.loc[["QQQ", "IWM", "GLD"]].mean()
    np.testing.assert_allclose(result.hard - result.midpoint, result.ceiling, atol=1e-9)
    return result


def summarize(root):
    paths = [root / s / str(y) for s in FUNDS for y in YEARS]
    for name in ("metrics", "replay"):
        frame = pd.concat([pd.read_csv(p / (name + ".csv")) for p in paths])
        frame.to_csv(root / (name + ".csv"), index=False)
    full = pd.read_csv(root / "metrics.csv").query("start == 1 and end == 30")
    if len(full) != 28 * 16 or full.duplicated(["symbol", "year", "model"]).any():
        raise ValueError("Expected 16 distinct methods per fund and fold")
    table = benchmark(full)
    table.to_csv(root / "table5.csv")
    points, panel = [], []
    for year in YEARS:
        frames = []
        for symbol in FUNDS:
            path = root / symbol / str(year) / "loss.csv"
            frame = pd.read_csv(path, index_col="Date")
            if not (
                frame.index.is_unique
                and frame.index.is_monotonic_increasing
                and np.isfinite(frame.values).all()
            ):
                raise ValueError(f"Invalid date index or non-finite loss in {path}")
            if frames and not frames[0].index.equals(frame.index):
                raise ValueError(f"Misaligned calendars in {year}")
            effect = contrasts(frame)
            metrics = full[(full.symbol == symbol) & (full.year == year)].set_index("model")
            if len(metrics) != 16 or not (metrics.origins == len(frame)).all():
                raise ValueError(f"Incomplete fold in {path}")
            for head in ("soft", "plain"):
                if (
                    effect[head + "_after-raw"].abs().mean()
                    > metrics.loc[head, "distortion"] + 1e-8
                ):
                    raise ValueError(f"Repair bound exceeded in {path}")
            frames.append(effect)
        frames.append(sum(frames[1:]) / 3)
        panel.append(np.stack([f.values for f in frames]))
        for symbol, effect in zip((*FUNDS, "extra"), frames):
            points.append(dict(symbol=symbol, year=year, **effect.mean()))
    pd.DataFrame(points).to_csv(root / "fold_effects.csv", index=False)
    estimates = np.mean([fold.mean(axis=1) for fold in panel], axis=0)
    rows = []
    for block in (15, 30, 60):
        # Identical seed and calendar within each fold synchronize all methods and funds.
        draws = np.mean(
            [np.stack([bootstrap(f, block, y) for f in fold]) for y, fold in zip(YEARS, panel)],
            axis=0,
        )
        low, high = np.quantile(draws, [0.025, 0.975], axis=1)
        for i, symbol in enumerate((*FUNDS, "extra")):
            for j, key in enumerate(effect.columns):
                rows.append(
                    dict(
                        symbol=symbol,
                        block=block,
                        metric=key,
                        estimate=estimates[i, j],
                        lo=low[i, j],
                        hi=high[i, j],
                    )
                )
    pd.DataFrame(rows).to_csv(root / "intervals.csv", index=False)
    print(table.round(4).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    summarize(parser.parse_args().root)
