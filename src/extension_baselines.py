"""Deterministic baselines for the frozen SPY study."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .extension import ASSETS, CUTOFF, H, LAST_BAR, build_data, origins, price_metrics, read_daily
from .run_arch_comparison import COLS, fit_vecm, vecm_paths


def baselines(market, out):
    out.mkdir(parents=True, exist_ok=True)
    A, c, p, spec = fit_vecm()
    (out / "vecm_spec.json").write_text(json.dumps(spec, indent=2))
    sc = build_data(10)["sc"]
    rows, histories = [], []
    for symbol in ASSETS:
        df = read_daily(market, symbol)
        canonical = df[["Date", "Open", "High", "Low", "Close", "Volume", "Dividend"]]
        histories.append(dict(symbol=symbol, rows=len(df), first=df.Date.min(), last=df.Date.max(),
                              sha256=hashlib.sha256(canonical.to_csv(index=False, float_format="%.8f",
                                                                    lineterminator="\n").encode()).hexdigest()))
        if symbol == "SPY":
            calendar = df.Date[df.Date > CUTOFF].to_numpy()
        np.testing.assert_array_equal(calendar, df.Date[df.Date > CUTOFF])
        periods = [("later", "2025-09-17", LAST_BAR)]
        if symbol == "SPY":
            periods.insert(0, ("historical", "2022-03-11", CUTOFF))
        for label, start, end in periods:
            _, bars, truth = origins(df, 10, sc, start, end)
            pos = pd.Index(df.Date).get_indexer(bars.Date)
            paths = {"persistence": np.repeat(bars[COLS].to_numpy()[:, None, :], H, axis=1)}
            if symbol == "SPY":
                paths["vecm"] = vecm_paths(A, c, p, np.log(df[COLS].to_numpy()), pos)
            for name, path in paths.items():
                scores = price_metrics(*path.transpose(2, 0, 1), truth)
                rows.append(dict(symbol=symbol, period=label, kind=name, **scores))
    pd.DataFrame(histories).to_csv(out / "inputs.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "baselines.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", type=Path, default=Path("market"))
    parser.add_argument("--out", type=Path, default=Path("extension"))
    args = parser.parse_args()
    baselines(args.market, args.out)
