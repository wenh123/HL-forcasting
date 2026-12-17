"""Section 4.3 re-run: two ablations of the revised full-history decoder-only Transformer on SPY,
L in {10, 60, 90}, H = 30, seeds 42/123/456/789/2024, test-set 30-step autoregressive forecasts.

  4.3.1 geometric inputs: Proposed (y1..y4 + log volume, SmoothL1(0.1) + lambda=0.2; verified
        checkpoints reused) vs Baseline (raw Open/High/Low/Close/log-volume inputs, z-scored on
        the training split, same model/objective, trained here).
  4.3.2 joint High/Low/Close targets (verified checkpoints) vs a Close-only target (d_out=1,
        SmoothL1(0.1), no structural penalty since it has no High/Low outputs, trained here);
        paired Close-channel price errors, Delta = Close-only - Joint (positive favors joint).

    /workspace/hl_venv/bin/python src/run_ablations.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd

from src.revision_common import LS, ROOT, SEEDS, run_pool, summarize

OUT = ROOT / "results_revised"
GEO_M = ["HgeL_pct", "CinLH_pct", "LER_raw_pct", "High_MAE", "Low_MAE", "Close_MAE",
         "High_RMSE", "Low_RMSE", "Close_RMSE"]


def main():
    import logging
    logging.disable(logging.INFO)
    jobs = [(k, L, s) for k in ("decoder", "raw", "close") for L in LS for s in SEEDS]
    res = {(r["kind"], r["L"], r["seed"]): r for r in run_pool(jobs, workers=4, threads=2)}

    rows = []
    for L in LS:
        for kind, name in [("decoder", "Proposed (geometric features)"),
                           ("raw", "Baseline (raw OHLCV, geometric features removed)")]:
            for s in SEEDS:
                r = res[(kind, L, s)]
                rows.append({"variant": name, "inputs": "+".join(r["x_cols"]), "L": L, "H": 30,
                             "seed": s, **{m: r[m] for m in GEO_M}})
    geo = pd.DataFrame(rows)
    geo.to_csv(OUT / "ablation_geometry_5seed.csv", index=False)
    geo_s = summarize(geo, ["variant", "L"], GEO_M)
    geo_s.to_csv(OUT / "ablation_geometry_summary.csv", index=False)

    rows = []
    for L in LS:
        for s in SEEDS:
            j, c = res[("decoder", L, s)], res[("close", L, s)]
            rows.append({"L": L, "H": 30, "seed": s,
                         "Joint_Close_MAE": j["Close_MAE"], "CloseOnly_Close_MAE": c["Close_MAE"],
                         "dMAE": c["Close_MAE"] - j["Close_MAE"],
                         "Joint_Close_RMSE": j["Close_RMSE"], "CloseOnly_Close_RMSE": c["Close_RMSE"],
                         "dRMSE": c["Close_RMSE"] - j["Close_RMSE"]})
    hc = pd.DataFrame(rows)
    hc.to_csv(OUT / "ablation_hl_vs_close_5seed.csv", index=False)
    hc_m = ["Joint_Close_MAE", "CloseOnly_Close_MAE", "dMAE", "Joint_Close_RMSE",
            "CloseOnly_Close_RMSE", "dRMSE"]
    hc_s = summarize(hc, ["L"], hc_m)
    hc_s["dMAE_positive_seeds"] = hc.groupby("L")["dMAE"].apply(lambda v: int((v > 0).sum())).values
    hc_s["dRMSE_positive_seeds"] = hc.groupby("L")["dRMSE"].apply(lambda v: int((v > 0).sum())).values
    hc_s.to_csv(OUT / "ablation_hl_vs_close_summary.csv", index=False)

    pd.set_option("display.width", 250)
    print(geo_s.round(3).to_string())
    print(hc.round(3).to_string())
    print(hc_s.round(3).to_string())


if __name__ == "__main__":
    main()
