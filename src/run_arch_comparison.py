"""Section 4.1.2 re-run: VECM vs encoder-decoder Transformer vs iTransformer vs decoder-only
Transformer on SPY, L in {10, 60, 90}, H = 30, seeds 42/123/456/789/2024, test-set
30-step price-space errors (USD).

    /workspace/hl_venv/bin/python src/run_arch_comparison.py

Outputs:
  results_revised/arch_comparison_5seed.csv     (one row per model x L x seed; VECM one row per L)
  results_revised/arch_comparison_summary.csv   (mean / sample SD over seeds; VECM SD = 0)
  results_revised/vecm_spec.json
  /workspace/eaai_review/figures_261217/model_comparison_mae.png
  /workspace/eaai_review/figures_261217/model_comparison_rmse.png
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from src.revision_common import (H, LS, ROOT, SEEDS, build_data, price_metrics, run_pool,
                                 summarize, test_origins)

OUT = ROOT / "results_revised"
FIG = Path("/workspace/eaai_review/figures_261217")
COLS = ["High", "Low", "Close"]
METRICS = ["High_MAE", "Low_MAE", "Close_MAE", "AvgHL_MAE", "High_RMSE", "Low_RMSE",
           "Close_RMSE", "AvgHL_RMSE", "HgeL_pct", "CinLH_pct", "LER_raw_pct"]
MODELS = [("vecm", "VECM"), ("encdec", "Encoder-Decoder Transformer"),
          ("itrans", "iTransformer"), ("decoder", "Decoder-Only Transformer")]


def fit_vecm():
    """VECM on training-split log High/Low/Close only (zero look-ahead)."""
    from statsmodels.tsa.vector_ar.vecm import VECM, select_coint_rank, select_order
    tr = build_data(LS[0])["train_df"]              # train split does not depend on L
    y = np.log(tr[COLS].to_numpy(np.float64))
    order = select_order(y, maxlags=9, deterministic="co")
    p = int(min(max(order.aic, 1), 9))             # k_ar_diff, capped so p+1 <= min(L) = 10
    rank = select_coint_rank(y, det_order=0, k_ar_diff=p, method="trace", signif=0.05)
    r = int(max(1, min(rank.rank, 2)))
    res = VECM(y, k_ar_diff=p, coint_rank=r, deterministic="co").fit()
    A = res.var_rep                                  # (p+1, K, K) levels-VAR representation
    c = res.det_coef[:, 0]
    # self-check: our levels recursion reproduces statsmodels' own forecast from the train end
    hist = list(y[-(p + 1):])
    own = []
    for _ in range(H):
        nxt = c + sum(A[i] @ hist[-1 - i] for i in range(p + 1))
        own.append(nxt); hist.append(nxt)
    err = float(np.max(np.abs(np.array(own) - res.predict(steps=H))))
    assert err < 1e-8, err
    spec = {"variables": "log High, log Low, log Close", "sample": "training split only",
            "train_start": str(tr["Date"].iloc[0].date()), "train_end": str(tr["Date"].iloc[-1].date()),
            "n_train": int(len(tr)), "k_ar_diff_AIC": p, "johansen_trace_rank_5pct": int(rank.rank),
            "coint_rank_used": r, "deterministic": "co (constant outside the cointegration relation)",
            "recursion_check_max_abs_err": err}
    return A, c, p, spec


def vecm_eval(A, c, p, L):
    data = build_data(L)
    o = test_origins(data)
    logp = np.log(data["df"][COLS].to_numpy(np.float64))
    N = len(o["pos"])
    hist = np.stack([logp[o["pos"] - k] for k in range(p, -1, -1)], axis=1)   # (N, p+1, 3), last = origin
    assert p + 1 <= L
    fc = np.empty((N, H, 3))
    for h in range(H):
        nxt = c[None, :] + sum(hist[:, -1 - i, :] @ A[i].T for i in range(p + 1))
        fc[:, h, :] = nxt
        hist = np.concatenate([hist[:, 1:, :], nxt[:, None, :]], axis=1)
    P = np.exp(fc)
    r = {"kind": "vecm", "L": L, "H": H, "seed": "deterministic"}
    r.update(price_metrics(P[..., 0], P[..., 1], P[..., 2], o))
    r["first_origin"] = str(pd.Timestamp(o["dates"][0]).date())
    return r


def plot(summ, metric, ylabel, fname):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})
    colors = {"vecm": "#9e9e9e", "encdec": "#4c72b0", "itrans": "#dd8452", "decoder": "#2a9d55"}
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=300)
    x = np.arange(len(LS)); w = 0.2
    for i, (k, name) in enumerate(MODELS):
        s = summ[summ.model == k].set_index("L").loc[LS]
        m, sd = s[f"{metric}_mean"].to_numpy(), s[f"{metric}_sd"].to_numpy()
        bars = ax.bar(x + (i - 1.5) * w, m, w, yerr=sd, capsize=3, color=colors[k],
                      edgecolor="black", linewidth=0.5, label=name, error_kw={"elinewidth": 0.8})
        for b, v in zip(bars, m):
            ax.text(b.get_x() + b.get_width() / 2, 0.5, f"{v:.2f}", ha="center", va="bottom",
                    fontsize=6.5, rotation=90, color="white" if k != "vecm" else "black")
    ax.set_xticks(x); ax.set_xticklabels([f"L = {L}" for L in LS])
    ax.set_ylabel(ylabel)
    ax.set_title(f"SPY: {ylabel.split(' (')[0]} by model (H = 30, test set)", fontsize=11)
    ax.grid(axis="y", alpha=0.3, linewidth=0.6); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.text(0.99, 0.01, "Mean ± 1 SD over seeds 42, 123, 456, 789, 2024 (VECM deterministic)",
             ha="right", fontsize=6.5, color="#555555")
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / fname, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    import logging
    logging.disable(logging.INFO)
    jobs = [(k, L, s) for k in ("decoder", "encdec", "itrans") for L in LS for s in SEEDS]
    neural = run_pool(jobs, workers=4, threads=2)
    # the reused decoder-only numbers must equal the verified 5-seed CSV exactly
    ref = pd.read_csv(OUT / "multiseed_L10_L60_L90_all_seeds.csv")
    for r in neural:
        if r["kind"] == "decoder":
            x = ref[(ref.L == r["L"]) & (ref.seed == r["seed"])].iloc[0]
            for a, b in [("High_MAE", "High_MAE_all"), ("Low_MAE", "Low_MAE_all"),
                         ("Close_MAE", "Close_MAE_all"), ("LER_raw_pct", "test_AR_viol")]:
                assert abs(r[a] - x[b]) < 1e-6, (r["L"], r["seed"], a, r[a], x[b])
    A, c, p, spec = fit_vecm()
    (OUT / "vecm_spec.json").write_text(json.dumps(spec, indent=1))
    vecm = [vecm_eval(A, c, p, L) for L in LS]
    df = pd.DataFrame(vecm + neural)
    df["model"] = df["kind"]
    df["model_name"] = df["model"].map(dict(MODELS))
    keep = ["model", "model_name", "L", "H", "seed"] + METRICS + ["n_origins", "first_origin"]
    df = df[keep]
    order = {k: i for i, (k, _) in enumerate(MODELS)}
    df = df.sort_values(["L", "model"], key=lambda s: s.map(order) if s.name == "model" else s,
                        kind="stable").reset_index(drop=True)
    df.to_csv(OUT / "arch_comparison_5seed.csv", index=False)
    summ = summarize(df, ["model", "model_name", "L"], METRICS)
    summ.loc[summ.model == "vecm", [c for c in summ.columns if c.endswith("_sd")]] = 0.0
    summ.to_csv(OUT / "arch_comparison_summary.csv", index=False)
    plot(summ, "AvgHL_MAE", "Average High/Low 30-step price MAE (USD)", "model_comparison_mae.png")
    plot(summ, "AvgHL_RMSE", "Average High/Low 30-step price RMSE (USD)", "model_comparison_rmse.png")
    pd.set_option("display.width", 250)
    print(json.dumps(spec, indent=1))
    print(summ[["model", "L", "n_seeds"] + [f"{m}_{s}" for m in ("High_MAE", "Low_MAE", "Close_MAE", "AvgHL_MAE", "AvgHL_RMSE", "LER_raw_pct") for s in ("mean", "sd")]].round(3).to_string())


if __name__ == "__main__":
    main()
