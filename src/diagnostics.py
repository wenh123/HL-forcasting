"""Replay the four-fund experiment from local checkpoints and price paths."""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge

from src.extension import origins, read_daily
from src.revision_common import to_price
from src.train import y_scaler_stats
from src.walk_forward import SEEDS, YEARS, H, L, fold_data, make_decoder, verify_fit

FUNDS = ("SPY", "QQQ", "IWM", "GLD")


def fix(p):
    h, low, c = p
    return np.stack([np.maximum(h, c), np.minimum(low, c), c])


def replay(raw, x, base, sc, weights, kind):
    """Only paths ever violating order can change. Replay that subset in matched CPU pairs."""
    invalid = ((raw[0] < raw[2]) | (raw[1] > raw[2])).any(axis=1)
    new = fix(raw)
    paired = new.copy()
    n = int(invalid.sum())
    if n == 0:
        return new, paired, n, 0.0, 0.0
    model = make_decoder(kind, sc)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval()
    mu, sd = y_scaler_stats(sc, "cpu")

    def clip_hook(module, inputs):
        z = inputs[0]
        h, low, c = (z * sd + mu).unbind(-1)
        z2 = z.clone()
        z2[..., 0] = torch.where(h < c, (c - mu[0]) / sd[0], z[..., 0])
        z2[..., 1] = torch.where(low > c, (c - mu[1]) / sd[1], z[..., 1])
        return (z2,)

    def run():
        z = torch.cat([model.predict(batch, H) for batch in x[invalid].split(64)])
        return np.stack(to_price(z.numpy(), sc, base[invalid]))

    with torch.no_grad():
        control = run()
        handle = model.tgt_proj.register_forward_pre_hook(clip_hook)
        try:
            alt = run()
        finally:
            handle.remove()
    np.testing.assert_array_equal(control[:, :, 0], alt[:, :, 0])
    scale = base[None, invalid, None]
    dev = np.abs(control - raw[:, invalid]) / scale * 1e4
    paired[:, invalid] = fix(control)
    new[:, invalid] = fix(alt)
    assert new.min() > 0 and np.isfinite(new).all()
    return new, paired, n, dev.mean(), dev.max()


def direct_baselines(data, xt, base):
    # Direct log ratios relative to the origin close. Score a close-preserving repair.
    ds = data["ds_train"]
    idx = np.asarray(ds.indices)
    train = data["train_df"]
    X = ds.X[idx[:, None] + np.arange(1 - L, 1)].reshape(len(idx), -1).astype(float)
    Y = train[["High", "Low", "Close"]].to_numpy()[idx[:, None] + np.arange(1, H + 1)]
    z = np.log(Y / train.Close.to_numpy()[idx, None, None])
    valid = data["ds_val"]
    vi = np.asarray(valid.indices)
    vx = valid.X[vi[:, None] + np.arange(1 - L, 1)].reshape(len(vi), -1).astype(float)
    v = data["val_df"]
    target = v[["High", "Low"]].to_numpy()[vi[:, None] + np.arange(1, H + 1)].transpose(2, 0, 1)

    def convert(y, anchor):
        return fix((anchor[:, None, None] * np.exp(y.reshape(-1, H, 3))).transpose(2, 0, 1))

    candidates = {}
    for lam in (0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0):
        mdl = Ridge(alpha=len(idx) * lam).fit(X, z.reshape(len(idx), -1))
        vv = convert(mdl.predict(vx), v.Close.to_numpy()[vi])
        candidates[lam] = (abs(vv[:2] - target).mean(), mdl)
    best = min(candidates, key=lambda k: candidates[k][0])

    def apply(k):
        return convert(
            candidates[k][1].predict(xt.reshape(len(xt), -1).numpy().astype(float)), base
        )

    level = base[:, None, None] * np.exp(np.median(z, axis=0))
    return apply(0.01), apply(best), level.transpose(2, 0, 1), best


def evaluate(sym, year, args):
    root = (args.spy_results if sym == "SPY" else args.archive / sym / "results") / str(year)
    fits = (args.spy if sym == "SPY" else args.archive / sym / "fits") / str(year)
    scdata = fold_data(year, sym, args.market)
    sc = scdata["sc"]
    loader, bars, t = origins(
        read_daily(args.market, sym), L, sc, f"{year}-01-01", f"{year + 1}-12-31"
    )
    x = torch.cat([a for a, _ in loader])
    base = t["b0"]
    out = args.out / sym / str(year)
    out.mkdir(parents=True, exist_ok=True)
    paths = {}
    paths["fixedridge"], paths["ridge"], paths["historical"], lam = direct_baselines(
        scdata, x, base
    )
    paths["persistence"] = np.repeat(bars[["High", "Low", "Close"]].values.T[:, :, None], H, axis=2)
    fold = json.loads((root / "fold.json").read_text())
    if fold.get("symbol", "SPY") != sym or fold["year"] != year or fold["origins"] != len(base):
        raise ValueError(f"Wrong fold in {root}")
    soft = fold["soft"]
    if soft not in ("soft05", "soft20"):
        raise ValueError(f"Unexpected penalty in {root}")
    meta = []
    with np.load(root / "predictions.npz") as z:
        np.testing.assert_array_equal(z["dates"], t["dates"])
        for name, kind in [("plain", "plain"), ("soft", soft), ("hard", "hard")]:
            members = np.stack([z[f"{name}_{s}"] for s in SEEDS])
            raw = np.median(members, axis=0)
            paths[name] = raw
            if name == "hard":
                paths["hard_mean"] = members.mean(0)
                continue
            paths[name + "_after"] = fix(raw)
            paths[name + "_before"] = np.median([fix(r) for r in members], axis=0)
            projected = []
            controls = []
            for seed, r in zip(SEEDS, members):
                run = fits / f"{kind}-{seed}"
                verify_fit(json.loads((run / "fit.json").read_text()), sym, year, kind, seed)
                p, q, n, avg, mx = replay(r, x, base, sc, run / "model.pt", kind)
                meta.append(
                    dict(
                        symbol=sym,
                        year=year,
                        head=name,
                        seed=seed,
                        affected=n,
                        replay_mean_bp=avg,
                        replay_max_bp=mx,
                    )
                )
                projected.append(p)
                controls.append(q)
            paths[name + "_paired"] = np.median(controls, axis=0)
            paths[name + "_feedback"] = np.median(projected, axis=0)
    losses = {"Date": t["dates"]}
    rows = []
    old = pd.read_csv(root / "losses.csv")
    np.testing.assert_array_equal(pd.to_datetime(old.Date).to_numpy(), t["dates"])
    np.testing.assert_allclose(old.origin_close, base)
    scale = 1e4 / base[:, None]
    for key, (h, low, c) in paths.items():
        assert np.isfinite([h, low, c]).all() and min(h.min(), low.min(), c.min()) > 0
        eH = (h - t["aH"]) * scale
        eL = (low - t["aL"]) * scale
        err = (abs(eH) + abs(eL)) / 2
        mid = abs(eH + eL) / 2
        half = abs(eH - eL) / 2
        np.testing.assert_allclose(err, np.maximum(mid, half), atol=1e-9)
        bad = (h < c) | (c < low)
        if key not in ("plain", "soft"):
            assert not bad.any()
        losses[key] = err.mean(1)
        losses[key + "_width"] = 2 * half.mean(1)
        losses[key + "_first"] = err[:, :5].mean(1)
        losses[key + "_last"] = err[:, 15:].mean(1)
        oldkey = key + "_median" if key in ("hard", "soft", "plain") else key
        if oldkey in old:
            np.testing.assert_allclose(losses[key], old[oldkey] * scale[:, 0], atol=1e-8)
        shift = ((c - h).clip(min=0) + (low - c).clip(min=0)) * scale / 2
        for a, b in [(0, H), (0, 1), (0, 5), (5, 15), (15, 30)]:
            v = np.s_[:, a:b]
            rows.append(
                dict(
                    symbol=sym,
                    year=year,
                    model=key,
                    ridge_lambda=lam,
                    start=a + 1,
                    end=b,
                    origins=len(h),
                    loss=err[v].mean(),
                    mid=mid[v].mean(),
                    half=half[v].mean(),
                    excess=(err - mid)[v].mean(),
                    dominant=(mid[v] >= half[v]).mean() * 100,
                    violation=bad[v].mean() * 100,
                    distortion=shift[v].mean(),
                    width=((h - low) * scale)[v].mean(),
                    peak30=(h.argmax(1) == 29).mean() * 100,
                )
            )
    pd.DataFrame(losses).to_csv(out / "loss.csv", index=False)
    pd.DataFrame(meta).to_csv(out / "replay.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
    print(
        sym,
        year,
        len(base),
        sum(r["affected"] for r in meta),
        max(r["replay_max_bp"] for r in meta),
        flush=True,
    )


if __name__ == "__main__":
    logging.disable(logging.INFO)
    torch.set_num_threads(3)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--spy-results", type=Path, required=True)
    for name in ("archive", "spy", "market", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a new output directory to avoid mixing runs")
    for sym in FUNDS:
        for year in YEARS:
            evaluate(sym, year, args)
