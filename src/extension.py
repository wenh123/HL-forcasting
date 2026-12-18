"""Frozen SPY extension. Fit on the original CSV only, then score cached market histories."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from . import config
from .data import OHLCVDataset, add_relative_targets, apply_features, apply_scalers, load_ohlcv_csv
from .inference import calc_atr, enforce_ohlc_physical_constraints
from .model import DecoderOnlyTSModel
from .revision_common import (BATCH, H, LS, SEEDS, EncDecTSModel, ITransformerTS,
                              build_data, fit_model, predict_all, price_metrics, to_price)
from .run_study import compare

LAST_BAR = pd.Timestamp("2026-12-16")
CUTOFF = pd.Timestamp("2025-09-16")
ASSETS = ("SPY", "QQQ", "IWM", "GLD")
JOBS = ([("decoder", L, s) for L in LS for s in SEEDS] +
        [(kind, 10, s) for kind in ("encdec", "itrans", "raw", "close", "unpenalized") for s in SEEDS])


def read_daily(folder, symbol, *, last_bar=LAST_BAR):
    """Read the unadjusted close field. Only use distributions in cash-flow checks."""
    payload = json.loads((folder / f"{symbol}-daily.json").read_text())
    result = payload["chart"]["result"][0]
    if result["meta"]["symbol"] != symbol:
        raise ValueError("Market identifier mismatch")
    if result["meta"].get("currency") != "USD":
        raise ValueError("USD quotes required")
    frame = pd.DataFrame(result["indicators"]["quote"][0]).rename(columns=str.title)
    frame["Date"] = pd.to_datetime(result["timestamp"], unit="s").normalize()
    frame = frame.loc[frame.Date <= last_bar].copy()
    if not frame.Date.is_monotonic_increasing or frame.Date.duplicated().any():
        raise ValueError("Non-monotonic or duplicate daily observations")
    if frame.empty or frame.Date.iloc[-1] != last_bar or frame.isna().any().any():
        raise ValueError("Incomplete history")
    if ((frame.Low <= 0) | (frame.Volume < 0) | (frame.High < frame[["Open", "Close"]].max(axis=1))
            | (frame.Low > frame[["Open", "Close"]].min(axis=1))).any():
        raise ValueError("Invalid prices or volumes")
    if last_bar == LAST_BAR and (frame.Date > CUTOFF).sum() != 315:
        raise ValueError("Expected 315 subsequent sessions")
    dividends = result.get("events", {}).get("dividends", {})
    cash = {}
    for event in dividends.values():
        date = pd.Timestamp(event["date"], unit="s").normalize()
        if date <= last_bar and date not in frame.Date.values:
            raise ValueError("Distribution outside observed calendar")
        cash[date] = cash.get(date, 0.) + event["amount"]
    frame["Dividend"] = frame.Date.map(cash).fillna(0.)
    if symbol == "SPY":
        old = load_ohlcv_csv(config.CSV_PATH)
        archive = frame.loc[frame.Date <= CUTOFF]
        np.testing.assert_array_equal(archive.Date, old.Date)
        np.testing.assert_allclose(archive.Close, old.Close, rtol=0., atol=.000051)
        # Preserve the supplied prices, rounding and volumes up to the cutoff.
        for col in old.columns:
            frame.loc[archive.index, col] = old[col].to_numpy()
    return frame


def origins(frame, L, scaler, first, end):
    """Use the existing scaler and observable pre-period history. Never resplit extended data."""
    d = add_relative_targets(frame.copy()).iloc[1:].reset_index(drop=True)
    x, y = apply_scalers(apply_features(d), scaler)
    ds = OHLCVDataset(x, y, L, H)
    pos = np.array(ds.indices)
    dates = d.Date.to_numpy()
    keep = (dates[pos] >= np.datetime64(first)) & (dates[pos + H] <= np.datetime64(end))
    loader = DataLoader(Subset(ds, np.flatnonzero(keep)), batch_size=BATCH)
    pos = pos[keep]
    if not len(pos):
        raise ValueError("No complete paths in evaluation period")
    future = pos[:, None] + np.arange(1, H + 1)
    actual = {"b0": d.Close.to_numpy()[pos], "dates": dates[pos],
              "aH": d.High.to_numpy()[future], "aL": d.Low.to_numpy()[future],
              "aC": d.Close.to_numpy()[future]}
    bars = d.iloc[pos].reset_index(drop=True)
    bars["ATR"] = calc_atr(d).to_numpy()[pos]
    return loader, bars, actual


def distribution_check(bars, trades):
    """Ex-date cash per share on overnight holdings. Reinvest at next entry only."""
    cash = bars.Dividend.to_numpy().cumsum()
    bh = (bars.Close.iloc[-1] + cash[-1] - cash[0]) / bars.Close.iloc[0] - 1
    friction = (config.FEE_BPS + config.SLIPPAGE_BPS) / 1e4
    multiple = 1.
    for t in trades.itertuples():
        received = cash[t.exit_idx] - cash[t.entry_idx]
        multiple *= (t.exit_price * (1 - friction) + received) / (t.entry_price * (1 + friction))
    return 100 * (multiple - 1), 100 * bh


def score(model, L, scaler, frame, first, end, out, trade):
    loader, bars, truth = origins(frame, L, scaler, first, end)
    start = time.perf_counter()
    high, low, close = to_price(predict_all(model, loader), scaler, truth["b0"])
    elapsed = time.perf_counter() - start
    for path in (high, low, close):
        if path is not None and (not np.isfinite(path).all() or path.min() <= 0):
            raise ValueError("Invalid price path")
    scores = price_metrics(high, low, close, truth)
    scores.update(first=str(bars.Date.iloc[0].date()), last=str(bars.Date.iloc[-1].date()),
                  inference_s=elapsed)
    out.mkdir(parents=True, exist_ok=True)
    losses = pd.DataFrame({"Date": bars.Date, "Close": np.abs(close - truth["aC"]).mean(1)})
    if high is not None:
        for label, h, l in (("model", high, low),
                            ("persistence", bars.High.to_numpy()[:, None], bars.Low.to_numpy()[:, None])):
            losses[label] = (np.abs(h - truth["aH"]) + np.abs(l - truth["aL"])).mean(1) / 2
        scores["persistence"] = losses.persistence.mean()
        scores["skill_pct"] = 100 * (1 - scores["AvgHL_MAE"] / scores["persistence"])
        losses["invalid"] = 100 * ((high < low) | (close > high) | (close < low)).mean(1)
        np.savez_compressed(out / "paths.npz", high=high, low=low, close=close,
                            dates=bars.Date.to_numpy())
    losses.to_csv(out / "origin_errors.csv", index=False)
    if trade:
        h, l, _ = enforce_ohlc_physical_constraints(high, low, close)
        periods = {"full": len(bars)}
        if first == "2022-03-11":
            periods["stress"] = int((bars.Date <= "2022-10-12").sum())
        for label, n in periods.items():
            folder = out / label
            sample = bars.iloc[:n]
            summary = compare(sample, h[:n], l[:n], close[:n], folder, 3, [.5, 2, 5, 10], "sl", 30, 1000)
            path = folder / "trades.csv"
            trades = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["Strategy"])
            for idx, name in summary.Strategy.items():
                entered = trades.loc[trades.Strategy == name]
                sensitivity, bh = distribution_check(sample, entered)
                summary.loc[idx, "cash_return_pct"] = sensitivity
                summary.loc[idx, "cash_bh_pct"] = bh
            summary.to_csv(folder / "summary.csv", index=False)
    return scores


def fit_one(kind, L, seed, weights):
    data = build_data(L, "raw" if kind == "raw" else "geometric")
    weight = 0 if kind in ("close", "unpenalized") else .05
    architecture = "decoder" if kind == "unpenalized" else kind
    model, info = fit_model(architecture, L, seed, data, weight=weight)
    prefix = weights / f"{kind}-{L}-{seed}"
    torch.save(model.state_dict(), prefix.with_suffix(".pt"))
    info.update(kind=kind, L=L, seed=seed, loss="smooth_l1", beta=.1,
                weight=weight)
    prefix.with_suffix(".json").write_text(json.dumps(info, indent=2))


def evaluate_one(kind, L, seed, weights, market, out):
    key = f"{kind}-{L}-{seed}"
    prefix = weights / key
    info = json.loads(prefix.with_suffix(".json").read_text())
    if (info["kind"], info["L"], info["seed"], info["loss"], info["weight"], info["beta"]) != (
            kind, L, seed, "smooth_l1", 0 if kind in ("close", "unpenalized") else .05, .1):
        raise ValueError("Mismatched checkpoint settings")
    if kind == "encdec":
        model = EncDecTSModel()
    elif kind == "itrans":
        model = ITransformerTS(L)
    else:
        model = DecoderOnlyTSModel(d_out=1 if kind == "close" else 3)
    model.load_state_dict(torch.load(prefix.with_suffix(".pt"), map_location="cpu", weights_only=True))
    scaler = build_data(L, "raw" if kind == "raw" else "geometric")["sc"]
    symbols = ASSETS if kind == "decoder" and L == 10 else ["SPY"]
    rows = []
    for symbol in symbols:
        data = read_daily(market, symbol)
        periods = [("later", "2025-09-17", str(LAST_BAR.date()))]
        if symbol == "SPY":
            periods.insert(0, ("historical", "2022-03-11", str(CUTOFF.date())))
        for period, first, end in periods:
            folder = out / key / symbol / period
            scores = score(model, L, scaler, data, first, end, folder,
                           trade=kind in ("decoder", "encdec", "itrans"))
            rows.append(dict(**info, symbol=symbol, period=period, **scores))
    pd.DataFrame(rows).to_csv(out / key / "scores.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["fit", "score"])
    parser.add_argument("--market", type=Path, default=Path("market"))
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--out", type=Path, default=Path("extension"))
    parser.add_argument("--job", choices=[f"{m}-{L}-{s}" for m, L, s in JOBS])
    args = parser.parse_args()
    if hashlib.sha256(Path(config.CSV_PATH).read_bytes()).hexdigest() != (
            "57e1d8e7fc2f52c720a298c9724f6340ee793b18a4f31162e049bf793d7bd2b2"):
        raise ValueError("Original SPY history changed. Revalidate before fitting.")
    torch.set_num_threads(3)
    args.weights.mkdir(parents=True, exist_ok=True)
    for kind, L, seed in JOBS:
        key = f"{kind}-{L}-{seed}"
        if args.job and args.job != key:
            continue
        if args.stage == "fit":
            if (args.weights / f"{key}.pt").exists():
                raise FileExistsError(key)
            fit_one(kind, L, seed, args.weights)
        else:
            (args.out / key).mkdir(parents=True, exist_ok=False)
            evaluate_one(kind, L, seed, args.weights, args.market, args.out)


if __name__ == "__main__":
    main()
