"""Shared code for the EAAI-26-34307 revision re-runs (Sections 4.1.2 and 4.3).

Everything here reuses the revised pipeline in src/data.py, src/model.py and
src/train.py: same SPY CSV (config.CSV_PATH), chronological 70/15/15 split,
training-only StandardScalers, clipped-logit geometric inputs (logit_clip=1e-3),
relative High/Low/Close targets, SmoothL1(beta=0.1) + lambda=0.2 structural
penalty, early stopping on validation main loss, and the same 30-step
price-space reconstruction used by struct_penalty_work/collect_multiseed.py
(Close path compounded from the origin close; High/Low of step h relative to
the predicted close of step h-1).

Job kinds (run_job):
  decoder  -> train the full-history decoder from scratch
  encdec   -> Pre-LN encoder-decoder Transformer, capacity matched, trained here
  itrans   -> iTransformer (variate tokens, GAP over tokens, unified projection)
  raw      -> decoder-only, raw OHLCV inputs (geometric features removed)
  close    -> decoder-only, Close-only target (d_out=1), SmoothL1(beta=0.1), no penalty
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.data import (OHLCVDataset, Scalers, add_relative_targets, apply_features,  # noqa: E402
                      apply_scalers, fit_scalers, load_ohlcv_csv, train_val_test_split)
from src.model import DecoderOnlyTSModel, PositionalEncoding  # noqa: E402
from src.train import CLOSE_COL, train_one_model, y_scaler_stats  # noqa: E402

H = 30
LS = [10, 60, 90]
SEEDS = [42, 123, 456, 789, 2024]
STRUCT_WEIGHT = 0.2
BETA = 0.1
EPOCHS, PATIENCE, LR, BATCH = 40, 6, 1e-3, 64     # = src/train.py defaults
D_MODEL, NHEAD, NUM_LAYERS, D_FF, DROPOUT = (config.MODEL_D_MODEL, config.MODEL_NHEAD,
                                             config.MODEL_NUM_LAYERS, config.MODEL_D_FF,
                                             config.MODEL_DROPOUT)
RUN_DIR = ROOT / "results_audit"
RAW_X_COLS = ["Open", "High", "Low", "Close", "Volume"]


# --------------------------------------------------------------------------- data
def build_data(L, feature_mode="geometric", csv_path=config.CSV_PATH, date_splits=None, frame=None):
    """Same steps as data.make_dataloaders(); feature_mode='raw' swaps inputs for raw OHLCV."""
    df = load_ohlcv_csv(csv_path) if frame is None else frame.copy()
    df = add_relative_targets(df, base_col="Close", method="ratio")
    df = df.dropna(subset=["High_rel", "Low_rel", "Close_rel"]).reset_index(drop=True)
    tr, va, te = train_val_test_split(df, 0.7, 0.15, date_splits, L + H)
    tr, va, te = apply_features(tr), apply_features(va), apply_features(te)
    sc = Scalers(StandardScaler(), target_mode="relative", relative_def="ratio", base_col="Close")
    sc.y_cols = ["High", "Low", "Close"]
    sc = fit_scalers(tr, sc)
    if feature_mode == "raw":
        sc.x_cols = list(RAW_X_COLS)
        tr_log = tr.copy()
        tr_log["Volume"] = np.log1p(tr_log["Volume"])
        sc.x_scaler = StandardScaler().fit(tr_log[sc.x_cols].values)   # training split only
    elif feature_mode != "geometric":
        raise ValueError(feature_mode)
    out = {"df": df, "train_df": tr, "val_df": va, "test_df": te, "sc": sc}
    for name, d in [("train", tr), ("val", va), ("test", te)]:
        X, Y = apply_scalers(d, sc)
        out[f"ds_{name}"] = OHLCVDataset(X, Y, L, H, dates=d["Date"])
    return out


def loaders(data, seed):
    bs = min(BATCH, len(data["ds_train"]))
    dl_tr = DataLoader(data["ds_train"], batch_size=bs, shuffle=True, num_workers=0)
    dl_va = DataLoader(data["ds_val"], batch_size=bs, shuffle=False, num_workers=0)
    dl_te = DataLoader(data["ds_test"], batch_size=bs, shuffle=False, num_workers=0)
    return dl_tr, dl_va, dl_te


def test_origins(data, split="test"):
    """Forecast-origin positions in the full df, origin closes, and actual 30-step paths."""
    ds, df = data["ds_" + split], data["df"]
    dates = ds.dates.iloc[list(ds.indices)]
    idx = {d: i for i, d in enumerate(df["Date"])}
    pos = np.array([idx[d] for d in dates])
    fut = pos[:, None] + 1 + np.arange(H)[None, :]
    return {"pos": pos, "dates": dates.to_numpy(), "b0": df["Close"].to_numpy(np.float64)[pos],
            "aH": df["High"].to_numpy()[fut], "aL": df["Low"].to_numpy()[fut],
            "aC": df["Close"].to_numpy()[fut]}


# --------------------------------------------------------------------------- price space
def to_price(Z, sc, b0):
    """Standardized relative predictions -> USD paths (High, Low, Close), each (N, H).

    Z has 3 channels [High, Low, Close] or 1 channel [Close] (Close-only model).
    """
    def inv(z, col):
        return sc.y_scalers[col].inverse_transform(z.reshape(-1, 1)).reshape(z.shape)
    if Z.shape[-1] == 1:
        rC = inv(Z[..., 0], "Close"); rH = rL = None
    else:
        rH, rL, rC = inv(Z[..., 0], "High"), inv(Z[..., 1], "Low"), inv(Z[..., 2], "Close")
    N = rC.shape[0]
    prevC = np.empty((N, H)); C = np.empty((N, H)); cur = b0.astype(np.float64).copy()
    for h in range(H):
        prevC[:, h] = cur
        cur = cur * (1.0 + rC[:, h])
        C[:, h] = cur
    if rH is None:
        return None, None, C
    return prevC * (1.0 + rH), prevC * (1.0 + rL), C


def price_metrics(pH, pL, pC, o):
    r = {}
    for nm, p, a in [("High", pH, o["aH"]), ("Low", pL, o["aL"]), ("Close", pC, o["aC"])]:
        if p is None:
            continue
        e = p - a
        r[f"{nm}_MAE"] = float(np.mean(np.abs(e)))
        r[f"{nm}_RMSE"] = float(np.sqrt(np.mean(e ** 2)))
    if pH is not None:
        r["Width_MAE"] = float(np.abs((pH - pL) - (o["aH"] - o["aL"])).mean())
        r["MaxHigh_MAE"] = float(np.abs(pH.max(1) - o["aH"].max(1)).mean())
        r["MinLow_MAE"] = float(np.abs(pL.min(1) - o["aL"].min(1)).mean())
        r["LastPeak_pct"] = float(100 * (pH.argmax(1) == H - 1).mean())
        r["AvgHL_MAE"] = 0.5 * (r["High_MAE"] + r["Low_MAE"])
        r["AvgHL_RMSE"] = 0.5 * (r["High_RMSE"] + r["Low_RMSE"])
        hl_bad = pH < pL
        c_out = (pC > pH) | (pC < pL)
        r["HgeL_pct"] = float(100 * (1 - hl_bad.mean()))
        r["CinLH_pct"] = float(100 * (1 - c_out.mean()))
        r["LER_raw_pct"] = float(100 * (hl_bad | c_out).mean())
    r["n_origins"] = int(len(o["b0"]))
    return r


# --------------------------------------------------------------------------- models
class EncDecTSModel(nn.Module):
    """Pre-LN encoder-decoder Transformer, capacity matched to DecoderOnlyTSModel
    (d_model=128, nhead=8, 2 encoder + 2 decoder layers, d_ff=256, dropout=0.1, GELU).
    Encoder: Linear(x) + PE over the L-day history; decoder: [SOT, y_1..y_{H-1}] + PE with a
    causal mask and cross-attention; teacher forcing in training, autoregressive predict()."""

    def __init__(self, d_in=5, d_out=3):
        super().__init__()
        self.d_out = d_out
        self.in_proj = nn.Linear(d_in, D_MODEL)
        self.tgt_proj = nn.Linear(d_out, D_MODEL)
        self.sot = nn.Parameter(torch.zeros(1, 1, D_MODEL)); nn.init.normal_(self.sot, std=0.02)
        self.pos = PositionalEncoding(D_MODEL, max_len=512)
        self.tf = nn.Transformer(d_model=D_MODEL, nhead=NHEAD, num_encoder_layers=NUM_LAYERS,
                                 num_decoder_layers=NUM_LAYERS, dim_feedforward=D_FF,
                                 dropout=DROPOUT, activation="gelu", batch_first=True,
                                 norm_first=True)
        self.out = nn.Linear(D_MODEL, d_out)

    def encode(self, x):
        return self.tf.encoder(self.pos.add_pe(self.in_proj(x)))

    def decode(self, dec, mem):
        T = dec.size(1)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=dec.device), diagonal=1)
        return self.out(self.tf.decoder(self.pos.add_pe(dec), mem, tgt_mask=mask))

    def forward(self, x, tgt):
        B, Hh, _ = tgt.shape
        dec = torch.cat([self.sot.expand(B, 1, -1), self.tgt_proj(tgt[:, :-1, :])], dim=1)
        return self.decode(dec, self.encode(x))

    @torch.no_grad()
    def predict(self, x, Hh):
        self.eval()
        mem = self.encode(x)
        dec = self.sot.expand(x.size(0), 1, -1)
        outs = []
        for _ in range(Hh):
            y = self.decode(dec, mem)[:, -1, :]
            outs.append(y)
            dec = torch.cat([dec, self.tgt_proj(y).unsqueeze(1)], dim=1)
        return torch.stack(outs, dim=1)


class ITransformerTS(nn.Module):
    """iTransformer adapted as in Section 4.1.2: each input variate's L-step look-back
    series is embedded as one token (Linear(L -> d_model)), a Pre-LN Transformer encoder
    attends across variate tokens, tokens are global-average-pooled, and a unified
    projection outputs the whole H x 3 (High/Low/Close) trajectory in one pass."""

    def __init__(self, L, d_in=5, d_out=3, Hh=H):
        super().__init__()
        self.Hh, self.d_out = Hh, d_out
        self.embed = nn.Linear(L, D_MODEL)
        layer = nn.TransformerEncoderLayer(D_MODEL, NHEAD, D_FF, DROPOUT, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, NUM_LAYERS, norm=nn.LayerNorm(D_MODEL),
                                         enable_nested_tensor=False)
        self.proj = nn.Linear(D_MODEL, Hh * d_out)

    def forward(self, x, tgt=None):
        tok = self.enc(self.embed(x.transpose(1, 2)))       # (B, d_in, d_model)
        return self.proj(tok.mean(dim=1)).view(x.size(0), self.Hh, self.d_out)

    @torch.no_grad()
    def predict(self, x, Hh):
        self.eval()
        return self.forward(x)[:, :Hh, :]


def predict_all(model, dl):
    model.eval()
    P = []
    with torch.no_grad():
        for x, _ in dl:
            P.append(model.predict(x, H).numpy())
    return np.concatenate(P)


# --------------------------------------------------------------------------- jobs
def fit_model(kind, L, seed, data, epochs=EPOCHS, loss="smooth_l1", weight=STRUCT_WEIGHT):
    """All architectures, including the proposed model, use the same training protocol."""
    torch.manual_seed(seed)
    d_in = len(data["sc"].x_cols)
    if kind in ("decoder", "raw", "close"):
        model = DecoderOnlyTSModel(d_in=d_in, d_out=1 if kind == "close" else 3,
                                   d_model=D_MODEL, nhead=NHEAD, num_layers=NUM_LAYERS,
                                   d_ff=D_FF, dropout=DROPOUT)
    elif kind == "encdec":
        model = EncDecTSModel(d_in=d_in)
    elif kind == "itrans":
        model = ITransformerTS(L, d_in=d_in)
    else:
        raise ValueError(kind)
    info = {"parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)}
    dl_tr, dl_va, _ = loaders(data, seed)
    device = torch.device("cpu")
    started = time.perf_counter()
    model, _ = train_one_model(
        model, dl_tr, dl_va, device, epochs, LR, PATIENCE,
        target_slice=CLOSE_COL if kind == "close" else None,
        log_prefix=f"[{kind} L{L} s{seed}] ",
        struct_weight=0.0 if kind == "close" else weight,
        y_stats=None if kind == "close" else y_scaler_stats(data["sc"], device), info=info,
        loss_fn=nn.SmoothL1Loss(beta=BETA) if loss == "smooth_l1" else nn.MSELoss())
    info["train_s"] = time.perf_counter() - started
    return model, info


def forecast(model, data, split, common_L):
    """Align forecast origins, not actual target days, across look-backs."""
    ds = data["ds_" + split]
    skip = common_L - ds.L
    if not 0 <= skip < len(ds):
        raise ValueError("Invalid common look-back or insufficient observations")
    subset = torch.utils.data.Subset(ds, range(skip, len(ds)))
    o = {k: v[skip:] for k, v in test_origins(data, split).items()}
    pred = predict_all(model, DataLoader(subset, batch_size=BATCH))
    paths = to_price(pred, data["sc"], o["b0"])
    if any(not np.isfinite(p).all() for p in paths if p is not None):
        raise ValueError("Nonfinite price forecasts")
    return paths, o


def run_job(kind, L, seed, threads=2):
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    out_json = RUN_DIR / f"{kind}_L{L}_s{seed}.json"
    torch.set_num_threads(threads)
    t0 = time.time()
    data = build_data(L, "raw" if kind == "raw" else "geometric")
    sc = data["sc"]
    model, info = fit_model(kind, L, seed, data)
    start = time.perf_counter()
    (pH, pL, pC), o = forecast(model, data, "test", max(LS))
    info["inference_s"] = time.perf_counter() - start
    res = {"kind": kind, "L": L, "H": H, "seed": seed, "x_cols": list(sc.x_cols)}
    res.update({k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in info.items()})
    res.update(price_metrics(pH, pL, pC, o))
    res["first_origin"] = str(pd.Timestamp(o["dates"][0]).date())
    res["runtime_s"] = round(time.time() - t0, 1)
    out_json.write_text(json.dumps(res, indent=1))
    print(f"DONE {kind} L{L} s{seed}: " + ", ".join(f"{k}={res[k]:.3f}" for k in
          ("High_MAE", "Low_MAE", "Close_MAE") if k in res), flush=True)
    return res


def _job(args):
    return run_job(*args)


def run_pool(jobs, workers=4, threads=2):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    todo = [(k, L, s, threads) for (k, L, s) in jobs]
    # longest first
    todo.sort(key=lambda j: (-j[1], j[0]))
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        return list(ex.map(_job, todo))


def summarize(df, group_cols, metric_cols):
    rows = []
    for key, g in df.groupby(group_cols, sort=False):
        r = dict(zip(group_cols, key if isinstance(key, tuple) else (key,)))
        r["n_seeds"] = len(g)
        for m in metric_cols:
            r[f"{m}_mean"] = g[m].mean()
            r[f"{m}_sd"] = g[m].std(ddof=1) if len(g) > 1 else np.nan
        rows.append(r)
    return pd.DataFrame(rows)
