"""Model selection, price alignment, and autoregressive inference for backtesting.

Split out of main.ipynb (#step4, the setup/inference portion before the
trading strategies run). Produces the (pred_df, P_raw, P_close, ...) inputs
that backtest.py's strategy functions consume.
"""
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .config import ATR_N, SLIPPAGE_BPS_BASE, SLIPPAGE_BPS_K_ATR


def standardize_ohlcv_cols(df: pd.DataFrame) -> pd.DataFrame:
    lower = {c: str(c).strip().lower() for c in df.columns}

    def _pick(cands):
        for c in df.columns:
            if lower[c] in cands:
                return c
        for c in df.columns:
            for k in cands:
                if k in lower[c]:
                    return c
        return None

    c_date = _pick({"date", "datetime", "timestamp", "time"})
    c_open = _pick({"open"})
    c_high = _pick({"high"})
    c_low = _pick({"low"})
    c_close = _pick({"close", "adj close", "adj_close", "close*"})
    c_volume = _pick({"volume", "vol"})

    out = pd.DataFrame(index=df.index)
    out["Date"] = (pd.to_datetime(df[c_date], errors="coerce")
                   if c_date else
                   pd.to_datetime(range(len(df)), unit="D", origin="1970-01-01"))
    if c_close is None:
        raise ValueError("CSV missing close/adj close column")
    out["Close"] = pd.to_numeric(df[c_close], errors="coerce")
    out["Open"] = pd.to_numeric(df[c_open], errors="coerce") if c_open else out["Close"].copy()
    out["High"] = pd.to_numeric(df[c_high], errors="coerce") if c_high else out["Close"].copy()
    out["Low"] = pd.to_numeric(df[c_low], errors="coerce") if c_low else out["Close"].copy()
    if c_volume:
        out["Volume"] = pd.to_numeric(df[c_volume], errors="coerce")
    out["Open"] = out["Open"].fillna(out["Close"])
    out = out.dropna(subset=["Open", "High", "Low", "Close"]).sort_values("Date").reset_index(drop=True)
    return out


def calc_atr(df: pd.DataFrame, n: int = ATR_N) -> pd.Series:
    h, l, c = df["High"].values, df["Low"].values, df["Close"].values
    prev_c = np.roll(c, 1)
    prev_c[0] = c[0]
    tr = np.maximum.reduce([h - l, np.abs(h - prev_c), np.abs(l - prev_c)])
    atr = pd.Series(pd.Series(tr).rolling(n, min_periods=1).mean().values, index=df.index)
    return atr


def dynamic_slippage_bps(atr_series: pd.Series, close_series: pd.Series) -> pd.Series:
    atr_pct = (atr_series / close_series).replace(0, np.nan).fillna(0.0) * 100.0
    out = (SLIPPAGE_BPS_BASE + SLIPPAGE_BPS_K_ATR * atr_pct).astype(float)
    assert (out >= 0).all()
    return out


def enforce_ohlc_physical_constraints(
    high: np.ndarray, low: np.ndarray,
    close: np.ndarray, open_: np.ndarray
):
    H = np.asarray(high, dtype=np.float64)
    L = np.asarray(low, dtype=np.float64)
    C = np.asarray(close, dtype=np.float64)
    O = np.asarray(open_, dtype=np.float64)
    if O.ndim == 2 and O.shape[1] == 1:
        O = np.repeat(O, C.shape[1], axis=1)
    H_corr = np.maximum(H, np.maximum(O, C))
    L_corr = np.minimum(L, np.minimum(O, C))
    return H_corr, L_corr, C


def inverse_y_block_hl(y_z: np.ndarray, sc, base0: np.ndarray) -> np.ndarray:
    def inv1(yz, col):
        return sc.y_scalers[col].inverse_transform(
            yz.reshape(-1, 1)).reshape(yz.shape)

    ycols = list(sc.y_cols)
    jH, jL = ycols.index("High"), ycols.index("Low")
    rel_H = inv1(y_z[..., jH], "High")
    rel_L = inv1(y_z[..., jL], "Low")
    N, H = rel_H.shape

    if "Close" in ycols:
        jC = ycols.index("Close")
        rel_C = inv1(y_z[..., jC], "Close")
        base_seq = np.empty((N, H), dtype=np.float64)
        cur = base0.astype(np.float64).copy()
        for h in range(H):
            base_seq[:, h] = cur
            cur = cur * (1.0 + rel_C[:, h]) if sc.relative_def == "ratio" else cur + rel_C[:, h]
    else:
        base_seq = np.repeat(base0[:, None], H, axis=1)

    out = np.empty((N, H, 2), dtype=np.float64)
    if sc.relative_def == "ratio":
        out[..., 0] = base_seq * (1.0 + rel_H)
        out[..., 1] = base_seq * (1.0 + rel_L)
    else:
        out[..., 0] = base_seq + rel_H
        out[..., 1] = base_seq + rel_L
    return out


def inverse_close_block(y_z: np.ndarray, sc, base0: np.ndarray) -> np.ndarray:
    def inv1(yz, col):
        return sc.y_scalers[col].inverse_transform(
            yz.reshape(-1, 1)).reshape(yz.shape)

    ycols = list(sc.y_cols)
    jC = ycols.index("Close")
    rel_C = inv1(y_z[..., jC], "Close")
    N, H = rel_C.shape
    out = np.empty((N, H), dtype=np.float64)
    cur = base0.astype(np.float64).copy()
    for h in range(H):
        cur = cur * (1.0 + rel_C[:, h]) if sc.relative_def == "ratio" else cur + rel_C[:, h]
        out[:, h] = cur
    return out


def compute_val_loss(model, dl_val, device: torch.device) -> float:
    """Teacher-forced MSE of `model` against dl_val, matching train.py's training objective."""
    model = model.to(device)
    model.eval()
    loss_fn = nn.MSELoss()
    loss_sum, n = 0.0, 0
    with torch.no_grad():
        for x_hist, y_seq in dl_val:
            x_hist, y_seq = x_hist.to(device), y_seq.to(device)
            pred = model(x_hist, y_seq)
            loss = loss_fn(pred, y_seq)
            loss_sum += loss.item() * x_hist.size(0)
            n += x_hist.size(0)
    return loss_sum / max(1, n)


def select_model(
    global_models: Dict, global_scalers: Dict,
    global_dl_val: Dict, global_dl_test: Dict,
    holds, eval_split: str,
    entry_where: str, exit_where: str, min_hold_days: int,
    fee_bps: float, slippage_bps: float,
    device: torch.device,
):
    if len(global_models) == 0:
        raise RuntimeError("GLOBAL_MODELS not found. Please finish Step 3 first.")

    assert min_hold_days >= 1
    assert fee_bps >= 0 and slippage_bps >= 0
    assert entry_where.lower() in ("open", "close")
    assert exit_where.lower() in ("open", "close")
    assert eval_split in ("val", "test")

    max_hold = max(holds)
    all_H = sorted(set(H_ for _, H_ in global_models.keys()))
    qualifying_H = [h for h in all_H if h >= max_hold]
    if qualifying_H:
        H_CHOSEN = min(qualifying_H)
    else:
        H_CHOSEN = max(all_H)
        print(f"[WARN] 沒有 H >= {max_hold} 的模型，退而使用 H={H_CHOSEN} 中最佳的 L；"
              f"請確認 HOLDS={holds} 不超過模型 H={H_CHOSEN}。")

    L_candidates = sorted(L_ for (L_, H_) in global_models.keys() if H_ == H_CHOSEN)
    if len(L_candidates) == 1:
        L_CHOSEN = L_candidates[0]
        print(f"[INFO] Only one L candidate for H={H_CHOSEN}: L={L_CHOSEN}")
    else:
        val_losses = {}
        for L_ in L_candidates:
            dl_v = global_dl_val.get((L_, H_CHOSEN)) if global_dl_val else None
            if dl_v is None:
                continue
            val_losses[L_] = compute_val_loss(global_models[(L_, H_CHOSEN)], dl_v, device)
        if val_losses:
            L_CHOSEN = min(val_losses, key=val_losses.get)
            print(f"[INFO] Model selection by validation-set MSE across L for H={H_CHOSEN}:")
            for L_ in sorted(val_losses):
                marker = "  <== chosen" if L_ == L_CHOSEN else ""
                print(f"    L={L_:4d}  val_loss={val_losses[L_]:.6f}{marker}")
        else:
            L_CHOSEN = L_candidates[0]
            print(f"[WARN] 找不到 H={H_CHOSEN} 的驗證集 dataloader，退而使用最小 L={L_CHOSEN}。")

    print(f"[INFO] Using model: L={L_CHOSEN}, H={H_CHOSEN}; HOLDS={holds}")

    for K in holds:
        if K > H_CHOSEN:
            print(f"[WARN] HOLDS 中的 K={K} 超過模型 H={H_CHOSEN}，"
                  f"超出部分的預測步數不存在，策略結果不可信。請調整 HOLDS。")

    model = global_models[(L_CHOSEN, H_CHOSEN)].to(device).eval()
    scalers = global_scalers[(L_CHOSEN, H_CHOSEN)]

    if eval_split == "val":
        if global_dl_val is None or (L_CHOSEN, H_CHOSEN) not in global_dl_val:
            raise RuntimeError("GLOBAL_DL_VAL missing. Please modify Step 3 to store dl_val.")
        dl_used = global_dl_val[(L_CHOSEN, H_CHOSEN)]
    else:
        dl_used = global_dl_test[(L_CHOSEN, H_CHOSEN)]

    return model, scalers, dl_used, L_CHOSEN, H_CHOSEN


def run_inference(
    model, scalers, dl_used, H_chosen: int,
    csv_path: str, eval_split: str, device: torch.device,
    atr_n: int, cost_model: str,
    oos_stress_test: bool, oos_start: str, oos_end: str,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, int, int, pd.Series, Optional[pd.Series], Optional[pd.Series]]:
    try:
        full_df = pd.read_csv(csv_path, sep="|")
    except Exception:
        full_df = pd.read_csv(csv_path)
    full_df = standardize_ohlcv_cols(full_df)

    ds = dl_used.dataset
    t_list = list(ds.indices)
    dates_t = ds.dates.iloc[t_list].reset_index(drop=True)

    pred_df = dates_t.to_frame(name="Date").merge(full_df, on="Date", how="left", sort=False)
    if pred_df.isnull().any().any():
        raise RuntimeError(f"Found {pred_df.isnull().any(axis=1).sum()} missing rows when aligning by Date.")
    pred_df = pred_df.reset_index(drop=True)
    print(f"[ALIGN] pred_df ready: N={len(pred_df)}, "
          f"range {pred_df['Date'].min()} ~ {pred_df['Date'].max()}")

    all_pred_hl_blocks, all_pred_close_blocks = [], []
    cursor = 0

    with torch.no_grad():
        for x_hist, _y_seq in dl_used:
            x_hist = x_hist.to(device)
            y_hat = model.predict(x_hist, H_chosen)
            y_hat_np = y_hat.detach().cpu().numpy()
            B = y_hat_np.shape[0]

            pred_batch = pred_df.iloc[cursor:cursor + B]
            if len(pred_batch) != B:
                raise RuntimeError(f"Batch misalignment: cursor={cursor}, B={B}")

            base0 = pred_batch["Close"].to_numpy(dtype=np.float64)
            open_base = pred_batch["Open"].to_numpy(dtype=np.float64)[:, None]
            cursor += B

            y_hat_hl_raw = inverse_y_block_hl(y_hat_np, scalers, base0)
            y_hat_close_raw = inverse_close_block(y_hat_np, scalers, base0)

            H_corr, L_corr, C_corr = enforce_ohlc_physical_constraints(
                y_hat_hl_raw[..., 0], y_hat_hl_raw[..., 1],
                y_hat_close_raw, open_base
            )
            all_pred_hl_blocks.append(np.stack([H_corr, L_corr], axis=-1))
            all_pred_close_blocks.append(C_corr)

    assert cursor == len(pred_df), f"Cursor mismatch: cursor={cursor}, pred_df={len(pred_df)}"

    P_raw = np.concatenate(all_pred_hl_blocks, axis=0)
    P_close = np.concatenate(all_pred_close_blocks, axis=0)

    assert P_raw.shape[0] == len(pred_df) == P_close.shape[0]
    assert P_raw.shape[1] == P_close.shape[1]

    idx_high, idx_low = 0, 1
    print("[OK] Inference blocks aligned: P_raw", P_raw.shape, "P_close", P_close.shape)

    if oos_stress_test:
        pred_df = pred_df[
            (pred_df["Date"] >= pd.Timestamp(oos_start)) &
            (pred_df["Date"] <= pd.Timestamp(oos_end))
        ].reset_index(drop=True)

        oos_mask = (
            (dates_t >= pd.Timestamp(oos_start)) &
            (dates_t <= pd.Timestamp(oos_end))
        ).values

        P_raw = P_raw[oos_mask]
        P_close = P_close[oos_mask]

        print(f"[STRESS TEST] {oos_start} ~ {oos_end}: N={len(pred_df)}")
        assert len(pred_df) == P_raw.shape[0] == P_close.shape[0], "OOS filter mismatch"
    else:
        print(f"[INFO] No date filter applied, using full {eval_split} split.")

    atr_series_raw = calc_atr(pred_df, atr_n)
    atr_series_entry = atr_series_raw.copy()

    if cost_model == "atr_dynamic":
        dyn_slip_raw = dynamic_slippage_bps(atr_series_raw, pred_df["Close"])
        dyn_slip_bps_entry = dyn_slip_raw.copy()
        dyn_slip_bps_exit = dyn_slip_raw.copy()
    else:
        dyn_slip_bps_entry = None
        dyn_slip_bps_exit = None

    return pred_df, P_raw, P_close, idx_high, idx_low, atr_series_entry, dyn_slip_bps_entry, dyn_slip_bps_exit
