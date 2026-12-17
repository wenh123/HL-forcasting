"""Data loading, feature/target construction, scaling, and dataset/dataloader assembly.

Split out of main.ipynb (#step1).
"""
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from .config import logger


def load_ohlcv_csv(path: str, add_tech_indicators: bool = False) -> pd.DataFrame:
    logger.info(f"正在讀取 CSV: {path}")
    df = pd.read_csv(path, sep="|")

    df = df.loc[:, ~df.columns.astype(str).str.fullmatch(r"\s*")]
    alias_map = {
        "date": "Date", "timestamp": "Date", "time": "Date",
        "open": "Open", "high": "High", "low": "Low",
        "close": "Close", "adj close": "Close", "adj_close": "Close", "adjclose": "Close",
        "volume": "Volume", "vol": "Volume",
    }
    lower_to_orig = {c.lower(): c for c in df.columns}
    rename_dict = {lower_to_orig[k]: v for k, v in alias_map.items() if k in lower_to_orig}
    df = df.rename(columns=rename_dict)

    need = ["Date", "Open", "High", "Low", "Close"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"CSV 缺少必要欄位: {missing}；現有欄位: {list(df.columns)}")

    if "Volume" not in df.columns:
        logger.warning("CSV 沒有 Volume 欄位，使用預設值 0")
        df["Volume"] = 0.0
    need.append("Volume")

    n0 = len(df)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", utc=False)
    for c in ["Open", "High", "Low", "Close", "Volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=need)
    df = df.drop_duplicates(subset=["Date"]).sort_values("Date").reset_index(drop=True)

    invalid = (
        (df["Open"] <= 0) | (df["High"] <= 0) | (df["Low"] <= 0) | (df["Close"] <= 0) |
        (df["Volume"] < 0) | (df["High"] < df["Low"]) |
        (df["Open"] > df["High"]) | (df["Open"] < df["Low"]) |
        (df["Close"] > df["High"]) | (df["Close"] < df["Low"])
    )
    if invalid.any():
        logger.warning(f"發現 {invalid.sum()} 筆不合理價格(含<=0)或成交量，已移除")
        df = df[~invalid].reset_index(drop=True)

    n1 = len(df)
    if n1 != n0:
        logger.info(f"清洗後剩餘 {n1} 筆（移除 {n0 - n1} 筆）")

    if add_tech_indicators:
        try:
            from ta import add_all_ta_features
            df = add_all_ta_features(
                df, open="Open", high="High", low="Low", close="Close", volume="Volume", fillna=True
            )
            logger.info("已添加技術指標")
        except ImportError:
            raise ImportError("需要安裝 'ta' 套件方可添加技術指標")

    return df


def add_relative_targets(df: pd.DataFrame, base_col: str = "Close", method: str = "ratio") -> pd.DataFrame:
    prev_close = df[base_col].shift(1)
    if method == "ratio":
        df["High_rel"] = (df["High"] / prev_close) - 1.0
        df["Low_rel"] = (df["Low"] / prev_close) - 1.0
        df["Close_rel"] = (df["Close"] / prev_close) - 1.0
    elif method == "diff":
        df["High_rel"] = df["High"] - prev_close
        df["Low_rel"] = df["Low"] - prev_close
        df["Close_rel"] = df["Close"] - prev_close
    else:
        raise ValueError("method 必須是 'ratio' 或 'diff'")
    return df


def apply_features(df, eps: float = 1e-8, logit_clip: float = 1e-3):
    """Build input features y1..y4 (Reviewer #1, Point 1: independent logit clipping).

    y1 = log(Low), y2 = log(High - Low) use `eps` (1e-8) only to guard the log.
    y3 / y4 are logits of the relative position of Open / Close inside [Low, High].
    Previously lambda_o / lambda_c were clipped to [eps, 1 - eps] with eps = 1e-8,
    so whenever Open/Close touched Low or High the logit jumped to about +/-18.42.
    Those spikes inflated the training-set standard deviation used by the Z-score
    standardisation. `logit_clip` (default 1e-3) is now a separate threshold, so
    y3 / y4 are bounded by +/-log((1 - 1e-3) / 1e-3) ~= +/-6.9068.
    """
    if not (0.0 < logit_clip < 0.5):
        raise ValueError(f"logit_clip 必須介於 0 與 0.5 之間，收到 {logit_clip}")
    df = df.copy()

    df['y1'] = np.log(df['Low'] + eps)

    df['y2'] = np.log(df['High'] - df['Low'] + eps)

    h_l_range = (df['High'] - df['Low'] + eps)
    # Numerical stabilisation: bound the relative positions away from 0/1 with
    # logit_clip (not eps) to mitigate extreme logit outliers before Z-scoring.
    lambda_o = ((df['Open'] - df['Low']) / h_l_range).clip(logit_clip, 1.0 - logit_clip)
    lambda_c = ((df['Close'] - df['Low']) / h_l_range).clip(logit_clip, 1.0 - logit_clip)

    df['y3'] = np.log(lambda_o / (1 - lambda_o))
    df['y4'] = np.log(lambda_c / (1 - lambda_c))

    return df


@dataclass
class Scalers:
    x_scaler: StandardScaler
    y_scalers: Dict[str, StandardScaler] = field(default_factory=dict)
    x_cols: List[str] = field(default_factory=lambda: ["Open", "High", "Low", "Close", "Volume"])
    y_cols: List[str] = field(default_factory=lambda: ["High", "Low", "Close"])
    train_minmax: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    dataset_minmax: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    target_mode: str = "absolute"
    relative_def: str = "ratio"
    base_col: str = "Close"

    def update_x_cols(self, df: pd.DataFrame):
        deny = set(["Date", "High_rel", "Low_rel", "Close_rel", "Open", "High", "Low", "Close"])
        base = ["y1", "y2", "y3", "y4", "Volume"]
        xcols = [c for c in base if c in df.columns]
        extras = [c for c in df.columns if c not in deny and c not in xcols]
        self.x_cols = xcols + extras
        logger.info(f"更新 x_cols 共 {len(self.x_cols)} 欄: {self.x_cols[:8]}...")

    def inverse_transform_y(self, Y: np.ndarray, col: str) -> np.ndarray:
        if col not in self.y_scalers:
            raise ValueError(f"未知的 y_col: {col}")
        scaler = self.y_scalers[col]
        orig_shape = Y.shape
        if Y.ndim == 3:
            Y2 = Y.reshape(-1, 1)
        elif Y.ndim == 2:
            Y2 = Y
        elif Y.ndim == 1:
            Y2 = Y.reshape(-1, 1)
        else:
            raise ValueError(f"不支援的 Y 維度：{Y.ndim}")
        Y_inv = scaler.inverse_transform(Y2)
        return Y_inv.reshape(orig_shape)

    def relative_to_raw(self, Y_rel: np.ndarray, base: np.ndarray) -> np.ndarray:
        if self.relative_def == "ratio":
            return base * (1.0 + Y_rel)
        elif self.relative_def == "diff":
            return base + Y_rel
        else:
            raise ValueError("relative_def 必須是 'ratio' 或 'diff'")


def fit_scalers(train_df: pd.DataFrame, scalers: Optional[Scalers] = None) -> Scalers:
    if scalers is None:
        scalers = Scalers(StandardScaler())

    df_log = train_df.copy()
    df_log["Volume"] = np.log1p(df_log["Volume"])
    scalers.update_x_cols(train_df)

    x_data = df_log[scalers.x_cols].values
    scalers.x_scaler.fit(x_data)

    if scalers.target_mode == "absolute":
        src_high = train_df["High"].values.reshape(-1, 1)
        src_low = train_df["Low"].values.reshape(-1, 1)
        src_close = train_df["Close"].values.reshape(-1, 1)
    else:
        need_cols = ["High_rel", "Low_rel", "Close_rel"]
        if any(c not in train_df.columns for c in need_cols):
            raise ValueError("relative 目標需要先在『整體 df』呼叫 add_relative_targets() 並保留 High_rel/Low_rel/Close_rel")
        src_high = train_df["High_rel"].values.reshape(-1, 1)
        src_low = train_df["Low_rel"].values.reshape(-1, 1)
        src_close = train_df["Close_rel"].values.reshape(-1, 1)

    scalers.y_scalers["High"] = StandardScaler().fit(src_high)
    scalers.y_scalers["Low"] = StandardScaler().fit(src_low)
    scalers.y_scalers["Close"] = StandardScaler().fit(src_close)

    for k in ["High", "Low", "Close"]:
        sc = scalers.y_scalers[k]
        logger.info(f"Fitted y_scaler[{k}] mean={sc.mean_[0]:.6f}, std={sc.scale_[0]:.6f}")

    return scalers


def apply_scalers(df: pd.DataFrame, scalers: Scalers) -> Tuple[np.ndarray, np.ndarray]:
    df_log = df.copy()
    df_log["Volume"] = np.log1p(df_log["Volume"])
    X = scalers.x_scaler.transform(df_log[scalers.x_cols].values).astype(np.float32)

    if scalers.target_mode == "absolute":
        y_src = df[["High", "Low", "Close"]].values
    else:
        need = ["High_rel", "Low_rel", "Close_rel"]
        if any(c not in df.columns for c in need):
            raise ValueError("relative 目標需要 add_relative_targets()，且包含 High_rel/Low_rel/Close_rel")
        y_src = df[["High_rel", "Low_rel", "Close_rel"]].values

    y_high_z = scalers.y_scalers["High"].transform(y_src[:, [0]])
    y_low_z = scalers.y_scalers["Low"].transform(y_src[:, [1]])
    y_close_z = scalers.y_scalers["Close"].transform(y_src[:, [2]])
    Y = np.concatenate([y_high_z, y_low_z, y_close_z], axis=1).astype(np.float32)

    logger.info(f"apply_scalers: X={X.shape}, Y={Y.shape}（Y 最後維度=3: High/Low/Close）")
    return X, Y


class OHLCVDataset(Dataset):
    def __init__(self, X: np.ndarray, Y: np.ndarray, L: int, H: int, dates: Optional[pd.Series] = None):
        super().__init__()
        assert X.ndim == 2 and Y.ndim == 2 and X.shape[0] == Y.shape[0]
        self.X, self.Y, self.L, self.H = X, Y, int(L), int(H)
        self.dates = dates.reset_index(drop=True) if dates is not None else None
        N = len(X)
        self.indices = list(range(self.L - 1, N - self.H))
        if not self.indices:
            raise ValueError(f"無有效序列 (L={L}, H={H}, N={N})")
        logger.info(f"OHLCVDataset: L={L}, H={H}, 樣本數={len(self.indices)}")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx: int):
        t = self.indices[idx]
        x_hist = self.X[t - self.L + 1: t + 1]
        y_seq = self.Y[t + 1: t + 1 + self.H]
        return torch.from_numpy(x_hist), torch.from_numpy(y_seq)


def train_val_test_split(df: pd.DataFrame, train_ratio=0.7, val_ratio=0.15,
                          date_splits: Optional[pd.Timestamp] = None,
                          min_samples_per_set: Optional[int] = None):
    assert 0 < train_ratio < 1 and 0 < val_ratio < 1 and train_ratio + val_ratio < 1
    if date_splits:
        train_end, val_end = pd.to_datetime(date_splits[0]), pd.to_datetime(date_splits[1])
        train_df = df[df["Date"] <= train_end].copy()
        val_df = df[(df["Date"] > train_end) & (df["Date"] <= val_end)].copy()
        test_df = df[df["Date"] > val_end].copy()
    else:
        N = len(df)
        n_train = int(N * train_ratio)
        n_val = int(N * val_ratio)
        train_df = df.iloc[:n_train].copy()
        val_df = df.iloc[n_train:n_train + n_val].copy()
        test_df = df.iloc[n_train + n_val:].copy()

    for name, d in [("train", train_df), ("val", val_df), ("test", test_df)]:
        assert len(d) > 0, f"{name} split 為空"
        assert d["Date"].is_monotonic_increasing, f"{name} 日期未單調遞增，請檢查排序"

    assert train_df["Date"].max() < val_df["Date"].min(), "train/val 邊界重疊或順序錯誤"
    assert val_df["Date"].max() < test_df["Date"].min(), "val/test 邊界重疊或順序錯誤"

    if min_samples_per_set:
        for name, d in [("訓練集", train_df), ("驗證集", val_df), ("測試集", test_df)]:
            if len(d) < min_samples_per_set:
                raise ValueError(f"{name} 資料量 {len(d)} 不足")

    logger.info(f"資料切分: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
    return train_df, val_df, test_df


def make_dataloaders(csv_path: str, L: int, H: int, batch_size=64, num_workers=None,
                      add_tech_indicators=False, date_splits=None,
                      target_mode: str = "relative",
                      relative_def: str = "ratio"):

    df = load_ohlcv_csv(csv_path, add_tech_indicators=add_tech_indicators)

    if target_mode == "relative":
        df = add_relative_targets(df, base_col="Close", method=relative_def)
        df = df.dropna(subset=["High_rel", "Low_rel", "Close_rel"]).reset_index(drop=True)

    min_samples = L + H
    train_df, val_df, test_df = train_val_test_split(df, 0.7, 0.15, date_splits, min_samples)

    train_df = apply_features(train_df)
    val_df = apply_features(val_df)
    test_df = apply_features(test_df)

    scalers = Scalers(StandardScaler(), target_mode=target_mode, relative_def=relative_def, base_col="Close")
    scalers.y_cols = ["High", "Low", "Close"]

    scalers = fit_scalers(train_df, scalers)

    X_train, Y_train = apply_scalers(train_df, scalers)
    X_val, Y_val = apply_scalers(val_df, scalers)
    X_test, Y_test = apply_scalers(test_df, scalers)

    scalers.train_minmax = {
        "High": (float(train_df["High"].min()), float(train_df["High"].max())),
        "Low": (float(train_df["Low"].min()), float(train_df["Low"].max()))
    }
    scalers.dataset_minmax = {
        "High": (float(df["High"].min()), float(df["High"].max())),
        "Low": (float(df["Low"].min()), float(df["Low"].max()))
    }

    ds_train = OHLCVDataset(X_train, Y_train, L, H, dates=train_df["Date"])
    ds_val = OHLCVDataset(X_val, Y_val, L, H, dates=val_df["Date"])
    ds_test = OHLCVDataset(X_test, Y_test, L, H, dates=test_df["Date"])

    if num_workers is None:
        num_workers = min(os.cpu_count() or 1, 4)
    bs = min(batch_size, len(ds_train)) if len(ds_train) > 0 else 1
    pin = torch.cuda.is_available()

    dl_train = DataLoader(ds_train, batch_size=bs, shuffle=True,
                           num_workers=num_workers, drop_last=False, pin_memory=pin)
    dl_val = DataLoader(ds_val, batch_size=bs, shuffle=False,
                         num_workers=num_workers, drop_last=False, pin_memory=pin)
    dl_test = DataLoader(ds_test, batch_size=bs, shuffle=False,
                          num_workers=num_workers, drop_last=False, pin_memory=pin)

    return dl_train, dl_val, dl_test, scalers
