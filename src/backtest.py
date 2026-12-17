"""Trading strategies, equity-curve construction, and performance metrics.

Split out of main.ipynb (#step4/#step5): the pure/reusable half of the
backtesting logic (trade generation, P&L, and metrics). Inference/alignment
lives in inference.py; report tables and plots live in reporting.py.
"""
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .inference import calc_atr
from .config import (
    ATR_MULT_STOP,
    EXIT_WHERE,
    FEE_BPS,
    INITIAL_CAPITAL,
    POS_SCALE_MAX,
    POSITION_SIZING,
    RISK_FREE_RATE,
    RISK_PER_TRADE_PCT,
    SAME_DAY_PRIORITY,
    SL_BUFFER_BPS,
    SLIPPAGE_BPS,
    TP_BUFFER_BPS,
    USE_POS_SCALE,
)


def get_price(row, which: str = "close") -> float:
    w = which.lower()
    if w == "open":
        return float(row["Open"])
    if w == "close":
        return float(row["Close"])
    if w == "high":
        return float(row["High"])
    if w == "low":
        return float(row["Low"])
    raise ValueError(f"which must be open/close/high/low, got '{which}'")


@dataclass
class TradePlan:
    entry_idx: int
    exit_idx: int
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    entry_price: float
    exit_price: float
    holding_days: int
    horizon_limit: int
    reason: str
    ret_pct: float


def backtest_plan_close_only(
    df: pd.DataFrame, P_close_sig: np.ndarray, hold: int,
    mode: str = "close_peak",
    entry_lag: int = 1, min_hold_days: int = 1,
    allow_overlap: bool = False
) -> pd.DataFrame:
    df = df.reset_index(drop=True).copy()
    n = len(df)
    trades = []
    i = 0
    last_exit = -1

    while i < n - 1:
        if not allow_overlap and last_exit >= 0 and i <= last_exit:
            i = last_exit + 1
            continue
        if i >= len(P_close_sig):
            break

        if mode == "close_peak":
            k_entry = entry_lag
            k_exit = min(int(np.argmax(P_close_sig[i, :hold])) + 1, hold)
        elif mode == "close_trough2peak":
            k_min = int(np.argmin(P_close_sig[i, :hold])) + 1
            k_entry = max(k_min, entry_lag + 1)
            if k_entry < hold:
                window = P_close_sig[i, k_entry:hold]
                k_exit = min(k_entry + int(np.argmax(window)) + 1, hold)
            else:
                k_exit = hold
        else:
            i += 1
            continue

        entry_idx = i + k_entry
        exit_idx = i + k_exit
        if entry_idx >= n - 1 or exit_idx <= entry_idx:
            i += 1
            continue

        last_idx = min(i + hold, n - 1)
        exit_idx = min(exit_idx, last_idx)
        if exit_idx - entry_idx < min_hold_days:
            exit_idx = min(max(entry_idx + min_hold_days, exit_idx), last_idx)
            if exit_idx <= entry_idx:
                i += 1
                continue

        entry_bar = df.loc[entry_idx]
        exit_bar = df.loc[exit_idx]
        entry_price = float(entry_bar["Close"])
        exit_price = float(exit_bar["Close"])

        trades.append(TradePlan(
            entry_idx, exit_idx, entry_bar["Date"], exit_bar["Date"],
            entry_price, exit_price, int(exit_idx - entry_idx), hold,
            "CLOSE_PEAK" if mode == "close_peak" else "CLOSE_T2P",
            (exit_price / entry_price - 1.0) * 100.0
        ))
        last_exit = exit_idx
        i = exit_idx if not allow_overlap else i + 1

    out = pd.DataFrame([t.__dict__ for t in trades])
    if not out.empty:
        out["ret_mult"] = out["exit_price"] / out["entry_price"]
        out["cum_mult"] = out["ret_mult"].cumprod()
        out["win"] = (out["ret_pct"] > 0).astype(int)
        out["pos_scale"] = 1.0
    return out


def backtest_plan_hl_only(
    df: pd.DataFrame, P_raw_sig: np.ndarray, hold: int,
    mode: str = "hl_peak",
    entry_lag: int = 1, min_hold_days: int = 1,
    allow_overlap: bool = False,
    idx_high: int = 0, idx_low: int = 1,
) -> pd.DataFrame:
    df = df.reset_index(drop=True).copy()
    n = len(df)
    trades = []
    i = 0
    last_exit = -1

    while i < n - 1:
        if not allow_overlap and last_exit >= 0 and i <= last_exit:
            i = last_exit + 1
            continue
        if i >= len(P_raw_sig):
            break

        if mode == "hl_peak":
            k_entry = entry_lag
            k_exit = min(int(np.argmax(P_raw_sig[i, :hold, idx_high])) + 1, hold)
        elif mode == "hl_trough2peak":
            k_min = int(np.argmin(P_raw_sig[i, :hold, idx_low])) + 1
            k_entry = max(k_min, entry_lag + 1)
            if k_entry < hold:
                window = P_raw_sig[i, k_entry:hold, idx_high]
                k_exit = min(k_entry + int(np.argmax(window)) + 1, hold)
            else:
                k_exit = hold
        else:
            i += 1
            continue

        entry_idx = i + k_entry
        exit_idx = i + k_exit
        if entry_idx >= n - 1 or exit_idx <= entry_idx:
            i += 1
            continue

        last_idx = min(i + hold, n - 1)
        exit_idx = min(exit_idx, last_idx)
        if exit_idx - entry_idx < min_hold_days:
            exit_idx = min(max(entry_idx + min_hold_days, exit_idx), last_idx)
            if exit_idx <= entry_idx:
                i += 1
                continue

        entry_bar = df.loc[entry_idx]
        exit_bar = df.loc[exit_idx]
        entry_price = float(entry_bar["Close"])
        exit_price = float(exit_bar["Close"])

        trades.append(TradePlan(
            entry_idx, exit_idx, entry_bar["Date"], exit_bar["Date"],
            entry_price, exit_price, int(exit_idx - entry_idx), hold,
            "HL_PEAK" if mode == "hl_peak" else "HL_T2P",
            (exit_price / entry_price - 1.0) * 100.0
        ))
        last_exit = exit_idx
        i = exit_idx if not allow_overlap else i + 1

    out = pd.DataFrame([t.__dict__ for t in trades])
    if not out.empty:
        out["ret_mult"] = out["exit_price"] / out["entry_price"]
        out["cum_mult"] = out["ret_mult"].cumprod()
        out["win"] = (out["ret_pct"] > 0).astype(int)
        out["pos_scale"] = 1.0
    return out


def backtest_plan_predhl_pure(
    df: pd.DataFrame, P_raw_sig: np.ndarray, hold: int,
    mode: str = "trough_then_peak",
    entry_where: str = "close", entry_lag: int = 1,
    min_hold_days: int = 1, allow_overlap: bool = False,
    idx_high: int = 0, idx_low: int = 1,
    tp_buffer_bps: float = TP_BUFFER_BPS,
    sl_buffer_bps: float = SL_BUFFER_BPS,
    same_day_priority: str = SAME_DAY_PRIORITY,
    exit_where: str = EXIT_WHERE,
    boundary: str = "predicted", fixed_pct: float = 0.02,
    atr_mult: float = ATR_MULT_STOP,
    eligible: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Screen at forecast origin, then commit to a scheduled entry.

    All four policies use identical candidate eligibility. min_hold_days is the
    first trigger offset, never a reason to extend the planned holding period.
    """
    if mode not in ("sell_at_peak", "trough_then_peak") or same_day_priority not in ("sl", "tp"):
        raise ValueError("Unknown signal or double-touch rule")
    if boundary not in ("predicted", "filter", "fixed", "atr"):
        raise ValueError("Unknown boundary policy")
    if min_hold_days < 1 or not 1 <= entry_lag <= hold <= P_raw_sig.shape[1]:
        raise ValueError("Invalid holding or forecast horizon")
    if not (0 < fixed_pct < 1 and atr_mult > 0 and
            0 <= tp_buffer_bps < 10000 and 0 <= sl_buffer_bps < 10000):
        raise ValueError("Invalid barrier settings")
    df = df.reset_index(drop=True)
    if boundary == "atr":
        atr = df["ATR"] if "ATR" in df else calc_atr(df)
    trades = []
    last_exit = -1
    if eligible is not None and len(eligible) != len(P_raw_sig):
        raise ValueError("Expected one eligibility flag per forecast origin")
    for i, path in enumerate(P_raw_sig):
        if eligible is not None and not eligible[i]:
            continue
        if not allow_overlap and i <= last_exit:
            continue
        highs, lows = path[:hold, idx_high], path[:hold, idx_low]
        if mode == "sell_at_peak":
            k_entry = entry_lag
            k_exit = int(highs.argmax()) + 1
        else:
            k_entry = max(int(lows.argmin()) + 1, entry_lag + 1)
            if k_entry >= hold:
                continue
            k_exit = k_entry + int(highs[k_entry:].argmax()) + 1
        buy = i + k_entry
        if k_entry >= k_exit or buy >= len(df) - 1:
            continue

        # Index 0 forecasts t+1. Only include days following entry through
        # planned exit. Screening uses today's known close, never the fill.
        target = highs[k_entry:k_exit].max() * (1 - tp_buffer_bps / 1e4)
        stop = lows[k_entry:k_exit].min() * (1 + sl_buffer_bps / 1e4)
        reference = df.at[i, "Close"]
        if not stop < reference < target:
            continue

        entry_price = get_price(df.loc[buy], entry_where)
        tp, sl = target, stop
        if boundary in ("fixed", "atr"):
            width = fixed_pct * entry_price if boundary == "fixed" else atr_mult * atr.iloc[i]
            tp, sl = entry_price + width, entry_price - width
        elif boundary == "filter":
            tp = sl = np.nan

        sell = min(i + k_exit, len(df) - 1)
        price = get_price(df.loc[sell], exit_where)
        reason = "PURE_NONE" if sell == i + k_exit else "PERIOD_END"
        if boundary != "filter":
            for day in range(buy + min_hold_days, sell + 1):
                opening = df.at[day, "Open"]
                if opening <= sl:
                    price, reason = opening, "GAP_SL"
                elif opening >= tp:
                    price, reason = opening, "GAP_TP"
                elif day == sell and exit_where == "open":
                    break
                else:
                    hit_tp = df.at[day, "High"] >= tp
                    hit_sl = df.at[day, "Low"] <= sl
                    if hit_tp and hit_sl:
                        price = sl if same_day_priority == "sl" else tp
                        reason = "PURE_" + same_day_priority.upper() + "_SAME"
                    elif hit_tp:
                        price, reason = tp, "PURE_TP"
                    elif hit_sl:
                        price, reason = sl, "PURE_SL"
                    else:
                        continue
                sell = day
                break

        trade = TradePlan(buy, sell, df.at[buy, "Date"], df.at[sell, "Date"],
                          entry_price, float(price), sell - buy, hold, reason,
                          (price / entry_price - 1) * 100)
        trades.append(trade.__dict__ | {
            "origin": df.at[i, "Date"], "reference": reference, "policy": boundary,
            "planned_exit_step": k_exit, "first_trigger_idx": buy + min_hold_days,
            "screen_tp": target, "screen_sl": stop, "pos_scale": 1.0,
            "pred_tp_price": tp, "pred_sl_price": sl,
            "pred_tp_dist_pct": (tp / entry_price - 1) * 100,
            "pred_sl_dist_pct": (sl / entry_price - 1) * 100,
        })
        last_exit = sell

    out = pd.DataFrame(trades)
    if not out.empty:
        out["ret_mult"] = out["exit_price"] / out["entry_price"]
        out["cum_mult"] = out["ret_mult"].cumprod()
        out["win"] = (out["ret_pct"] > 0).astype(int)
    return out


def equity_curve_from_trades(
    trades: pd.DataFrame, df: pd.DataFrame,
    initial_capital: float = INITIAL_CAPITAL,
    fee_bps: float = FEE_BPS,
    slippage_bps: float = SLIPPAGE_BPS,
    atr_series_entry: Optional[pd.Series] = None,
    dyn_slip_bps_entry: Optional[pd.Series] = None,
    dyn_slip_bps_exit: Optional[pd.Series] = None
) -> pd.DataFrame:

    def _side_entry(idx):
        slip = float(dyn_slip_bps_entry.iloc[idx]) if dyn_slip_bps_entry is not None else slippage_bps
        return (fee_bps + slip) / 1e4

    def _side_exit(idx):
        slip = float(dyn_slip_bps_exit.iloc[idx]) if dyn_slip_bps_exit is not None else slippage_bps
        return (fee_bps + slip) / 1e4

    def _risk_shares(cap_now, px_cost, i_entry):
        if atr_series_entry is None or np.isnan(atr_series_entry.iloc[i_entry]):
            return cap_now / px_cost
        stop = ATR_MULT_STOP * float(atr_series_entry.iloc[i_entry])
        if stop <= 0:
            return cap_now / px_cost
        return float(max(0.0, min(cap_now * RISK_PER_TRADE_PCT / stop, cap_now / px_cost)))

    entry_map = {}
    exit_map = {}
    pos_scale_map = {}
    if trades is not None and not trades.empty:
        for _, r in trades.iterrows():
            ei = int(r.entry_idx)
            xi = int(r.exit_idx)
            entry_map[ei] = float(r.entry_price)
            exit_map[xi] = float(r.exit_price)
            ps = 1.0
            try:
                ps = float(r.get("pos_scale", 1.0))
            except Exception:
                pass
            if POS_SCALE_MAX is not None:
                ps = min(ps, float(POS_SCALE_MAX))
            pos_scale_map[ei] = ps

    cap = initial_capital
    equity = np.full(len(df), np.nan)
    pos = False
    shares = 0.0

    for i in range(len(df)):
        c_close = float(df.loc[i, "Close"])
        if i in entry_map and not pos:
            px_cost = entry_map[i] * (1 + _side_entry(i))
            base_sh = _risk_shares(cap, px_cost, i) if POSITION_SIZING == "atr_risk" else (cap / px_cost)
            scale = float(pos_scale_map.get(i, 1.0)) if USE_POS_SCALE else 1.0
            sh = base_sh * max(0.0, scale)
            if px_cost > 0 and sh > 0:
                shares = sh
                cap -= shares * px_cost
                pos = True
        if i in exit_map and pos:
            cap += shares * exit_map[i] * (1 - _side_exit(i))
            shares = 0.0
            pos = False
        equity[i] = cap + (shares * c_close if pos else 0.0)

    return pd.DataFrame({"Date": df["Date"], "equity": pd.Series(equity).ffill()})


def downside_std(rets: pd.Series, rf: float = 0.0) -> float:
    rets = rets.dropna()
    if rets.empty:
        return 0.0
    d = np.minimum(0.0, rets - rf / 252.0)
    return float(np.sqrt((d ** 2).mean()))


def calculate_performance_metrics(
    equity_df: pd.DataFrame, full_price_df: pd.DataFrame,
    risk_free_rate: float = RISK_FREE_RATE,
    trading_days_per_year: int = 252
) -> Dict[str, float]:
    equity_df = equity_df.dropna()
    if equity_df.empty or len(equity_df) < 2:
        return {"TotalReturn(%)": 0.0, "B&H(%)": 0.0, "MaxDrawdown(%)": 0.0,
                "Sharpe": 0.0, "CAGR(%)": 0.0, "Sortino": 0.0, "Calmar": 0.0}

    init_eq = float(equity_df["equity"].iloc[0])
    fin_eq = float(equity_df["equity"].iloc[-1])
    total_ret_pct = (fin_eq / init_eq - 1.0) * 100.0

    s_date = equity_df["Date"].iloc[0]
    e_date = equity_df["Date"].iloc[-1]
    bnh = full_price_df[(full_price_df["Date"] >= s_date) & (full_price_df["Date"] <= e_date)]
    bnh_ret = 0.0
    if not bnh.empty:
        bnh_ret = (float(bnh["Close"].iloc[-1]) / float(bnh["Close"].iloc[0]) - 1.0) * 100.0

    running_max = equity_df["equity"].cummax()
    max_dd_pct = float(((equity_df["equity"] - running_max) / running_max).min() * 100.0)
    daily_ret = equity_df["equity"].pct_change().dropna()
    mu = float(daily_ret.mean()) if len(daily_ret) else 0.0
    sd = float(daily_ret.std()) if len(daily_ret) > 1 else 0.0
    sharpe = 0.0 if (sd == 0 or np.isnan(sd)) else (mu * trading_days_per_year - risk_free_rate) / (sd * np.sqrt(trading_days_per_year))
    years = max(1, int((pd.to_datetime(e_date) - pd.to_datetime(s_date)).days)) / 365.25
    cagr = (fin_eq / init_eq) ** (1 / years) - 1.0
    dstd = downside_std(daily_ret, risk_free_rate)
    sortino = 0.0 if dstd == 0 else (mu * trading_days_per_year - risk_free_rate) / (dstd * np.sqrt(trading_days_per_year))
    calmar = 0.0 if (cagr == 0 or max_dd_pct == 0) else cagr / (abs(max_dd_pct) / 100.0)

    return {
        "TotalReturn(%)": round(total_ret_pct, 2), "B&H(%)": round(bnh_ret, 2),
        "MaxDrawdown(%)": round(max_dd_pct, 2), "Sharpe": round(sharpe, 2),
        "CAGR(%)": round(cagr * 100.0, 2), "Sortino": round(sortino, 2),
        "Calmar": round(calmar, 2),
    }


def compute_net_trade_returns(
    trades: pd.DataFrame,
    fee_bps: float, slippage_bps: float,
    dyn_slip_bps_entry: Optional[pd.Series],
    dyn_slip_bps_exit: Optional[pd.Series]
) -> pd.Series:
    if trades is None or trades.empty:
        return pd.Series(dtype=float)

    def side(ser, idx):
        v = float(ser.iloc[int(idx)]) if ser is not None else slippage_bps
        return (fee_bps + v) / 1e4

    nets = []
    for _, r in trades.iterrows():
        pe = float(r.entry_price) * (1.0 + side(dyn_slip_bps_entry, r.entry_idx))
        px = float(r.exit_price) * (1.0 - side(dyn_slip_bps_exit, r.exit_idx))
        nets.append((px / pe - 1.0) * 100.0)
    return pd.Series(nets, index=trades.index, dtype=float)


def summarize_trades(
    trades: pd.DataFrame,
    fee_bps: float = FEE_BPS,
    slippage_bps: float = SLIPPAGE_BPS,
    dyn_slip_bps_entry: Optional[pd.Series] = None,
    dyn_slip_bps_exit: Optional[pd.Series] = None,
) -> Dict[str, float]:
    empty = {"trades": 0, "winrate_%": 0.0, "avg_ret_%": 0.0, "median_ret_%": 0.0,
             "best_ret_%": 0.0, "worst_ret_%": 0.0, "cum_return_%": 0.0,
             "profit_factor": 0.0, "avg_hold_days": 0.0}
    if trades is None or trades.empty:
        return empty

    net = compute_net_trade_returns(trades, fee_bps, slippage_bps,
                                     dyn_slip_bps_entry, dyn_slip_bps_exit)
    total = len(trades)
    cum_mult = float(np.prod(1.0 + net.values / 100.0)) if total > 0 else 1.0
    pos = net[net > 0].sum()
    neg = -net[net < 0].sum()
    pf = float(pos / neg) if neg > 0 else (float("inf") if pos > 0 else 0.0)
    avg_hold = float(trades["holding_days"].mean()) if "holding_days" in trades.columns else 0.0

    return {
        "trades": total,
        "winrate_%": round(float((net > 0).mean() * 100.0), 2),
        "avg_ret_%": round(float(net.mean()), 3),
        "median_ret_%": round(float(net.median()), 3),
        "best_ret_%": round(float(net.max()), 3),
        "worst_ret_%": round(float(net.min()), 3),
        "cum_return_%": round((cum_mult - 1.0) * 100.0, 2),
        "profit_factor": round(pf, 2),
        "avg_hold_days": round(avg_hold, 1),
    }


def collect_summary(
    run_dict: Dict[int, pd.DataFrame],
    mode_name: str,
    full_price_df: pd.DataFrame,
    atr_series_entry: Optional[pd.Series] = None,
    dyn_slip_bps_entry: Optional[pd.Series] = None,
    dyn_slip_bps_exit: Optional[pd.Series] = None,
) -> List[Dict]:
    rows = []
    for K, trades in run_dict.items():
        eq = equity_curve_from_trades(trades, full_price_df, INITIAL_CAPITAL, FEE_BPS, SLIPPAGE_BPS,
                                      atr_series_entry, dyn_slip_bps_entry, dyn_slip_bps_exit)
        perf = calculate_performance_metrics(eq, full_price_df, RISK_FREE_RATE)
        summ = summarize_trades(trades, FEE_BPS, SLIPPAGE_BPS, dyn_slip_bps_entry, dyn_slip_bps_exit)
        row = {
            "Strategy": mode_name, "H": K,
            "TotalReturn(%)": perf["TotalReturn(%)"], "B&H(%)": perf["B&H(%)"],
            "CAGR(%)": perf["CAGR(%)"], "Sharpe": perf["Sharpe"],
            "Sortino": perf["Sortino"], "Calmar": perf["Calmar"],
            "MaxDrawdown(%)": perf["MaxDrawdown(%)"],
            "ProfitFactor": summ["profit_factor"],
            "WinRate(%)": summ["winrate_%"],
            "Trades": summ["trades"],
            "AvgHoldDays": summ["avg_hold_days"],
        }
        # Reviewer #1, Point 3: exposure-aware metrics (additive columns only).
        row.update(calculate_exposure_metrics(
            trades if (trades is not None and not trades.empty) else None,
            full_price_df,
            total_return_pct=perf["TotalReturn(%)"], bnh_return_pct=perf["B&H(%)"],
        ))
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Reviewer #1, Point 3: exposure- and regime-aware evaluation metrics.
# ---------------------------------------------------------------------------

def position_mask_from_trades(trades: Optional[pd.DataFrame], n: int) -> np.ndarray:
    """Boolean mask (length n) of evaluation days on which the strategy was exposed.

    Trades are executed at the close: a position opened at the close of bar
    entry_idx earns the close-to-close returns of bars entry_idx+1 .. exit_idx
    and is closed at the close of bar exit_idx. Day t is therefore "in market"
    iff entry_idx < t <= exit_idx for some trade, which matches exactly the days
    on which equity_curve_from_trades moves the equity with the market.
    """
    mask = np.zeros(int(n), dtype=bool)
    if trades is None or trades.empty:
        return mask
    for _, r in trades.iterrows():
        ei = int(r["entry_idx"])
        xi = int(r["exit_idx"])
        lo = max(ei + 1, 0)
        hi = min(xi, n - 1)
        if hi >= lo:
            mask[lo:hi + 1] = True
    return mask


def calculate_exposure_metrics(
    trades: Optional[pd.DataFrame],
    full_price_df: pd.DataFrame,
    total_return_pct: Optional[float] = None,
    bnh_return_pct: Optional[float] = None,
    equity_df: Optional[pd.DataFrame] = None,
) -> Dict[str, float]:
    """Time-in-market and exposure-adjusted return (Reviewer #1, Point 3).

    - TimeInMarketPct: percentage of evaluation-period trading days on which the
      strategy held an open position (see position_mask_from_trades).
    - CashIdleDays: number of evaluation days spent in cash (not exposed).
    - ExposureAdjReturnPct: TotalReturn(%) / (TimeInMarketPct / 100), i.e. the
      total return scaled to full (100%) market exposure -- "return per unit of
      market exposure". This is a linear scaling, not a compounded annualisation.
      0.0 if the strategy never held a position.
    - ExposureAdjExcessVsBH(%): ExposureAdjReturnPct - B&H(%).
    If total_return_pct / bnh_return_pct are None they are taken from the equity
    curve (computed here if equity_df is not given), using the same definitions
    as calculate_performance_metrics.
    """
    n = len(full_price_df)
    mask = position_mask_from_trades(trades, n)
    in_days = int(mask.sum())
    tim_pct = (100.0 * in_days / n) if n > 0 else 0.0

    if total_return_pct is None or bnh_return_pct is None:
        if equity_df is None:
            if trades is not None and not trades.empty:
                equity_df = equity_curve_from_trades(trades, full_price_df)
            else:
                equity_df = pd.DataFrame({"Date": full_price_df["Date"], "equity": float(INITIAL_CAPITAL)})
        perf = calculate_performance_metrics(equity_df, full_price_df, RISK_FREE_RATE)
        if total_return_pct is None:
            total_return_pct = perf["TotalReturn(%)"]
        if bnh_return_pct is None:
            bnh_return_pct = perf["B&H(%)"]

    expo_adj = float(total_return_pct) / (tim_pct / 100.0) if tim_pct > 0 else 0.0
    return {
        "TimeInMarketPct": round(tim_pct, 2),
        "CashIdleDays": int(n - in_days),
        "ExposureAdjReturnPct": round(expo_adj, 2),
        "ExposureAdjExcessVsBH(%)": round(expo_adj - float(bnh_return_pct), 2),
    }


def label_market_regimes(
    price_df: pd.DataFrame,
    window: int = 60,
    bull_threshold: float = 0.05,
    bear_threshold: float = -0.05,
    price_col: str = "Close",
) -> pd.Series:
    """Objective, non-lookahead Bull / Sideways / Bear labels for each day.

    The regime of day t (whose close-to-close return runs from t-1 to t) is
    decided only from information available at the close of day t-1:
        trail_t = Close[t-1] / Close[t-1-window] - 1
        Bull     if trail_t >  bull_threshold
        Bear     if trail_t <  bear_threshold
        Sideways otherwise
    Days without a full trailing window are labelled "Warmup". Defaults:
    window = 60 trading days, thresholds +/-5%.
    """
    if window < 1:
        raise ValueError("window 必須 >= 1")
    if bear_threshold > bull_threshold:
        raise ValueError("bear_threshold 不可大於 bull_threshold")
    close = price_df[price_col].astype(float).reset_index(drop=True)
    prev = close.shift(1)
    trail = prev / prev.shift(window) - 1.0
    labels = pd.Series("Warmup", index=close.index, dtype=object)
    valid = trail.notna()
    labels[valid] = "Sideways"
    labels[valid & (trail > bull_threshold)] = "Bull"
    labels[valid & (trail < bear_threshold)] = "Bear"
    return labels


def _curve_stats(daily_rets: np.ndarray, trading_days_per_year: int = 252) -> Dict[str, float]:
    """Compounded return (%), max drawdown (%) and annualised Sharpe of a daily-return series."""
    if len(daily_rets) == 0:
        return {"ret": 0.0, "mdd": 0.0, "sharpe": 0.0}
    curve = np.concatenate([[1.0], np.cumprod(1.0 + daily_rets)])
    ret = (curve[-1] - 1.0) * 100.0
    peak = np.maximum.accumulate(curve)
    mdd = float(((curve - peak) / peak).min() * 100.0)
    sd = float(np.std(daily_rets, ddof=1)) if len(daily_rets) > 1 else 0.0
    sharpe = 0.0 if (sd == 0 or np.isnan(sd)) else float(np.mean(daily_rets)) * trading_days_per_year / (sd * np.sqrt(trading_days_per_year))
    return {"ret": float(ret), "mdd": mdd, "sharpe": sharpe}


def evaluate_regime_performance(
    pred_df: pd.DataFrame,
    trades: Optional[pd.DataFrame],
    equity_df: Optional[pd.DataFrame] = None,
    window: int = 60,
    bull_threshold: float = 0.05,
    bear_threshold: float = -0.05,
    regimes: Optional[pd.Series] = None,
    atr_series_entry: Optional[pd.Series] = None,
    dyn_slip_bps_entry: Optional[pd.Series] = None,
    dyn_slip_bps_exit: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """Break down strategy vs. buy-and-hold performance by market regime.

    Regimes come from label_market_regimes (trailing, non-lookahead) unless
    regimes is supplied. Because a regime's days are generally not contiguous,
    the regime equity curve is built by compounding the daily returns of only
    that regime's days in chronological order; MaxDD and Sharpe are computed on
    that compounded sub-curve. TimeInMarket(%) is the share of that regime's
    days on which the strategy was exposed. Trade indices are assumed to refer
    to pred_df rows (pred_df is reset-indexed internally).
    """
    df = pred_df.reset_index(drop=True)
    n = len(df)
    if equity_df is None:
        if trades is not None and not trades.empty:
            equity_df = equity_curve_from_trades(trades, df, INITIAL_CAPITAL, FEE_BPS, SLIPPAGE_BPS,
                                                 atr_series_entry, dyn_slip_bps_entry, dyn_slip_bps_exit)
        else:
            equity_df = pd.DataFrame({"Date": df["Date"], "equity": float(INITIAL_CAPITAL)})
    eq = equity_df["equity"].astype(float).reset_index(drop=True).ffill().bfill()
    strat_ret = eq.pct_change().fillna(0.0).to_numpy()
    bnh_ret = df["Close"].astype(float).pct_change().fillna(0.0).to_numpy()
    in_mkt = position_mask_from_trades(trades, n)

    labels = (regimes.reset_index(drop=True) if regimes is not None
              else label_market_regimes(df, window, bull_threshold, bear_threshold))
    labels = labels.to_numpy()

    rows = []
    order = ["Bull", "Sideways", "Bear", "Warmup"]
    present = set(labels.tolist())
    names = [r for r in order if r in present] + sorted(present - set(order))
    for name in names:
        sel = np.where(labels == name)[0]
        sel_ret = sel[sel >= 1]  # day 0 has no close-to-close return
        s_ = _curve_stats(strat_ret[sel_ret])
        b_ = _curve_stats(bnh_ret[sel_ret])
        rows.append({
            "Regime": name,
            "Days": int(len(sel)),
            "StrategyReturn(%)": round(s_["ret"], 2),
            "B&H(%)": round(b_["ret"], 2),
            "Excess(%)": round(s_["ret"] - b_["ret"], 2),
            "StrategyMaxDD(%)": round(s_["mdd"], 2),
            "B&H_MaxDD(%)": round(b_["mdd"], 2),
            "StrategySharpe": round(s_["sharpe"], 2),
            "B&H_Sharpe": round(b_["sharpe"], 2),
            "TimeInMarket(%)": round(100.0 * float(in_mkt[sel].mean()), 2) if len(sel) else 0.0,
        })
    return pd.DataFrame(rows)


def block_indices(n, block, draws, seed=42):
    """Circular blocks preserve dependence within each sampled date sequence."""
    if not 1 <= block <= n or draws < 1:
        raise ValueError("Invalid block length or sample count")
    rng = np.random.default_rng(seed)
    start = rng.integers(n, size=(draws, (n + block - 1) // block))
    return ((start[..., None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]


def paired_ci(a, b, block=30, draws=1000, seed=42):
    """Paired circular block bootstrap, rows = return, |MDD| (pp), Sharpe differences."""
    if len(a) != len(b) or len(a) < 2:
        raise ValueError("Expected two aligned return series")
    idx = block_indices(len(a), block, draws, seed)

    def statistics(r):
        paths = np.cumprod(1 + r, axis=1)
        peak = np.maximum(1, np.maximum.accumulate(paths, axis=1))
        sd = r.std(axis=1, ddof=1)
        sharpe = np.divide(r.mean(axis=1) * np.sqrt(252), sd,
                           out=np.full(draws, np.nan), where=sd > 0)
        return np.array([100 * (paths[:, -1] - 1), 100 * (1 - paths / peak).max(axis=1), sharpe])

    delta = statistics(np.asarray(a)[idx]) - statistics(np.asarray(b)[idx])
    # Leave the Sharpe interval undefined if any resample has zero volatility.
    return np.quantile(delta, [.025, .975], axis=1).T
