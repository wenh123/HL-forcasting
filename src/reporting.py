"""Strategy execution loop, summary/comparison tables, and plotting.

Split out of main.ipynb (#step4/#step5, the reporting half): runs every
configured strategy, builds the performance summary and A/B/C attribution
tables, and renders the equity/trade plots.
"""
import re
from pathlib import Path
from typing import Dict, List, Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .backtest import (
    backtest_plan_close_only,
    backtest_plan_hl_only,
    backtest_plan_predhl_pure,
    calculate_performance_metrics,
    collect_summary,
    equity_curve_from_trades,
    summarize_trades,
)
STRATEGY_NAMES = [
    "Close Peak", "Close Trough2Peak",
    "HL Peak", "HL Trough2Peak",
    "PredHL Pure Peak", "PredHL Pure Trough2Peak",
]


def set_ybuffer(y):
    y = np.asarray(y, dtype=float)
    return max(1.0, np.nanmin(y) * 0.98), np.nanmax(y) * 1.02


def slugify(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")


def _save_current_fig(save_path: Optional[Union[str, Path]]):
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[SAVE] {save_path}")


def plot_equity(equity_df: pd.DataFrame, title: str,
                 benchmark_df: Optional[pd.DataFrame] = None,
                 save_path: Optional[Union[str, Path]] = None):
    dfp = equity_df.dropna()
    if dfp.empty:
        print("[plot_equity] Empty equity; skip.")
        return
    plt.figure(figsize=(12, 6))
    plt.plot(dfp["Date"], dfp["equity"], linewidth=1.8, label="Strategy")
    bench_p = None
    if benchmark_df is not None and not benchmark_df.empty:
        bench_p = benchmark_df.dropna().copy()
        bench_p["equity"] = dfp["equity"].iloc[0] * (bench_p["equity"] / bench_p["equity"].iloc[0])
        plt.plot(bench_p["Date"], bench_p["equity"], linewidth=1.5, linestyle="--", alpha=0.8, label="Buy & Hold")
    all_eq = dfp["equity"] if bench_p is None else pd.concat([dfp["equity"], bench_p["equity"]])
    plt.ylim(*set_ybuffer(all_eq))
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Portfolio Value")
    plt.legend()
    plt.tight_layout()
    _save_current_fig(save_path)
    plt.show()
    plt.close()


def plot_trades_on_price(df: pd.DataFrame, trades: pd.DataFrame, title: str,
                          save_path: Optional[Union[str, Path]] = None):
    if df.empty:
        print("[plot_trades_on_price] Empty df; skip.")
        return
    plt.figure(figsize=(12, 5))
    plt.plot(df["Date"], df["Close"], label="Close", linewidth=1.4)
    if trades is not None and not trades.empty:
        plt.scatter(trades["entry_date"], trades["entry_price"], marker="^", s=80, label="Buy")
        plt.scatter(trades["exit_date"], trades["exit_price"], marker="v", s=80, label="Sell")
        for _, r in trades.iterrows():
            plt.plot([r.entry_date, r.exit_date], [r.entry_price, r.exit_price],
                     linestyle="--", alpha=0.6, linewidth=1.0)
    plt.ylim(*set_ybuffer(df["Close"]))
    plt.title(title)
    plt.legend()
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.tight_layout()
    _save_current_fig(save_path)
    plt.show()
    plt.close()


def run_all_strategies(
    pred_df: pd.DataFrame, P_raw: np.ndarray, P_close: np.ndarray,
    idx_high: int, idx_low: int, holds,
    entry_lag: int, allow_overlap: bool,
    entry_where: str, exit_where: str, min_hold_days: int,
    tp_buffer_bps: float, sl_buffer_bps: float, same_day_priority: str,
    run_all_for_stress: bool = True,
    final_strategy: Optional[str] = None, final_k: Optional[int] = None,
) -> Dict[str, Dict[int, pd.DataFrame]]:
    results = {name: {} for name in STRATEGY_NAMES}

    def _run_one(strategy_name: str, K: int):
        if strategy_name == "Close Peak":
            results["Close Peak"][K] = backtest_plan_close_only(
                pred_df, P_close, hold=K, mode="close_peak",
                entry_lag=entry_lag, min_hold_days=1, allow_overlap=allow_overlap)

        elif strategy_name == "Close Trough2Peak":
            results["Close Trough2Peak"][K] = backtest_plan_close_only(
                pred_df, P_close, hold=K, mode="close_trough2peak",
                entry_lag=entry_lag, min_hold_days=1, allow_overlap=allow_overlap)

        elif strategy_name == "HL Peak":
            results["HL Peak"][K] = backtest_plan_hl_only(
                pred_df, P_raw, hold=K, mode="hl_peak",
                entry_lag=entry_lag, min_hold_days=1, allow_overlap=allow_overlap,
                idx_high=idx_high, idx_low=idx_low)

        elif strategy_name == "HL Trough2Peak":
            results["HL Trough2Peak"][K] = backtest_plan_hl_only(
                pred_df, P_raw, hold=K, mode="hl_trough2peak",
                entry_lag=entry_lag, min_hold_days=1, allow_overlap=allow_overlap,
                idx_high=idx_high, idx_low=idx_low)

        elif strategy_name == "PredHL Pure Peak":
            results["PredHL Pure Peak"][K] = backtest_plan_predhl_pure(
                pred_df, P_raw, hold=K, mode="sell_at_peak",
                entry_where=entry_where, entry_lag=entry_lag,
                min_hold_days=min_hold_days, allow_overlap=allow_overlap,
                idx_high=idx_high, idx_low=idx_low,
                tp_buffer_bps=tp_buffer_bps, sl_buffer_bps=sl_buffer_bps,
                same_day_priority=same_day_priority, exit_where=exit_where)

        elif strategy_name == "PredHL Pure Trough2Peak":
            results["PredHL Pure Trough2Peak"][K] = backtest_plan_predhl_pure(
                pred_df, P_raw, hold=K, mode="trough_then_peak",
                entry_where=entry_where, entry_lag=entry_lag,
                min_hold_days=min_hold_days, allow_overlap=allow_overlap,
                idx_high=idx_high, idx_low=idx_low,
                tp_buffer_bps=tp_buffer_bps, sl_buffer_bps=sl_buffer_bps,
                same_day_priority=same_day_priority, exit_where=exit_where)

        else:
            raise ValueError(f"Unknown strategy '{strategy_name}'")

    if run_all_for_stress:
        for K in holds:
            for name in STRATEGY_NAMES:
                _run_one(name, K)
    else:
        assert final_strategy is not None and final_k is not None
        assert final_k in holds
        _run_one(final_strategy, int(final_k))
        print(f"[TEST-RUN] Strategy='{final_strategy}', H={final_k}")

    return results


def build_summary_df(
    results: Dict[str, Dict[int, pd.DataFrame]],
    pred_df: pd.DataFrame, cols_order: List[str], min_hold_days: int,
    atr_series_entry=None, dyn_slip_bps_entry=None, dyn_slip_bps_exit=None,
) -> pd.DataFrame:
    summary_rows = []
    for name in STRATEGY_NAMES:
        store = results.get(name, {})
        if store:
            summary_rows += collect_summary(store, name, pred_df,
                                             atr_series_entry, dyn_slip_bps_entry, dyn_slip_bps_exit)

    summary_df = pd.DataFrame(summary_rows)
    if not summary_df.empty:
        summary_df = summary_df[[c for c in cols_order if c in summary_df.columns]]

    if not summary_df.empty and "AvgHoldDays" in summary_df.columns:
        short_hold = summary_df[summary_df["AvgHoldDays"] <= min_hold_days + 0.5]
        if not short_hold.empty:
            print("\n[INFO] 以下策略平均持有天數接近最短持有期，表示 TP/SL 在高波動期間快速觸發：")
            print(short_hold[["Strategy", "H", "AvgHoldDays", "Sharpe", "Trades"]].to_string(index=False))

    return summary_df


def select_final_strategy(
    summary_df: pd.DataFrame, eval_split: str, valid_strategy_names,
    select_by: str, final_strategy: Optional[str], final_k: Optional[int],
):
    if eval_split == "val":
        if summary_df.empty:
            raise RuntimeError("[SELECTION] No strategies produced trades on validation split.")
        valid_df = summary_df[summary_df["Strategy"].isin(valid_strategy_names)]
        if valid_df.empty:
            raise RuntimeError("[SELECTION] No valid strategies found. Check VALID_STRATEGY_NAMES.")
        best_row = valid_df.sort_values(by=select_by, ascending=False).iloc[0]
        final_strategy = str(best_row["Strategy"])
        final_k = int(best_row["H"])
        print(f"[SELECTION] pick Strategy={final_strategy}, H={final_k} by {select_by}")
    else:
        if final_strategy is not None and not summary_df.empty:
            r0 = summary_df.iloc[0]
            if str(r0["Strategy"]) != final_strategy or int(r0["H"]) != final_k:
                raise RuntimeError("[TEST] Evaluated pair does not match FINAL_STRATEGY/FINAL_K.")
    return final_strategy, final_k


def agg_block(g: pd.DataFrame) -> pd.Series:
    total = int(g["Trades"].sum())
    w_win = float((g["WinRate(%)"] * g["Trades"]).sum()) / max(1, total)
    avg_hold = float(g["AvgHoldDays"].mean()) if "AvgHoldDays" in g.columns else float("nan")
    r_sh = g.sort_values("Sharpe", ascending=False).iloc[0]
    r_so = g.sort_values("Sortino", ascending=False).iloc[0]
    r_cg = g.sort_values("CAGR(%)", ascending=False).iloc[0]
    return pd.Series({
        "TotalTrades": total,
        "AvgHoldDays": round(avg_hold, 1),
        "WeightedWinRate(%)": round(w_win, 2),
        "BestH(Sharpe)": int(r_sh["H"]), "BestSharpe": round(float(r_sh["Sharpe"]), 2),
        "BestH(Sortino)": int(r_so["H"]), "BestSortino": round(float(r_so["Sortino"]), 2),
        "BestH(CAGR)": int(r_cg["H"]), "BestCAGR(%)": round(float(r_cg["CAGR(%)"]), 2),
        "MaxProfitFactor": round(float(g["ProfitFactor"].max()), 2),
    })


def build_winrate_summary(summary_df: pd.DataFrame) -> pd.DataFrame:
    if summary_df.empty:
        return pd.DataFrame()
    return (
        summary_df.groupby("Strategy", as_index=False)
                  .apply(agg_block, include_groups=False)
                  .reset_index(drop=True)
    )


def print_assumptions(holds, h_chosen, entry_lag, position_sizing, allow_overlap,
                       min_hold_days, tp_buffer_bps, sl_buffer_bps):
    print("\n[ASSUMPTIONS]")
    print(f" - HOLDS={holds}  |  model H={h_chosen}  |  所有 K 必須 <= H")
    print(f" - G1（Close Peak/T2P）：min_hold_days=1，純信號基準")
    print(f" - G2（HL Peak/T2P）  ：min_hold_days=1，換 HL signal，無 TP/SL")
    print(f" - G3（PredHL Pure）  ：MIN_HOLD_DAYS={min_hold_days}，HL signal + 預測邊界 TP/SL")
    print(f" - ENTRY_LAG={entry_lag}  |  POSITION_SIZING={position_sizing}  |  ALLOW_OVERLAP={allow_overlap}")
    print(f" - G3 TP：子視窗 max(預測 High) × (1 - {tp_buffer_bps} bps)")
    print(f" - G3 SL：子視窗 min(預測 Low)  × (1 + {sl_buffer_bps} bps)")
    print(f" - 注意：ATR 已完全移除，不作為任何 TP/SL 依據")


def print_performance_report(summary_df: pd.DataFrame, winrate_summary: pd.DataFrame, eval_split: str):
    print(f"\n=== Performance Report ({'VALIDATION' if eval_split == 'val' else 'TEST'}) ===")
    try:
        from IPython.display import display
        if not summary_df.empty:
            display(summary_df.style.format({
                "TotalReturn(%)": "{:.2f}%", "B&H(%)": "{:.2f}%",
                "CAGR(%)": "{:.2f}%", "Sharpe": "{:.2f}",
                "Sortino": "{:.2f}", "Calmar": "{:.2f}",
                "MaxDrawdown(%)": "{:.2f}%", "ProfitFactor": "{:.2f}",
                "WinRate(%)": "{:.1f}%", "AvgHoldDays": "{:.1f}",
            }).background_gradient(
                cmap="RdYlGn",
                subset=["TotalReturn(%)", "CAGR(%)", "Sharpe", "Sortino", "Calmar"]
            ))
        if not winrate_summary.empty:
            print("\n=== Strategy Summary ===")
            display(winrate_summary.style.format({
                "AvgHoldDays": "{:.1f}",
                "WeightedWinRate(%)": "{:.2f}%",
                "BestSharpe": "{:.2f}", "BestSortino": "{:.2f}",
                "BestCAGR(%)": "{:.2f}%", "MaxProfitFactor": "{:.2f}",
            }))
    except Exception:
        if not summary_df.empty:
            print(summary_df.to_string(index=False))


def print_delta_table(summary_df: pd.DataFrame, pairs, title: str,
                       col_a_label: str, col_b_label: str, holds):
    rows = []
    for name_a, name_b, label in pairs:
        for K in holds:
            ra = summary_df[(summary_df["Strategy"] == name_a) & (summary_df["H"] == K)]
            rb = summary_df[(summary_df["Strategy"] == name_b) & (summary_df["H"] == K)]
            if ra.empty or rb.empty:
                continue
            ra, rb = ra.iloc[0], rb.iloc[0]
            rows.append({
                "比較": label,
                "H": K,
                "A值 TotalRet": f"{float(rb['TotalReturn(%)']):+.2f}%",
                "B值 TotalRet": f"{float(ra['TotalReturn(%)']):+.2f}%",
                "ΔTotalReturn(%)": round(float(ra["TotalReturn(%)"]) - float(rb["TotalReturn(%)"]), 2),
                "ΔCAGR(%)": round(float(ra["CAGR(%)"]) - float(rb["CAGR(%)"]), 2),
                "ΔSharpe": round(float(ra["Sharpe"]) - float(rb["Sharpe"]), 2),
                "ΔSortino": round(float(ra["Sortino"]) - float(rb["Sortino"]), 2),
                "ΔMaxDrawdown(%)": round(float(ra["MaxDrawdown(%)"]) - float(rb["MaxDrawdown(%)"]), 2),
                "ΔWinRate(%)": round(float(ra["WinRate(%)"]) - float(rb["WinRate(%)"]), 2),
                "ΔTrades": int(ra["Trades"]) - int(rb["Trades"]),
            })
    if not rows:
        return
    df_d = pd.DataFrame(rows)
    print("\n" + "=" * 72)
    print(f"=== {title} ===")
    print(f"  比較方向：{col_b_label}（A）→ {col_a_label}（B）")
    print(f"  Δ = B − A；Δ > 0 代表 {col_a_label} 佔優")
    print("=" * 72)
    try:
        from IPython.display import display
        display(df_d.style.format({
            "ΔTotalReturn(%)": "{:+.2f}%", "ΔCAGR(%)": "{:+.2f}%",
            "ΔSharpe": "{:+.2f}", "ΔSortino": "{:+.2f}",
            "ΔMaxDrawdown(%)": "{:+.2f}%", "ΔWinRate(%)": "{:+.2f}%",
            "ΔTrades": "{:+d}",
        }).background_gradient(cmap="RdYlGn", subset=["ΔTotalReturn(%)", "ΔSharpe", "ΔCAGR(%)"]))
    except Exception:
        print(df_d.to_string(index=False))


def print_signal_and_riskctrl_attribution(summary_df: pd.DataFrame, holds):
    print_delta_table(
        summary_df,
        [("HL Peak", "Close Peak", "Peak"),
         ("HL Trough2Peak", "Close Trough2Peak", "Trough2Peak")],
        title="步驟 A→B：信號貢獻（Close signal → HL signal，均無 TP/SL）",
        col_a_label="HL（G2）", col_b_label="Close（G1）", holds=holds,
    )
    print_delta_table(
        summary_df,
        [("PredHL Pure Peak", "HL Peak", "Peak"),
         ("PredHL Pure Trough2Peak", "HL Trough2Peak", "Trough2Peak")],
        title="步驟 B→C：風控貢獻（HL signal 固定，加入 PredHL TP/SL）",
        col_a_label="PredHL Pure（G3）", col_b_label="HL 無風控（G2）", holds=holds,
    )
    print_delta_table(
        summary_df,
        [("PredHL Pure Peak", "Close Peak", "Peak"),
         ("PredHL Pure Trough2Peak", "Close Trough2Peak", "Trough2Peak")],
        title="步驟 A→C：HL 預測總效果（Close 基準 → PredHL Pure，無外部指標）",
        col_a_label="PredHL Pure（G3）", col_b_label="Close 基準（G1）", holds=holds,
    )


def pick_trades(results: Dict[str, Dict[int, pd.DataFrame]], name: str, K: int) -> pd.DataFrame:
    return results.get(name, {}).get(K, pd.DataFrame())


def plot_top_results(
    results: Dict[str, Dict[int, pd.DataFrame]], summary_df: pd.DataFrame, pred_df: pd.DataFrame,
    eval_split: str, valid_strategy_names, plot_what: str,
    initial_capital: float, fee_bps: float, slippage_bps: float,
    atr_series_entry, dyn_slip_bps_entry, dyn_slip_bps_exit,
    bnh_equity_df: pd.DataFrame,
    save_dir: Optional[Union[str, Path]] = None,
):
    if eval_split == "val":
        valid_for_plot = summary_df[summary_df["Strategy"].isin(valid_strategy_names)]
        topk = valid_for_plot.sort_values("TotalReturn(%)", ascending=False).head(2).reset_index(drop=True)
        print(f"\n[AUTO-PLOT] Top 2 by TotalReturn:")
        print(topk[["Strategy", "H", "TotalReturn(%)", "Sharpe", "AvgHoldDays"]])
    else:
        topk = summary_df.copy() if not summary_df.empty else pd.DataFrame(columns=["Strategy", "H"])

    for idx in range(len(topk)):
        row = topk.iloc[idx]
        name = str(row["Strategy"])
        K = int(row["H"])
        trades = pick_trades(results, name, K)
        if trades is None or trades.empty:
            print(f"  [SKIP] {name}|H={K} has no trades")
            continue
        eq = equity_curve_from_trades(trades, pred_df, initial_capital, fee_bps, slippage_bps,
                                       atr_series_entry, dyn_slip_bps_entry, dyn_slip_bps_exit)
        label = f"[TOP{idx+1}]" if eval_split == "val" else "[FINAL]"
        equity_title = f"{label} Equity - {name}|H={K}"
        trades_title = f"{label} Trades - {name}|H={K}"
        if plot_what in ("equity_only", "both"):
            save_path = Path(save_dir) / f"{slugify(equity_title)}.png" if save_dir else None
            plot_equity(eq, equity_title, benchmark_df=bnh_equity_df, save_path=save_path)
        if plot_what in ("price_only", "both"):
            save_path = Path(save_dir) / f"{slugify(trades_title)}.png" if save_dir else None
            plot_trades_on_price(pred_df, trades, trades_title, save_path=save_path)


def plot_three_stage_attribution(
    results: Dict[str, Dict[int, pd.DataFrame]], pred_df: pd.DataFrame, holds,
    initial_capital: float, fee_bps: float, slippage_bps: float,
    atr_series_entry, dyn_slip_bps_entry, dyn_slip_bps_exit, risk_free_rate: float,
    save_dir: Optional[Union[str, Path]] = None,
):
    K_plot = holds[0]
    trades_close = pick_trades(results, "Close Peak", K_plot)
    trades_hl = pick_trades(results, "HL Peak", K_plot)
    trades_pure = pick_trades(results, "PredHL Pure Peak", K_plot)

    has_all = (not trades_close.empty and not trades_hl.empty and not trades_pure.empty)

    if not has_all:
        missing = []
        if trades_close.empty:
            missing.append("Close Peak")
        if trades_hl.empty:
            missing.append("HL Peak")
        if trades_pure.empty:
            missing.append("PredHL Pure Peak")
        print(f"[SKIP] 三段式對比圖：以下策略無交易紀錄：{missing}")
        return

    eq_close = equity_curve_from_trades(
        trades_close, pred_df, initial_capital, fee_bps, slippage_bps,
        atr_series_entry, dyn_slip_bps_entry, dyn_slip_bps_exit)
    eq_hl = equity_curve_from_trades(
        trades_hl, pred_df, initial_capital, fee_bps, slippage_bps,
        atr_series_entry, dyn_slip_bps_entry, dyn_slip_bps_exit)
    eq_pure = equity_curve_from_trades(
        trades_pure, pred_df, initial_capital, fee_bps, slippage_bps,
        atr_series_entry, dyn_slip_bps_entry, dyn_slip_bps_exit)

    bnh_norm = initial_capital * (pred_df["Close"] / pred_df["Close"].iloc[0])

    plt.figure(figsize=(14, 6))
    plt.plot(eq_close["Date"], eq_close["equity"], linewidth=1.8, label="A: Close Peak (no TP/SL)")
    plt.plot(eq_hl["Date"], eq_hl["equity"], linewidth=1.8, label="B: HL Peak (no TP/SL)")
    plt.plot(eq_pure["Date"], eq_pure["equity"], linewidth=1.8,
              label="C: PredHL Pure Peak (HL signal + PredHL TP/SL)")
    plt.plot(pred_df["Date"], bnh_norm, linewidth=1.5, linestyle="--", alpha=0.6, label="Buy & Hold")
    all_eq_vals = pd.concat([eq_close["equity"], eq_hl["equity"], eq_pure["equity"], bnh_norm])
    plt.ylim(*set_ybuffer(all_eq_vals))
    plt.title(f"Three-Stage Attribution (Peak) & B&H | H={K_plot}")
    plt.xlabel("Date")
    plt.ylabel("Portfolio Value")
    plt.legend(loc="upper left")
    plt.tight_layout()
    save_path = Path(save_dir) / f"three_stage_attribution_H{K_plot}.png" if save_dir else None
    _save_current_fig(save_path)
    plt.show()
    plt.close()

    perf_close = calculate_performance_metrics(eq_close, pred_df, risk_free_rate)
    perf_hl = calculate_performance_metrics(eq_hl, pred_df, risk_free_rate)
    perf_pure = calculate_performance_metrics(eq_pure, pred_df, risk_free_rate)
    summ_close = summarize_trades(trades_close, fee_bps, slippage_bps, dyn_slip_bps_entry, dyn_slip_bps_exit)
    summ_hl = summarize_trades(trades_hl, fee_bps, slippage_bps, dyn_slip_bps_entry, dyn_slip_bps_exit)
    summ_pure = summarize_trades(trades_pure, fee_bps, slippage_bps, dyn_slip_bps_entry, dyn_slip_bps_exit)

    print(f"\n[FINAL COMPARISON] Peak H={K_plot}")
    print(f"{'Metric':<20} {'A.Close Peak':>16} {'B.HL Peak':>16} {'C.PredHL Pure':>16}"
          f"  {'B-A(Signal)':>12} {'C-B(RiskCtrl)':>14} {'C-A(Total)':>12}")
    print("-" * 114)

    for metric, vals in [
        ("TotalReturn(%)", (perf_close["TotalReturn(%)"], perf_hl["TotalReturn(%)"], perf_pure["TotalReturn(%)"])),
        ("CAGR(%)", (perf_close["CAGR(%)"], perf_hl["CAGR(%)"], perf_pure["CAGR(%)"])),
        ("Sharpe", (perf_close["Sharpe"], perf_hl["Sharpe"], perf_pure["Sharpe"])),
        ("Sortino", (perf_close["Sortino"], perf_hl["Sortino"], perf_pure["Sortino"])),
        ("Calmar", (perf_close["Calmar"], perf_hl["Calmar"], perf_pure["Calmar"])),
        ("MaxDrawdown(%)", (perf_close["MaxDrawdown(%)"], perf_hl["MaxDrawdown(%)"], perf_pure["MaxDrawdown(%)"])),
        ("ProfitFactor", (summ_close["profit_factor"], summ_hl["profit_factor"], summ_pure["profit_factor"])),
        ("WinRate(%)", (summ_close["winrate_%"], summ_hl["winrate_%"], summ_pure["winrate_%"])),
        ("Trades", (summ_close["trades"], summ_hl["trades"], summ_pure["trades"])),
        ("AvgHoldDays", (summ_close["avg_hold_days"], summ_hl["avg_hold_days"], summ_pure["avg_hold_days"])),
    ]:
        a_v, b_v, c_v = vals
        d_ab = b_v - a_v
        d_bc = c_v - b_v
        d_ac = c_v - a_v
        if metric in ["Trades"]:
            fmt_main = lambda x: f"{int(x)}"
            fmt_diff = lambda x: f"{int(x):+d}"
        else:
            fmt_main = lambda x: f"{x:.2f}"
            fmt_diff = lambda x: f"{x:+.2f}"
        print(f"{metric:<20} {fmt_main(a_v):>16} {fmt_main(b_v):>16} {fmt_main(c_v):>16}"
              f"  {fmt_diff(d_ab):>12} {fmt_diff(d_bc):>14} {fmt_diff(d_ac):>12}")
