"""End-to-end pipeline entry point.

Reproduces, in order, what running main.ipynb top-to-bottom does:
  step3 - load pretrained checkpoints/scalers, rebuild eval dataloaders
  step4 - pick the model/dataloader to evaluate, run autoregressive inference
  step5 - run every trading strategy, build the performance report, plot results

Writes summary_df / winrate_summary to <results_dir>/*.csv and every plot to
<results_dir>/plots/*.png (in addition to the usual plt.show()), so a
headless run (e.g. MPLBACKEND=Agg) still leaves persistent output on disk.

Run with:  python -m src.main
           python -m src.main --results-dir results
"""
import argparse
from pathlib import Path

import pandas as pd

from . import config
from .artifacts import load_pretrained_artifacts, rebuild_evaluation_dataloaders
from .inference import run_inference, select_model
from .reporting import (
    build_summary_df,
    build_winrate_summary,
    plot_three_stage_attribution,
    plot_top_results,
    print_assumptions,
    print_performance_report,
    print_signal_and_riskctrl_attribution,
    run_all_strategies,
    select_final_strategy,
)


def main(results_dir: str = "results"):
    results_dir = Path(results_dir)
    plots_dir = results_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # --- step 3: load pretrained artifacts ---
    global_models, global_scalers, global_models_close, global_scalers_close = \
        load_pretrained_artifacts(config.CKPT_DIR)
    global_dl_val, global_dl_test = rebuild_evaluation_dataloaders(
        global_scalers, config.CSV_PATH, date_splits=None)

    # --- step 4: pick model + run inference ---
    model, scalers, dl_used, L_chosen, H_chosen = select_model(
        global_models, global_scalers, global_dl_val, global_dl_test,
        config.HOLDS, config.EVAL_SPLIT,
        config.ENTRY_WHERE, config.EXIT_WHERE, config.MIN_HOLD_DAYS,
        config.FEE_BPS, config.SLIPPAGE_BPS, config.device,
    )

    (pred_df, P_raw, P_close, idx_high, idx_low,
     atr_series_entry, dyn_slip_bps_entry, dyn_slip_bps_exit) = run_inference(
        model, scalers, dl_used, H_chosen,
        config.CSV_PATH, config.EVAL_SPLIT, config.device,
        config.ATR_N, config.COST_MODEL,
        config.OOS_STRESS_TEST, config.OOS_START, config.OOS_END,
    )

    # --- step 5: run all strategies ---
    results = run_all_strategies(
        pred_df, P_raw, P_close, idx_high, idx_low, config.HOLDS,
        config.ENTRY_LAG, config.ALLOW_OVERLAP,
        config.ENTRY_WHERE, config.EXIT_WHERE, config.MIN_HOLD_DAYS,
        config.TP_BUFFER_BPS, config.SL_BUFFER_BPS, config.SAME_DAY_PRIORITY,
        run_all_for_stress=config.RUN_ALL_STRATEGIES_FOR_STRESS,
        final_strategy=config.FINAL_STRATEGY, final_k=config.FINAL_K,
    )

    summary_df = build_summary_df(
        results, pred_df, config.COLS_ORDER, config.MIN_HOLD_DAYS,
        atr_series_entry, dyn_slip_bps_entry, dyn_slip_bps_exit,
    )

    final_strategy, final_k = select_final_strategy(
        summary_df, config.EVAL_SPLIT, config.VALID_STRATEGY_NAMES,
        config.SELECT_BY, config.FINAL_STRATEGY, config.FINAL_K,
    )

    winrate_summary = build_winrate_summary(summary_df)

    if not summary_df.empty:
        summary_path = results_dir / "summary.csv"
        summary_df.to_csv(summary_path, index=False)
        print(f"[SAVE] {summary_path}")
    if not winrate_summary.empty:
        winrate_path = results_dir / "winrate_summary.csv"
        winrate_summary.to_csv(winrate_path, index=False)
        print(f"[SAVE] {winrate_path}")

    print_assumptions(
        config.HOLDS, H_chosen, config.ENTRY_LAG, config.POSITION_SIZING,
        config.ALLOW_OVERLAP, config.MIN_HOLD_DAYS,
        config.TP_BUFFER_BPS, config.SL_BUFFER_BPS,
    )
    print_performance_report(summary_df, winrate_summary, config.EVAL_SPLIT)
    print_signal_and_riskctrl_attribution(summary_df, config.HOLDS)

    bnh_equity_df = pd.DataFrame({
        "Date": pred_df["Date"],
        "equity": config.INITIAL_CAPITAL * (pred_df["Close"] / pred_df["Close"].iloc[0])
    })

    plot_top_results(
        results, summary_df, pred_df, config.EVAL_SPLIT, config.VALID_STRATEGY_NAMES,
        config.PLOT_WHAT, config.INITIAL_CAPITAL, config.FEE_BPS, config.SLIPPAGE_BPS,
        atr_series_entry, dyn_slip_bps_entry, dyn_slip_bps_exit, bnh_equity_df,
        save_dir=plots_dir,
    )

    plot_three_stage_attribution(
        results, pred_df, config.HOLDS,
        config.INITIAL_CAPITAL, config.FEE_BPS, config.SLIPPAGE_BPS,
        atr_series_entry, dyn_slip_bps_entry, dyn_slip_bps_exit, config.RISK_FREE_RATE,
        save_dir=plots_dir,
    )

    return results, summary_df, winrate_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the full inference + backtest pipeline.")
    parser.add_argument("--results-dir", default="results",
                         help="Directory to write summary.csv / winrate_summary.csv / plots/*.png into")
    args = parser.parse_args()
    main(results_dir=args.results_dir)
