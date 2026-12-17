# Updated evaluation protocol

- Signals are committed after the forecast-origin close. Scheduled entry stays at
  the future close. The *buffered* model prices must bracket the known origin
  close for Filter, Fixed, ATR and PredHL Pure. An unexpected fill outside the
  range stays on the books. Close and HL remain unscreened controls.
- Forecast index zero means tomorrow. For a close entry at step e and planned
  exit at step x, predicted bounds use steps e+1 through x inclusive. Invalid
  or same-day plans are skipped. Candidates are ignored while a plan is pending
  or invested. The next forecast origin is the session after sale.
- Filter uses only the eligibility screen. Fixed uses ±2% of fill price.
  ATR uses ±2 times the trailing 14-session mean true range at origin,
  centered on the fill. PredHL Pure uses the forecast high/low extrema
  with 10 bps inward buffers. These are fixed controls, not tuned optima.
- Trigger day 3 means first check on entry+3. It does not extend the planned
  exit. Check gaps at the open first. For intraday double touches use stop
  first by default. Otherwise exit at the scheduled close or liquidate at
  the last evaluation close if sooner. Daily bars cannot resolve intraday order.
- HLC repair includes the predicted close only. The optional origin-open
  envelope replicates the old anchor for sensitivity analysis. Raw metrics
  always precede repair. Trading rules are the corrected rules in all variants.
- Each period starts flat with 100,000 USD and no overlapping positions.
  Use 0.5 bps slippage per side, no fees, zero cash yield and price returns
  excluding distributions. Buy-and-hold is the gross first-to-last close change.
  The 2022 scenario is a subset of the test period and starts flat too.
- Full runs on the bundled data share 852 forecast origins from 2022-03-11
  through 2025-08-04 across L=10/60/90. Each forecast needs 30 subsequent
  price observations for scoring. Those target bars after the final origin
  are excluded from the trading calendar. A single L=10 run has 932 origins.
- The selection rule and backtest changes were developed after the original
  study. A new independent holdout would be required for confirmatory claims.

---

# Revision notes — EAAI revision (branch revision-eaai)

This branch contains the revised source code and evaluation results prepared for the EAAI revision. `main` is unchanged.

## Changes
- `src/`: modular source split from `main.ipynb` (config, data, model, train, inference, backtest, reporting, artifacts, main).
- `src/train.py`: trains the HL (High/Low/Close) and Close-only decoder-only models with teacher forcing.
  - Main regression loss: `--loss smooth_l1 --smooth-l1-beta 0.1` (default), matching the paper's Smooth L1 loss; `--loss mse` is available for comparison.
  - Soft structural penalty from the paper (eq. constraint): `--struct-weight` sets lambda_HL = lambda_C. Default changed from the paper's 0.05 to **0.2**, the setting finalized in this revision for Smooth L1.
  - Early stopping monitors the validation main regression loss (without the penalty).
- Backtest settings aligned with the paper: MIN_HOLD_DAYS = 3 for the predicted-boundary (G3) strategies, slippage 0.5 bps.
- `results_revised/`: evaluation of the finalized configuration SmoothL1(β=0.1) + λ=0.2, seed 42, for L = 10, 60, 90 (H = 30):
  - `RESULTS_REVISED_REPORT.md`: full report, including the MSE vs SmoothL1 comparisons, the λ sweep, and 5-seed statistics.
  - `forecast_metrics_test.csv`, `backtest_summary_all.csv`, `regime_breakdown_all.csv`.
  - `multiseed_L10_L60_L90_summary.csv` (and `multiseed_L10_L60_L90_all_seeds.csv`): 5-seed statistics (seeds 42, 123, 456, 789, 2024).
- Section 4.1.2 architecture comparison (SPY, L in {10, 60, 90}, H = 30, seeds 42, 123, 456, 789, 2024): `src/revision_common.py` and `src/run_arch_comparison.py` compare `VECM`, `Encoder-Decoder Transformer`, `iTransformer`, and `Decoder-Only Transformer`. Results: `results_revised/arch_comparison_5seed.csv`, `results_revised/arch_comparison_summary.csv`, and `results_revised/vecm_spec.json` (VECM is deterministic, so one row per L).
- Section 4.3 ablations of the revised full-history decoder-only Transformer, same L/H/seeds: `src/run_ablations.py` (shared helpers in `src/revision_common.py`).
  - Geometric vs raw OHLCV: `results_revised/ablation_geometry_5seed.csv` and `results_revised/ablation_geometry_summary.csv`.
  - Joint H/L/C vs Close-only: `results_revised/ablation_hl_vs_close_5seed.csv` and `results_revised/ablation_hl_vs_close_summary.csv`.

Model checkpoints (`.pt`, `.pkl`) are not included in this branch.
