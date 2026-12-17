# Revised HL_Code: training + backtest evaluation (full-history prefix Decoder-only, logit_clip=1e-3)

Run on box, 2026-12-17 (Asia/Taipei). Training: python -m src.train --ckpt-dir model_checkpoints_revised --pairs 10:30 60:30 90:30 --seed 42 (defaults: epochs=40, patience=6, lr=1e-3, batch=64, AdamW, grad clip 1.0; seed = torch.manual_seed(42) only). Config: MIN_HOLD_DAYS=3, SLIPPAGE_BPS=0.5, FEE_BPS=0, COST_MODEL=static, HOLDS=[30].

## 1. Training convergence

| L | model | best_epoch | best_val_mse | epochs_run | early_stopped | runtime_s |
|---|---|---|---|---|---|---|
| 10 | HL (soft structural penalty, struct_weight=0.05) | 5 | 1.105663 | 11 | True | 42 |
| 10 | HL (before penalty, superseded) | 10 | 1.154797 | 16 | True | 61 |
| 10 | Close | 11 | 1.10 | 17 | True | 62 |
| 60 | HL | 6 | 1.14 | 12 | True | 130 |
| 60 | Close | 6 | 1.13 | 12 | True | 141 |
| 90 | HL | 6 | 1.19 | 12 | True | 212 |
| 90 | Close | 6 | 1.16 | 12 | True | 210 |

best_val_mse = teacher-forced validation MSE in standardized relative space (train.py objective). runtime_s = wall clock from model init to checkpoint save.

## 2. Test-set forecasting quality (autoregressive predict, all horizons h=1..30)

Definitions: price space = predictions inverted with the pipeline inverse transforms (HL model d_out=3; High/Low reconstructed from the predicted Close path, BEFORE enforce_ohlc_physical_constraints); rel = relative-return space (ratio vs previous close). MAE/MSE averaged over all test windows x 30 horizons. LogicErr_raw = share of predicted bars with (High < Low) or (Close > High) or (Close < Low) before the pipeline constraint; LogicErr_corrected = same after the constraint that the backtest actually uses. Note: test origin windows differ by L (dataset starts at index L-1 within the test split), so windows: L10 932 (from 2021-11-15), L60 882 (from 2022-01-27), L90 852 (from 2022-03-11).

| L | N_windows | High_MAE_price | High_MSE_price | Low_MAE_price | Low_MSE_price | Close_MAE_price | Close_MSE_price | High_MAE_rel | Low_MAE_rel | Close_MAE_rel | High_MAE_price_h1 | Low_MAE_price_h1 | Close_MAE_price_h1 | LogicErr_raw_pct | LogicErr_corrected_pct | TF_test_MSE_std_HL | AR_test_MSE_std_HL | CloseOnlyModel_Close_MAE_price |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 (with penalty) | 932 | 15.9495 | 418.6064 | 17.6615 | 504.9839 | 17.3706 | 485.2307 | 0.0065 | 0.0067 | 0.0084 | 2.9547 | 3.1045 | 3.8916 | 0.0000 | 0.0000 | 0.9027 | 0.9171 | 14.3687 |
| 10 (before penalty) | 932 | 26.2384 | 1157.1032 | 28.7189 | 1392.1415 | 28.7814 | 1357.5404 | 0.0063 | 0.0066 | 0.0087 | 3.0509 | 2.9914 | 4.7304 | 50.6617 | 0.0000 | 0.9745 | 0.9977 | 14.3687 |
| 60 | 882 | 16.5007 | 536.9426 | 17.5624 | 644.5325 | 17.2172 | 597.5982 | 0.0062 | 0.0064 | 0.0083 | 3.4356 | 3.1148 | 4.2657 | 0.0000 | 0.0000 | 0.9006 | 0.9429 | 14.3886 |
| 90 | 852 | 14.7422 | 353.3056 | 15.9082 | 414.8175 | 15.5826 | 392.2574 | 0.0059 | 0.0064 | 0.0080 | 2.7933 | 3.0725 | 3.7820 | 0.0000 | 0.0000 | 0.8203 | 0.8889 | 14.0719 |

## L=10, H=30 - Full test period

After soft structural penalty (struct_weight=0.05):

| Strategy | TotalReturn(%) | B&H(%) | CAGR(%) | Sharpe | Sortino | Calmar | MaxDrawdown(%) | WinRate(%) | Trades | AvgHoldDays | TimeInMarketPct | ExposureAdjReturnPct | ExposureAdjExcessVsBH(%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Close Peak | 25.56 | 35.03 | 6.31 | 0.53 | 0.83 | 0.41 | -15.35 | 53.93 | 280 | 1.30 | 39.91 | 64.04 | 29.01 |
| Close Trough2Peak | -4.66 | 35.03 | -1.27 | -0.18 | -0.22 | -0.08 | -15.46 | 53.85 | 13 | 5.20 | 7.19 | -64.82 | -99.85 |
| HL Peak | 22.81 | 35.03 | 5.68 | 0.44 | 0.66 | 0.25 | -22.55 | 59.36 | 187 | 3.00 | 59.87 | 38.10 | 3.07 |
| HL Trough2Peak | -11.95 | 35.03 | -3.37 | -0.76 | -0.89 | -0.27 | -12.70 | 40.91 | 22 | 1.30 | 3.00 | -397.76 | -432.79 |
| PredHL Pure Peak | 21.71 | 35.03 | 5.43 | 0.45 | 0.71 | 0.65 | -8.35 | 55.15 | 165 | 3.30 | 57.73 | 37.61 | 2.58 |
| PredHL Pure Trough2Peak | -2.24 | 35.03 | -0.61 | -0.13 | -0.17 | -0.07 | -8.70 | 47.06 | 17 | 1.10 | 1.93 | -115.98 | -151.01 |

Before penalty (superseded L=10 HL checkpoint):

| Strategy | TotalReturn(%) | B&H(%) | CAGR(%) | Sharpe | Sortino | Calmar | MaxDrawdown(%) | WinRate(%) | Trades | AvgHoldDays | TimeInMarketPct | ExposureAdjReturnPct | ExposureAdjExcessVsBH(%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Close Peak | 25.12 | 35.03 | 6.21 | 0.43 | 0.61 | 0.22 | -28.29 | 60.00 | 30 | 29.00 | 93.35 | 26.91 | -8.12 |
| Close Trough2Peak | 29.30 | 35.03 | 7.16 | 0.48 | 0.69 | 0.24 | -29.41 | 63.33 | 30 | 28.00 | 90.13 | 32.51 | -2.52 |
| HL Peak | 25.12 | 35.03 | 6.21 | 0.43 | 0.61 | 0.22 | -28.29 | 60.00 | 30 | 29.00 | 93.35 | 26.91 | -8.12 |
| HL Trough2Peak | 29.30 | 35.03 | 7.16 | 0.48 | 0.69 | 0.24 | -29.41 | 63.33 | 30 | 28.00 | 90.13 | 32.51 | -2.52 |
| PredHL Pure Peak | 33.79 | 35.03 | 8.14 | 0.55 | 0.81 | 0.43 | -18.80 | 28.36 | 67 | 11.60 | 83.37 | 40.53 | 5.50 |
| PredHL Pure Trough2Peak | 56.60 | 35.03 | 12.82 | 0.91 | 1.33 | 1.05 | -12.15 | 29.09 | 55 | 12.60 | 74.14 | 76.34 | 41.31 |

## L=10, H=30 - 2022 stress period

After soft structural penalty (struct_weight=0.05):

| Strategy | TotalReturn(%) | B&H(%) | CAGR(%) | Sharpe | Sortino | Calmar | MaxDrawdown(%) | WinRate(%) | Trades | AvgHoldDays | TimeInMarketPct | ExposureAdjReturnPct | ExposureAdjExcessVsBH(%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Close Peak | -2.36 | -25.36 | -3.05 | -0.10 | -0.13 | -0.26 | -11.67 | 50.00 | 52 | 1.70 | 45.92 | -5.14 | 20.22 |
| Close Trough2Peak | 5.51 | -25.36 | 7.19 | 1.15 | 2.15 | 2.86 | -2.52 | 50.00 | 4 | 4.80 | 9.69 | 56.84 | 82.20 |
| HL Peak | -11.56 | -25.36 | -14.71 | -0.79 | -1.05 | -0.93 | -15.78 | 51.28 | 39 | 3.00 | 59.69 | -19.37 | 5.99 |
| HL Trough2Peak | -0.47 | -25.36 | -0.60 | -0.08 | -0.14 | -0.18 | -3.28 | 25.00 | 8 | 1.20 | 5.10 | -9.21 | 16.15 |
| PredHL Pure Peak | 1.49 | -25.36 | 1.94 | 0.20 | 0.29 | 0.34 | -5.65 | 45.45 | 33 | 3.20 | 53.57 | 2.78 | 28.14 |
| PredHL Pure Trough2Peak | -4.35 | -25.36 | -5.60 | -1.11 | -1.33 | -0.87 | -6.41 | 0.00 | 4 | 3.00 | 6.12 | -71.05 | -45.69 |

Before penalty (superseded L=10 HL checkpoint):

| Strategy | TotalReturn(%) | B&H(%) | CAGR(%) | Sharpe | Sortino | Calmar | MaxDrawdown(%) | WinRate(%) | Trades | AvgHoldDays | TimeInMarketPct | ExposureAdjReturnPct | ExposureAdjExcessVsBH(%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Close Peak | -20.83 | -25.36 | -26.10 | -1.18 | -1.57 | -1.18 | -22.21 | 28.57 | 7 | 26.00 | 92.86 | -22.43 | 2.93 |
| Close Trough2Peak | -19.84 | -25.36 | -24.90 | -1.13 | -1.50 | -1.20 | -20.80 | 28.57 | 7 | 25.00 | 89.29 | -22.22 | 3.14 |
| HL Peak | -20.83 | -25.36 | -26.10 | -1.18 | -1.57 | -1.18 | -22.21 | 28.57 | 7 | 26.00 | 92.86 | -22.43 | 2.93 |
| HL Trough2Peak | -19.84 | -25.36 | -24.90 | -1.13 | -1.50 | -1.20 | -20.80 | 28.57 | 7 | 25.00 | 89.29 | -22.22 | 3.14 |
| PredHL Pure Peak | -9.99 | -25.36 | -12.75 | -0.55 | -0.74 | -0.98 | -12.99 | 15.79 | 19 | 7.80 | 75.51 | -13.23 | 12.13 |
| PredHL Pure Trough2Peak | -1.08 | -25.36 | -1.40 | 0.02 | 0.03 | -0.12 | -11.26 | 16.67 | 12 | 10.70 | 65.31 | -1.65 | 23.71 |

## L=10, H=30 - Market regime breakdown (full test period; trailing 60-day return, +/-5%, no lookahead)

After soft structural penalty (struct_weight=0.05):

| Strategy | Regime | Days | StrategyReturn(%) | B&H(%) | Excess(%) | StrategyMaxDD(%) | B&H_MaxDD(%) | StrategySharpe | B&H_Sharpe | TimeInMarket(%) |
|---|---|---|---|---|---|---|---|---|---|---|
| Close Peak | Bull | 320 | 0.75 | 0.70 | 0.05 | -9.26 | -11.28 | 0.12 | 0.11 | 33.44 |
| Close Peak | Sideways | 394 | -11.84 | -0.07 | -11.77 | -25.25 | -29.96 | -0.68 | 0.08 | 39.59 |
| Close Peak | Bear | 157 | 41.33 | 39.60 | 1.73 | -5.00 | -8.86 | 2.44 | 1.92 | 53.50 |
| Close Peak | Warmup | 61 | 0.03 | -3.87 | 3.90 | -4.25 | -9.73 | 0.08 | -0.82 | 40.98 |
| Close Trough2Peak | Bull | 320 | 1.09 | 0.70 | 0.39 | -0.00 | -11.28 | 0.88 | 0.11 | 0.31 |
| Close Trough2Peak | Sideways | 394 | -8.27 | -0.07 | -8.20 | -8.84 | -29.96 | -0.88 | 0.08 | 9.39 |
| Close Trough2Peak | Bear | 157 | 2.53 | 39.60 | -37.07 | -9.90 | -8.86 | 0.42 | 1.92 | 15.92 |
| Close Trough2Peak | Warmup | 61 | 0.28 | -3.87 | 4.16 | -0.62 | -9.73 | 0.58 | -0.82 | 6.56 |
| HL Peak | Bull | 320 | -6.71 | 0.70 | -7.40 | -14.18 | -11.28 | -0.45 | 0.11 | 57.19 |
| HL Peak | Sideways | 394 | 16.46 | -0.07 | 16.53 | -14.31 | -29.96 | 0.85 | 0.08 | 59.90 |
| HL Peak | Bear | 157 | 12.99 | 39.60 | -26.61 | -10.37 | -8.86 | 0.90 | 1.92 | 66.24 |
| HL Peak | Warmup | 61 | 0.04 | -3.87 | 3.92 | -6.30 | -9.73 | 0.08 | -0.82 | 57.38 |
| HL Trough2Peak | Bull | 320 | -2.11 | 0.70 | -2.81 | -3.17 | -11.28 | -0.72 | 0.11 | 0.94 |
| HL Trough2Peak | Sideways | 394 | -12.28 | -0.07 | -12.21 | -12.28 | -29.96 | -1.57 | 0.08 | 4.06 |
| HL Trough2Peak | Bear | 157 | 3.05 | 39.60 | -36.55 | -2.07 | -8.86 | 0.83 | 1.92 | 4.46 |
| HL Trough2Peak | Warmup | 61 | -0.50 | -3.87 | 3.38 | -0.50 | -9.73 | -2.50 | -0.82 | 3.28 |
| PredHL Pure Peak | Bull | 320 | -8.98 | 0.70 | -9.68 | -11.47 | -11.28 | -0.71 | 0.11 | 59.38 |
| PredHL Pure Peak | Sideways | 394 | 8.75 | -0.07 | 8.82 | -10.86 | -29.96 | 0.51 | 0.08 | 58.12 |
| PredHL Pure Peak | Bear | 157 | 22.89 | 39.60 | -16.71 | -7.64 | -8.86 | 1.59 | 1.92 | 52.87 |
| PredHL Pure Peak | Warmup | 61 | 0.06 | -3.87 | 3.93 | -3.45 | -9.73 | 0.08 | -0.82 | 59.02 |
| PredHL Pure Trough2Peak | Bull | 320 | 1.65 | 0.70 | 0.96 | -0.10 | -11.28 | 1.36 | 0.11 | 0.00 |
| PredHL Pure Trough2Peak | Sideways | 394 | -6.07 | -0.07 | -6.00 | -8.72 | -29.96 | -1.02 | 0.08 | 3.55 |
| PredHL Pure Trough2Peak | Bear | 157 | 1.95 | 39.60 | -37.65 | -4.39 | -8.86 | 0.46 | 1.92 | 2.55 |
| PredHL Pure Trough2Peak | Warmup | 61 | 0.43 | -3.87 | 4.30 | 0.00 | -9.73 | 2.05 | -0.82 | 0.00 |

Before penalty (superseded L=10 HL checkpoint):

| Strategy | Regime | Days | StrategyReturn(%) | B&H(%) | Excess(%) | StrategyMaxDD(%) | B&H_MaxDD(%) | StrategySharpe | B&H_Sharpe | TimeInMarket(%) |
|---|---|---|---|---|---|---|---|---|---|---|
| Close Peak | Bull | 320 | 4.40 | 0.70 | 3.70 | -9.99 | -11.28 | 0.34 | 0.11 | 92.81 |
| Close Peak | Sideways | 394 | -3.72 | -0.07 | -3.65 | -31.10 | -29.96 | -0.07 | 0.08 | 93.91 |
| Close Peak | Bear | 157 | 29.34 | 39.60 | -10.26 | -10.32 | -8.86 | 1.57 | 1.92 | 92.99 |
| Close Peak | Warmup | 61 | -3.76 | -3.87 | 0.11 | -9.73 | -9.73 | -0.80 | -0.82 | 93.44 |
| Close Trough2Peak | Bull | 320 | 9.04 | 0.70 | 8.34 | -9.30 | -11.28 | 0.63 | 0.11 | 90.00 |
| Close Trough2Peak | Sideways | 394 | -0.90 | -0.07 | -0.83 | -29.63 | -29.96 | 0.04 | 0.08 | 90.61 |
| Close Trough2Peak | Bear | 157 | 24.75 | 39.60 | -14.84 | -12.13 | -8.86 | 1.37 | 1.92 | 89.17 |
| Close Trough2Peak | Warmup | 61 | -4.08 | -3.87 | -0.21 | -9.73 | -9.73 | -0.88 | -0.82 | 90.16 |
| HL Peak | Bull | 320 | 4.40 | 0.70 | 3.70 | -9.99 | -11.28 | 0.34 | 0.11 | 92.81 |
| HL Peak | Sideways | 394 | -3.72 | -0.07 | -3.65 | -31.10 | -29.96 | -0.07 | 0.08 | 93.91 |
| HL Peak | Bear | 157 | 29.34 | 39.60 | -10.26 | -10.32 | -8.86 | 1.57 | 1.92 | 92.99 |
| HL Peak | Warmup | 61 | -3.76 | -3.87 | 0.11 | -9.73 | -9.73 | -0.80 | -0.82 | 93.44 |
| HL Trough2Peak | Bull | 320 | 9.04 | 0.70 | 8.34 | -9.30 | -11.28 | 0.63 | 0.11 | 90.00 |
| HL Trough2Peak | Sideways | 394 | -0.90 | -0.07 | -0.83 | -29.63 | -29.96 | 0.04 | 0.08 | 90.61 |
| HL Trough2Peak | Bear | 157 | 24.75 | 39.60 | -14.84 | -12.13 | -8.86 | 1.37 | 1.92 | 89.17 |
| HL Trough2Peak | Warmup | 61 | -4.08 | -3.87 | -0.21 | -9.73 | -9.73 | -0.88 | -0.82 | 90.16 |
| PredHL Pure Peak | Bull | 320 | 1.05 | 0.70 | 0.36 | -11.16 | -11.28 | 0.13 | 0.11 | 88.12 |
| PredHL Pure Peak | Sideways | 394 | 8.87 | -0.07 | 8.94 | -21.13 | -29.96 | 0.44 | 0.08 | 83.25 |
| PredHL Pure Peak | Bear | 157 | 31.28 | 39.60 | -8.32 | -8.42 | -8.86 | 1.76 | 1.92 | 78.34 |
| PredHL Pure Peak | Warmup | 61 | -7.37 | -3.87 | -3.50 | -8.39 | -9.73 | -2.16 | -0.82 | 72.13 |
| PredHL Pure Trough2Peak | Bull | 320 | -7.55 | 0.70 | -8.25 | -15.08 | -11.28 | -0.47 | 0.11 | 85.62 |
| PredHL Pure Trough2Peak | Sideways | 394 | 16.48 | -0.07 | 16.55 | -12.68 | -29.96 | 0.86 | 0.08 | 68.27 |
| PredHL Pure Trough2Peak | Bear | 157 | 44.57 | 39.60 | 4.97 | -6.34 | -8.86 | 2.77 | 1.92 | 71.34 |
| PredHL Pure Trough2Peak | Warmup | 61 | 0.59 | -3.87 | 4.47 | -6.57 | -9.73 | 0.24 | -0.82 | 59.02 |

2022 stress period, after penalty:

| Strategy | Regime | Days | StrategyReturn(%) | B&H(%) | Excess(%) | StrategyMaxDD(%) | B&H_MaxDD(%) | StrategySharpe | B&H_Sharpe | TimeInMarket(%) |
|---|---|---|---|---|---|---|---|---|---|---|
| Close Peak | Bull | 11 | 2.20 | -6.46 | 8.66 | -0.01 | -6.46 | 6.76 | -5.73 | 27.27 |
| Close Peak | Sideways | 62 | -13.11 | -22.90 | 9.80 | -14.29 | -22.90 | -3.32 | -4.79 | 48.39 |
| Close Peak | Bear | 62 | 4.16 | 7.79 | -3.63 | -5.00 | -8.86 | 0.92 | 1.22 | 48.39 |
| Close Peak | Warmup | 61 | 5.56 | -3.98 | 9.54 | -5.21 | -12.87 | 1.69 | -0.68 | 44.26 |
| Close Trough2Peak | Bull | 11 | 0.00 | -6.46 | 6.46 | 0.00 | -6.46 | 0.00 | -5.73 | 0.00 |
| Close Trough2Peak | Sideways | 62 | -0.93 | -22.90 | 21.98 | -2.25 | -22.90 | -0.97 | -4.79 | 6.45 |
| Close Trough2Peak | Bear | 62 | 4.78 | 7.79 | -3.01 | -2.10 | -8.86 | 2.41 | 1.22 | 17.74 |
| Close Trough2Peak | Warmup | 61 | 1.63 | -3.98 | 5.61 | -1.78 | -12.87 | 1.06 | -0.68 | 6.56 |
| HL Peak | Bull | 11 | -2.23 | -6.46 | 4.23 | -2.98 | -6.46 | -3.48 | -5.73 | 63.64 |
| HL Peak | Sideways | 62 | -14.14 | -22.90 | 8.76 | -15.29 | -22.90 | -3.69 | -4.79 | 61.29 |
| HL Peak | Bear | 62 | 3.08 | 7.79 | -4.71 | -8.17 | -8.86 | 0.67 | 1.22 | 56.45 |
| HL Peak | Warmup | 61 | 2.21 | -3.98 | 6.19 | -6.56 | -12.87 | 0.66 | -0.68 | 60.66 |
| HL Trough2Peak | Bull | 11 | 0.00 | -6.46 | 6.46 | 0.00 | -6.46 | 0.00 | -5.73 | 0.00 |
| HL Trough2Peak | Sideways | 62 | -2.80 | -22.90 | 20.11 | -2.80 | -22.90 | -3.54 | -4.79 | 4.84 |
| HL Trough2Peak | Bear | 62 | 4.49 | 7.79 | -3.30 | -0.20 | -8.86 | 2.72 | 1.22 | 4.84 |
| HL Trough2Peak | Warmup | 61 | -2.00 | -3.98 | 1.98 | -3.28 | -12.87 | -1.33 | -0.68 | 6.56 |
| PredHL Pure Peak | Bull | 11 | -5.77 | -6.46 | 0.69 | -5.77 | -6.46 | -11.26 | -5.73 | 45.45 |
| PredHL Pure Peak | Sideways | 62 | 0.11 | -22.90 | 23.02 | -8.43 | -22.90 | 0.11 | -4.79 | 58.06 |
| PredHL Pure Peak | Bear | 62 | 10.41 | 7.79 | 2.62 | -5.19 | -8.86 | 2.21 | 1.22 | 50.00 |
| PredHL Pure Peak | Warmup | 61 | -2.55 | -3.98 | 1.43 | -5.65 | -12.87 | -0.59 | -0.68 | 54.10 |
| PredHL Pure Trough2Peak | Bull | 11 | 0.00 | -6.46 | 6.46 | 0.00 | -6.46 | 0.00 | -5.73 | 0.00 |
| PredHL Pure Trough2Peak | Sideways | 62 | -4.33 | -22.90 | 18.57 | -4.33 | -22.90 | -2.65 | -4.79 | 14.52 |
| PredHL Pure Trough2Peak | Bear | 62 | -0.00 | 7.79 | -7.79 | -0.00 | -8.86 | -2.02 | 1.22 | 0.00 |
| PredHL Pure Trough2Peak | Warmup | 61 | -0.01 | -3.98 | 3.97 | -2.16 | -12.87 | 0.02 | -0.68 | 4.92 |

## L=60, H=30 - Full test period

| Strategy | TotalReturn(%) | B&H(%) | CAGR(%) | Sharpe | Sortino | Calmar | MaxDrawdown(%) | WinRate(%) | Trades | AvgHoldDays | TimeInMarketPct | ExposureAdjReturnPct | ExposureAdjExcessVsBH(%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Close Peak | 50.21 | 46.36 | 12.26 | 0.74 | 1.08 | 0.49 | -25.03 | 62.07 | 29 | 28.40 | 93.42 | 53.74 | 7.38 |
| Close Trough2Peak | 46.07 | 46.36 | 11.37 | 0.70 | 1.04 | 0.53 | -21.29 | 58.62 | 29 | 27.40 | 90.14 | 51.11 | 4.75 |
| HL Peak | 33.10 | 46.36 | 8.47 | 0.54 | 0.79 | 0.34 | -25.03 | 62.07 | 29 | 28.40 | 93.42 | 35.43 | -10.93 |
| HL Trough2Peak | 42.43 | 46.36 | 10.57 | 0.66 | 0.98 | 0.50 | -21.29 | 62.07 | 29 | 27.40 | 90.14 | 47.07 | 0.71 |
| PredHL Pure Peak | 33.85 | 46.36 | 8.64 | 0.59 | 0.87 | 0.47 | -18.34 | 33.77 | 77 | 9.10 | 79.48 | 42.59 | -3.77 |
| PredHL Pure Trough2Peak | 40.52 | 46.36 | 10.15 | 0.73 | 1.09 | 0.59 | -17.21 | 33.33 | 75 | 7.80 | 66.44 | 60.99 | 14.63 |

## L=60, H=30 - 2022 stress period

| Strategy | TotalReturn(%) | B&H(%) | CAGR(%) | Sharpe | Sortino | Calmar | MaxDrawdown(%) | WinRate(%) | Trades | AvgHoldDays | TimeInMarketPct | ExposureAdjReturnPct | ExposureAdjExcessVsBH(%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Close Peak | -22.39 | -17.32 | -30.16 | -1.42 | -1.86 | -1.20 | -25.04 | 16.67 | 6 | 27.80 | 93.30 | -24.00 | -6.68 |
| Close Trough2Peak | -19.96 | -17.32 | -27.04 | -1.32 | -1.76 | -1.27 | -21.29 | 16.67 | 6 | 26.80 | 89.94 | -22.19 | -4.87 |
| HL Peak | -22.39 | -17.32 | -30.16 | -1.42 | -1.86 | -1.20 | -25.04 | 16.67 | 6 | 27.80 | 93.30 | -24.00 | -6.68 |
| HL Trough2Peak | -19.96 | -17.32 | -27.04 | -1.32 | -1.76 | -1.27 | -21.29 | 16.67 | 6 | 26.80 | 89.94 | -22.19 | -4.87 |
| PredHL Pure Peak | -13.23 | -17.32 | -18.20 | -0.86 | -1.12 | -1.12 | -16.24 | 25.00 | 20 | 6.60 | 73.74 | -17.94 | -0.62 |
| PredHL Pure Trough2Peak | -4.80 | -17.32 | -6.72 | -0.27 | -0.37 | -0.59 | -11.42 | 20.00 | 15 | 7.20 | 60.34 | -7.96 | 9.36 |

## L=60, H=30 - Market regime breakdown (full test period; trailing 60-day return, +/-5%, no lookahead)

| Strategy | Regime | Days | StrategyReturn(%) | B&H(%) | Excess(%) | StrategyMaxDD(%) | B&H_MaxDD(%) | StrategySharpe | B&H_Sharpe | TimeInMarket(%) |
|---|---|---|---|---|---|---|---|---|---|---|
| Close Peak | Bull | 320 | -1.83 | 0.70 | -2.53 | -12.65 | -11.28 | -0.05 | 0.11 | 94.06 |
| Close Peak | Sideways | 369 | 20.65 | 13.89 | 6.76 | -21.67 | -20.18 | 0.90 | 0.63 | 93.50 |
| Close Peak | Bear | 132 | 32.72 | 28.44 | 4.28 | -8.54 | -8.86 | 1.96 | 1.68 | 91.67 |
| Close Peak | Warmup | 61 | -4.44 | -0.63 | -3.81 | -9.02 | -9.02 | -0.80 | -0.01 | 93.44 |
| Close Trough2Peak | Bull | 320 | -1.11 | 0.70 | -1.81 | -9.68 | -11.28 | -0.02 | 0.11 | 90.94 |
| Close Trough2Peak | Sideways | 369 | 15.45 | 13.89 | 1.57 | -22.21 | -20.18 | 0.71 | 0.63 | 90.24 |
| Close Trough2Peak | Bear | 132 | 39.33 | 28.44 | 10.89 | -8.54 | -8.86 | 2.30 | 1.68 | 87.88 |
| Close Trough2Peak | Warmup | 61 | -8.17 | -0.63 | -7.54 | -10.22 | -9.02 | -1.68 | -0.01 | 90.16 |
| HL Peak | Bull | 320 | -2.91 | 0.70 | -3.60 | -12.65 | -11.28 | -0.12 | 0.11 | 93.44 |
| HL Peak | Sideways | 369 | 16.36 | 13.89 | 2.47 | -21.67 | -20.18 | 0.74 | 0.63 | 93.50 |
| HL Peak | Bear | 132 | 23.29 | 28.44 | -5.15 | -8.87 | -8.86 | 1.48 | 1.68 | 93.18 |
| HL Peak | Warmup | 61 | -4.44 | -0.63 | -3.81 | -9.02 | -9.02 | -0.80 | -0.01 | 93.44 |
| HL Trough2Peak | Bull | 320 | 0.54 | 0.70 | -0.16 | -9.86 | -11.28 | 0.09 | 0.11 | 90.00 |
| HL Trough2Peak | Sideways | 369 | 17.86 | 13.89 | 3.97 | -22.21 | -20.18 | 0.80 | 0.63 | 90.51 |
| HL Trough2Peak | Bear | 132 | 30.89 | 28.44 | 2.45 | -8.61 | -8.86 | 1.89 | 1.68 | 89.39 |
| HL Trough2Peak | Warmup | 61 | -8.17 | -0.63 | -7.54 | -10.22 | -9.02 | -1.68 | -0.01 | 90.16 |
| PredHL Pure Peak | Bull | 320 | -0.76 | 0.70 | -1.45 | -10.87 | -11.28 | 0.01 | 0.11 | 86.88 |
| PredHL Pure Peak | Sideways | 369 | 2.35 | 13.89 | -11.53 | -17.59 | -20.18 | 0.19 | 0.63 | 76.15 |
| PredHL Pure Peak | Bear | 132 | 35.36 | 28.44 | 6.92 | -6.90 | -8.86 | 2.25 | 1.68 | 70.45 |
| PredHL Pure Peak | Warmup | 61 | -2.65 | -0.63 | -2.02 | -9.86 | -9.02 | -0.52 | -0.01 | 80.33 |
| PredHL Pure Trough2Peak | Bull | 320 | -8.96 | 0.70 | -9.66 | -13.69 | -11.28 | -0.63 | 0.11 | 73.12 |
| PredHL Pure Trough2Peak | Sideways | 369 | 18.38 | 13.89 | 4.50 | -11.94 | -20.18 | 1.02 | 0.63 | 63.41 |
| PredHL Pure Trough2Peak | Bear | 132 | 35.68 | 28.44 | 7.24 | -6.93 | -8.86 | 2.41 | 1.68 | 59.85 |
| PredHL Pure Trough2Peak | Warmup | 61 | -3.89 | -0.63 | -3.26 | -10.32 | -9.02 | -0.95 | -0.01 | 63.93 |

## L=90, H=30 - Full test period

| Strategy | TotalReturn(%) | B&H(%) | CAGR(%) | Sharpe | Sortino | Calmar | MaxDrawdown(%) | WinRate(%) | Trades | AvgHoldDays | TimeInMarketPct | ExposureAdjReturnPct | ExposureAdjExcessVsBH(%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Close Peak | 40.63 | 50.25 | 10.55 | 0.83 | 1.29 | 0.61 | -17.42 | 52.53 | 217 | 1.90 | 48.83 | 83.21 | 32.96 |
| Close Trough2Peak | 18.91 | 50.25 | 5.23 | 0.71 | 1.09 | 0.28 | -18.38 | 46.15 | 26 | 7.80 | 23.83 | 79.37 | 29.12 |
| HL Peak | 23.68 | 50.25 | 6.45 | 0.54 | 0.82 | 0.33 | -19.64 | 50.00 | 212 | 2.00 | 50.00 | 47.36 | -2.89 |
| HL Trough2Peak | 23.04 | 50.25 | 6.29 | 0.63 | 0.95 | 0.36 | -17.55 | 70.00 | 30 | 7.00 | 24.65 | 93.48 | 43.23 |
| PredHL Pure Peak | 16.74 | 50.25 | 4.66 | 0.40 | 0.61 | 0.54 | -8.66 | 55.10 | 147 | 3.20 | 55.75 | 30.03 | -20.22 |
| PredHL Pure Trough2Peak | 2.17 | 50.25 | 0.63 | 0.13 | 0.18 | 0.08 | -8.12 | 63.33 | 30 | 2.70 | 9.51 | 22.83 | -27.42 |

## L=90, H=30 - 2022 stress period

| Strategy | TotalReturn(%) | B&H(%) | CAGR(%) | Sharpe | Sortino | Calmar | MaxDrawdown(%) | WinRate(%) | Trades | AvgHoldDays | TimeInMarketPct | ExposureAdjReturnPct | ExposureAdjExcessVsBH(%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Close Peak | 13.40 | -15.12 | 23.82 | 1.54 | 2.55 | 2.91 | -8.19 | 50.00 | 40 | 1.70 | 45.64 | 29.36 | 44.48 |
| Close Trough2Peak | -1.17 | -15.12 | -1.98 | -0.17 | -0.23 | -0.18 | -10.93 | 50.00 | 4 | 9.20 | 24.83 | -4.71 | 10.41 |
| HL Peak | 13.40 | -15.12 | 23.82 | 1.54 | 2.55 | 2.91 | -8.19 | 50.00 | 40 | 1.70 | 45.64 | 29.36 | 44.48 |
| HL Trough2Peak | -0.53 | -15.12 | -0.90 | -0.06 | -0.09 | -0.11 | -8.15 | 50.00 | 4 | 7.80 | 20.81 | -2.55 | 12.57 |
| PredHL Pure Peak | 1.12 | -15.12 | 1.92 | 0.19 | 0.28 | 0.22 | -8.66 | 42.31 | 26 | 3.10 | 53.69 | 2.09 | 17.21 |
| PredHL Pure Trough2Peak | 0.20 | -15.12 | 0.34 | 0.08 | 0.11 | 0.08 | -4.49 | 83.33 | 6 | 2.50 | 10.07 | 1.99 | 17.11 |

## L=90, H=30 - Market regime breakdown (full test period; trailing 60-day return, +/-5%, no lookahead)

| Strategy | Regime | Days | StrategyReturn(%) | B&H(%) | Excess(%) | StrategyMaxDD(%) | B&H_MaxDD(%) | StrategySharpe | B&H_Sharpe | TimeInMarket(%) |
|---|---|---|---|---|---|---|---|---|---|---|
| Close Peak | Bull | 320 | 8.68 | 0.70 | 7.98 | -7.49 | -11.28 | 0.87 | 0.11 | 40.31 |
| Close Peak | Sideways | 361 | 15.39 | 21.47 | -6.08 | -10.98 | -19.09 | 1.01 | 0.95 | 51.25 |
| Close Peak | Bear | 110 | 4.73 | 24.13 | -19.40 | -14.45 | -8.86 | 0.54 | 1.73 | 57.27 |
| Close Peak | Warmup | 61 | 7.08 | -1.03 | 8.11 | -8.19 | -15.62 | 1.81 | -0.04 | 63.93 |
| Close Trough2Peak | Bull | 320 | -7.95 | 0.70 | -8.65 | -12.96 | -11.28 | -1.21 | 0.11 | 17.50 |
| Close Trough2Peak | Sideways | 361 | 11.09 | 21.47 | -10.38 | -6.39 | -19.09 | 1.08 | 0.95 | 24.10 |
| Close Trough2Peak | Bear | 110 | 16.13 | 24.13 | -8.00 | -3.06 | -8.86 | 3.46 | 1.73 | 26.36 |
| Close Trough2Peak | Warmup | 61 | 0.14 | -1.03 | 1.17 | -8.69 | -15.62 | 0.11 | -0.04 | 50.82 |
| HL Peak | Bull | 320 | 7.02 | 0.70 | 6.33 | -6.18 | -11.28 | 0.75 | 0.11 | 44.38 |
| HL Peak | Sideways | 361 | 2.86 | 21.47 | -18.61 | -15.74 | -19.09 | 0.23 | 0.95 | 51.25 |
| HL Peak | Bear | 110 | 4.92 | 24.13 | -19.20 | -12.20 | -8.86 | 0.55 | 1.73 | 54.55 |
| HL Peak | Warmup | 61 | 7.08 | -1.03 | 8.11 | -8.19 | -15.62 | 1.81 | -0.04 | 63.93 |
| HL Trough2Peak | Bull | 320 | 5.60 | 0.70 | 4.90 | -3.24 | -11.28 | 0.85 | 0.11 | 17.81 |
| HL Trough2Peak | Sideways | 361 | 7.71 | 21.47 | -13.76 | -9.47 | -19.09 | 0.69 | 0.95 | 24.65 |
| HL Trough2Peak | Bear | 110 | 6.59 | 24.13 | -17.54 | -8.54 | -8.86 | 0.76 | 1.73 | 31.82 |
| HL Trough2Peak | Warmup | 61 | 1.49 | -1.03 | 2.52 | -7.69 | -15.62 | 0.54 | -0.04 | 47.54 |
| PredHL Pure Peak | Bull | 320 | -2.87 | 0.70 | -3.57 | -7.69 | -11.28 | -0.21 | 0.11 | 56.56 |
| PredHL Pure Peak | Sideways | 361 | -0.18 | 21.47 | -21.65 | -7.68 | -19.09 | 0.05 | 0.95 | 55.40 |
| PredHL Pure Peak | Bear | 110 | 15.84 | 24.13 | -8.28 | -8.56 | -8.86 | 1.47 | 1.73 | 54.55 |
| PredHL Pure Peak | Warmup | 61 | 3.95 | -1.03 | 4.98 | -4.24 | -15.62 | 1.01 | -0.04 | 55.74 |
| PredHL Pure Trough2Peak | Bull | 320 | -0.43 | 0.70 | -1.13 | -1.66 | -11.28 | -0.16 | 0.11 | 4.06 |
| PredHL Pure Trough2Peak | Sideways | 361 | 2.60 | 21.47 | -18.86 | -2.13 | -19.09 | 0.38 | 0.95 | 10.80 |
| PredHL Pure Trough2Peak | Bear | 110 | 0.23 | 24.13 | -23.90 | -5.85 | -8.86 | 0.10 | 1.73 | 15.45 |
| PredHL Pure Trough2Peak | Warmup | 61 | -0.21 | -1.03 | 0.82 | -4.49 | -15.62 | -0.02 | -0.04 | 19.67 |

## Notes / verification

- Zero NaNs in forecast metrics, summaries and regime tables; no crashes (eval exit code 0).
- MIN_HOLD_DAYS: all 12 G3 (PredHL Pure) calls received min_hold_days=3 (spy on reporting.backtest_plan_predhl_pure). G1/G2 (Close/HL Peak & Trough2Peak) are hard-coded to min_hold_days=1 inside reporting.run_all_strategies (project design, see print_assumptions).
- SLIPPAGE_BPS: all 72 equity_curve_from_trades calls received slippage_bps=0.5.
- Caveat: G3 can still exit before 3 days when the trade is cut by the H=30 horizon or the end of the evaluation window (earliest_exit = min(last_idx, entry+min_hold_days)): L10 stress Peak 1 trade (hold 1), L60 stress Peak 1 (hold 0), L90 full Trough2Peak 5 (hold 1-2), L90 stress Peak 1 (hold 0) and Trough2Peak 2 (hold 1-2).
- Caveat (before penalty): L=10 HL model autoregressive rollout drifted: predicted Close exceeded predicted High in 50.66% of bars. After adding the soft structural penalty (see below) the raw L=10 autoregressive logic-error rate is 0.00%.
- The Close-only (d_out=1) checkpoints are trained and loaded by artifacts.py but are not used by main.py's backtest; Close strategies use the HL model's Close channel. Close-only model Close MAE is listed for reference.

### Soft structural penalty (added 2026-12-17)
- src/train.py now adds the paper's penalty (Eaai261020.tex eq. constraint): L_total = L_reg + (lambda_HL/H) sum_h max(0, L_h - H_h) + (lambda_C/H) sum_h [max(0, L_h - C_h) + max(0, C_h - H_h)], with lambda_HL = lambda_C = --struct-weight (default 0.05, the paper's standard setting; 0 disables). Predictions are inverse-standardized per channel back to relative-change space before the ReLU terms. The regression loss in train.py is still MSE (the paper states Smooth L1, beta=0.1); unchanged here.
- Only the L=10 HL model was retrained (command: python -m src.train --ckpt-dir struct_penalty_work/ckpt_w0.05 --pairs 10:30 --models hl --struct-weight 0.05 --seed 42). L=60/90 HL, all Close models and scalers are unchanged (md5 verified); their forecast/backtest/regime numbers are identical to the previous report.
- Sanity check: retraining with --struct-weight 0 reproduces the previous L=10 HL checkpoint bit-for-bit.
- Previous L=10 HL checkpoint kept at struct_penalty_work/model_checkpoints_before_struct/; previous results at struct_penalty_work/results_revised_before_struct/.

## L=10, H=30 three-way comparison: MSE λ=0 vs MSE λ=0.05 vs SmoothL1(β=0.1) λ=0.05 (added 2026-12-17)

Paper loss (Eaai261020.tex eq. original-3-24/3-25): Smooth L1 with β=0.1, averaged over High/Low/Close and steps = nn.SmoothL1Loss(beta=0.1) (verified numerically). eq. constraint: L_total = L_SmoothL1 + penalty, λ_HL = λ_C = 0.05.

src/train.py changes: new --loss {smooth_l1,mse} (default smooth_l1) and --smooth-l1-beta (default 0.1); --struct-weight default stays 0.05. The same main loss is used for the HL and the Close-only model. Early stopping / best-checkpoint selection monitors the validation MAIN regression loss (Smooth L1 or MSE as selected), excluding the penalty, as before. Reproducing the MSE λ=0.05 run with the new code (--loss mse --struct-weight 0.05) gives a bit-identical checkpoint (md5 c38fa226...). Previous train.py saved at struct_penalty_work/train.py.before_smoothl1.

Training command: python -m src.train --ckpt-dir struct_penalty_work/ckpt_smoothl1_struct005 --pairs 10:30 --models hl --loss smooth_l1 --smooth-l1-beta 0.1 --struct-weight 0.05 --seed 42. Only the L=10 HL model was trained. The Close-only model is not used by any backtest strategy (Close strategies use the HL model's Close channel), so it was not retrained; it stays the MSE-trained checkpoint in all three runs. Nothing was pushed to GitHub. model_checkpoints_revised/ and the results_revised/ CSVs were NOT overwritten (the SmoothL1 run did not restore structural validity, see below); the MSE λ=0.05 state is backed up in struct_penalty_work/model_checkpoints_mse_struct005/ and struct_penalty_work/results_revised_mse_struct005/. SmoothL1 checkpoint dir: struct_penalty_work/eval_smoothl1/ (new L10 HL, all others copied); SmoothL1 eval outputs: struct_penalty_work/results_smoothl1_struct005/.

### Training

| run | best_epoch | best_val_main_loss | stopped_epoch | runtime_s |
|---|---|---|---|---|
| MSE λ=0 | 10 | 1.154797 (MSE) | 16 | 57.8 |
| MSE λ=0.05 | 5 | 1.105663 (MSE) | 11 | 41.9 |
| SmoothL1(β=0.1) λ=0.05 | 4 | 0.604714 (SmoothL1) | 10 | 35.7 |

Validation losses are in different units for MSE and SmoothL1 and are not comparable across loss types.

### Logic-error rate (raw autoregressive / teacher-forced, HL model)

| metric | MSE λ=0 | MSE λ=0.05 | SmoothL1 λ=0.05 |
|---|---|---|---|
| test AR raw overall | 50.6617% | 0.0000% | 32.1423% |
| test AR High<Low | 0.000% | 0.000% | 0.744% |
| test AR Close>High | 50.662% | 0.000% | 32.142% |
| test AR Close<Low | 0.000% | 0.000% | 0.000% |
| val AR | 46.667% | 0.000% | 35.975% |
| test TF | 7.851% | 1.602% | 2.185% |
| val TF | 8.627% | 8.111% | 4.011% |
| test after pipeline constraint | 0% | 0% | 0% |

Per-step test AR raw logic-error %, h=1..30:
- MSE λ=0: 0.8, 0.0, 0.0, 0.0, 0.1, 8.9, 23.2, 27.0, 18.5, 17.6, 26.2, 44.7, 75.2, 90.5, 77.6, 22.2, 12.6, 13.2, 16.4, 59.7, 92.9, 95.6, 98.0, 99.4, 99.8, 100.0, 100.0, 100.0, 100.0, 100.0
- MSE λ=0.05: 0.0 at every step
- SmoothL1 λ=0.05: 0.0, 0.1, 0.6, 1.2, 2.0, 2.7, 1.4, 0.8, 0.6, 0.0, 0.0, 0.0, 3.8, 12.9, 2.5, 0.0, 0.0, 0.0, 19.8, 69.0, 92.7, 95.1, 80.2, 58.2, 78.4, 97.0, 99.0, 97.7, 88.8, 59.8

### Price-space forecast error, test, raw (before constraint)

| metric | MSE λ=0 | MSE λ=0.05 | SmoothL1(β=0.1) λ=0.05 |
|---|---|---|---|
| High MAE h1..30 | 26.2384 | 15.9495 | 14.5219 |
| Low MAE h1..30 | 28.7189 | 17.6615 | 16.9611 |
| Close MAE h1..30 | 28.7814 | 17.3706 | 16.1056 |
| High MSE h1..30 | 1157.1032 | 418.6064 | 443.6598 |
| Low MSE h1..30 | 1392.1415 | 504.9839 | 614.4940 |
| Close MSE h1..30 | 1357.5404 | 485.2307 | 543.9551 |
| High MAE h1 | 3.0509 | 2.9547 | 2.7732 |
| Low MAE h1 | 2.9914 | 3.1045 | 2.9874 |
| Close MAE h1 | 4.7304 | 3.8916 | 3.8870 |
| High MSE h1 | 17.7953 | 17.1509 | 17.2217 |
| Low MSE h1 | 20.0609 | 18.9791 | 19.5528 |
| Close MSE h1 | 39.9845 | 30.2479 | 30.4034 |
| High MAE corrected h1..30 | 26.3959 | 14.5477 | 14.5930 |
| Low MAE corrected h1..30 | 15.1087 | 17.7408 | 15.0626 |
| TF test MSE (std) | 0.9745 | 0.9027 | 0.8998 |
| AR test MSE (std) | 0.9977 | 0.9171 | 1.0414 |

### Backtest - Full test (932 days)

| run | Strategy | B&H(%) | TotalReturn(%) | Sharpe | Sortino | Calmar | MaxDrawdown(%) | TimeInMarketPct | ExposureAdjReturnPct | Trades |
|---|---|---|---|---|---|---|---|---|---|---|
| MSE λ=0 | PredHL Pure Peak | 35.03 | 33.79 | 0.55 | 0.81 | 0.43 | -18.80 | 83.37 | 40.53 | 67 |
| MSE λ=0 | PredHL Pure Trough2Peak | 35.03 | 56.60 | 0.91 | 1.33 | 1.05 | -12.15 | 74.14 | 76.34 | 55 |
| MSE λ=0 | Close Trough2Peak | 35.03 | 29.30 | 0.48 | 0.69 | 0.24 | -29.41 | 90.13 | 32.51 | 30 |
| MSE λ=0 | HL Trough2Peak | 35.03 | 29.30 | 0.48 | 0.69 | 0.24 | -29.41 | 90.13 | 32.51 | 30 |
| MSE λ=0.05 | PredHL Pure Peak | 35.03 | 21.71 | 0.45 | 0.71 | 0.65 | -8.35 | 57.73 | 37.61 | 165 |
| MSE λ=0.05 | PredHL Pure Trough2Peak | 35.03 | -2.24 | -0.13 | -0.17 | -0.07 | -8.70 | 1.93 | -115.98 | 17 |
| MSE λ=0.05 | Close Trough2Peak | 35.03 | -4.66 | -0.18 | -0.22 | -0.08 | -15.46 | 7.19 | -64.82 | 13 |
| MSE λ=0.05 | HL Trough2Peak | 35.03 | -11.95 | -0.76 | -0.89 | -0.27 | -12.70 | 3.00 | -397.76 | 22 |
| SmoothL1(β=0.1) λ=0.05 | PredHL Pure Peak | 35.03 | 18.78 | 0.37 | 0.53 | 0.17 | -27.44 | 79.18 | 23.72 | 88 |
| SmoothL1(β=0.1) λ=0.05 | PredHL Pure Trough2Peak | 35.03 | 68.08 | 1.10 | 1.63 | 1.12 | -13.41 | 67.92 | 100.24 | 71 |
| SmoothL1(β=0.1) λ=0.05 | Close Trough2Peak | 35.03 | 29.30 | 0.48 | 0.69 | 0.24 | -29.41 | 90.13 | 32.51 | 30 |
| SmoothL1(β=0.1) λ=0.05 | HL Trough2Peak | 35.03 | 29.30 | 0.48 | 0.69 | 0.24 | -29.41 | 90.13 | 32.51 | 30 |

### Backtest - 2022 stress (2022-01-03..2022-10-12)

| run | Strategy | B&H(%) | TotalReturn(%) | Sharpe | Sortino | Calmar | MaxDrawdown(%) | TimeInMarketPct | ExposureAdjReturnPct | Trades |
|---|---|---|---|---|---|---|---|---|---|---|
| MSE λ=0 | PredHL Pure Peak | -25.36 | -9.99 | -0.55 | -0.74 | -0.98 | -12.99 | 75.51 | -13.23 | 19 |
| MSE λ=0 | PredHL Pure Trough2Peak | -25.36 | -1.08 | 0.02 | 0.03 | -0.12 | -11.26 | 65.31 | -1.65 | 12 |
| MSE λ=0 | Close Trough2Peak | -25.36 | -19.84 | -1.13 | -1.50 | -1.20 | -20.80 | 89.29 | -22.22 | 7 |
| MSE λ=0 | HL Trough2Peak | -25.36 | -19.84 | -1.13 | -1.50 | -1.20 | -20.80 | 89.29 | -22.22 | 7 |
| MSE λ=0.05 | PredHL Pure Peak | -25.36 | 1.49 | 0.20 | 0.29 | 0.34 | -5.65 | 53.57 | 2.78 | 33 |
| MSE λ=0.05 | PredHL Pure Trough2Peak | -25.36 | -4.35 | -1.11 | -1.33 | -0.87 | -6.41 | 6.12 | -71.05 | 4 |
| MSE λ=0.05 | Close Trough2Peak | -25.36 | 5.51 | 1.15 | 2.15 | 2.86 | -2.52 | 9.69 | 56.84 | 4 |
| MSE λ=0.05 | HL Trough2Peak | -25.36 | -0.47 | -0.08 | -0.14 | -0.18 | -3.28 | 5.10 | -9.21 | 8 |
| SmoothL1(β=0.1) λ=0.05 | PredHL Pure Peak | -25.36 | -17.09 | -1.06 | -1.39 | -1.26 | -17.15 | 72.45 | -23.59 | 23 |
| SmoothL1(β=0.1) λ=0.05 | PredHL Pure Trough2Peak | -25.36 | -3.05 | -0.12 | -0.16 | -0.30 | -13.08 | 60.20 | -5.07 | 16 |
| SmoothL1(β=0.1) λ=0.05 | Close Trough2Peak | -25.36 | -19.84 | -1.13 | -1.50 | -1.20 | -20.80 | 89.29 | -22.22 | 7 |
| SmoothL1(β=0.1) λ=0.05 | HL Trough2Peak | -25.36 | -19.84 | -1.13 | -1.50 | -1.20 | -20.80 | 89.29 | -22.22 | 7 |

### Why Trough2Peak enters (or does not) - mechanism diagnostics (test, 932 windows)

Trough2Peak rule (src/backtest.py): k_min = argmin of the predicted Low path (HL/PredHL) or predicted Close path (Close) over h=1..30, +1; k_entry = max(k_min, entry_lag+1=2); planned exit = argmax of predicted High (or Close) after entry. If the trough is at h=30, k_entry = k_exit = 30, the trade has zero length and is skipped (G1/G2 cannot extend past last_idx = origin+30). Backtest uses pipeline-corrected paths: H_corr = max(H, O, C), L_corr = min(L, O, C).

| statistic | MSE l=0 | MSE l=0.05 | SmoothL1 l=0.05 |
|---|---|---|---|
| mean predicted Close change at h=30 vs origin close (%) | 11.5152 | -2.5752 | 6.1117 |
| actual Close change at h=30 (%) | 1.2105 | 1.2105 | 1.2105 |
| windows with predicted Close(h=30) > origin close (%) | 100.0000 | 0.1073 | 100.0000 |
| raw predicted (High-Low)/Close, mean (%) | 0.6846 | 1.5713 | 0.4174 |
| pipeline-corrected predicted range/Close, mean (%) | 6.1192 | 2.3904 | 3.1711 |
| actual (High-Low)/Close, mean (%) | 1.2767 | 1.2767 | 1.2767 |
| HL T2P: mean argmin step of corrected predicted Low | 1.0000 | 27.4614 | 1.0000 |
| HL T2P: trough at h=1 (%) | 100.0000 | 0.5365 | 100.0000 |
| HL T2P: trough at h=30 -> entry=exit=h30 -> skipped (%) | 0.0000 | 69.0987 | 0.0000 |
| Close T2P: trough at h=1 (%) | 100.0000 | 0.0000 | 100.0000 |
| Close T2P: trough at h=30 -> skipped (%) | 0.0000 | 80.7940 | 0.0000 |
| corrected Low path monotone increasing (%) | 99.8927 | 0.5365 | 100.0000 |
| PredHL T2P: origins passing boundary checks (%) | 60.0858 | 16.2017 | 65.8798 |
| PredHL T2P: skipped, pred max High <= entry (%) | 0.0000 | 63.1974 | 0.1073 |
| PredHL T2P: skipped, pred min Low >= entry (%) | 39.9142 | 20.6009 | 34.0129 |

Findings:
- MSE λ=0 and SmoothL1 λ=0.05: the autoregressive Close path drifts upward (+11.52% and +6.11% at h=30 vs actual +1.21%), and the corrected Low path is monotone increasing in 99.89% / 100% of windows, so the predicted trough is at h=1 in 100% of windows. Trough2Peak therefore enters at day 2 and plans to exit at h=30; HL/Close Trough2Peak make 30 consecutive 28-day trades (TimeInMarket 90.13%). The Trough2Peak profit in these runs is essentially buy-and-hold-like exposure driven by the upward drift, not trough timing.
- MSE λ=0.05: the drift reverses to -2.58% at h=30 (predicted Close(h=30) above origin in only 0.11% of windows). The corrected Low path falls, the trough is at h=30 in 69.10% of windows (Close path: 80.79%), so entry and exit coincide and the signal is skipped; in the rest the trough is late. Additionally, for PredHL Pure T2P the boundary check pred max High <= entry fails for 63.20% of origins (only 16.20% pass). Result: TimeInMarket 1.93% (PredHL), 3.00% (HL), 7.19% (Close).
- SmoothL1 λ=0.05 restores the upward drift (+6.11%), so Trough2Peak behaves like MSE λ=0 again: PredHL Pure Trough2Peak +68.08%, TimeInMarket 67.92%, 71 trades. But its raw logic-error rate is 32.14%: with Smooth L1 the raw High channel drifts down and the Low channel up in standardized space at long horizons (h=30 means over windows: High -0.59, Low +0.69, Close +0.09; true about -0.04 / +0.05 / +0.02), and Close exceeds High mostly from h=19 onward. λ=0.05 is evidently too weak relative to Smooth L1 here.
- Conclusion: under the paper loss with λ=0.05, L=10 does NOT reach ~0% logic error. The penalty weight would need re-tuning for Smooth L1 before this can replace the MSE λ=0.05 checkpoint. Not done here (out of scope of this step).

## SmoothL1(β=0.1) structural-penalty sweep, L=10, H=30, seed=42 (added 2026-12-17)

Command per weight: python -m src.train --ckpt-dir struct_penalty_work/sweep_smoothl1/w_<val>/ckpt --pairs 10:30 --models hl --loss smooth_l1 --smooth-l1-beta 0.1 --struct-weight <val> --seed 42; evaluation with results_revised/eval_revised.py redirected to struct_penalty_work/sweep_smoothl1/w_<val>/results/. Only the L=10 HL model was trained; other checkpoints/scalers copied from model_checkpoints_revised/. model_checkpoints_revised/ unchanged (md5 verified); nothing pushed to GitHub.

Adaptive check: not triggered. w=0.2 has 0% logic error but PredHL Pure Trough2Peak TimeInMarket 57.83% (not < 10%), so w=0.1/0.15 not run. w=1.0 has 0.00% test AR logic error (not > 2%), so w=2.0/5.0 not run.

### Training

| metric | MSE l=0.05 | SmoothL1 l=0.05 | SmoothL1 l=0.2 | SmoothL1 l=0.5 | SmoothL1 l=1.0 |
|---|---|---|---|---|---|
| best_epoch | 5 | 4 | 8 | 4 | 8 |
| best_val | 1.105663 | 0.604714 | 0.603673 | 0.603861 | 0.604932 |
| stopped_epoch | 11 | 10 | 14 | 10 | 14 |
| runtime_s | 41.9 | 35.7 | 50.8 | 38.9 | 50.9 |

best_val = validation main regression loss (MSE for the MSE run, SmoothL1 for SmoothL1 runs; not comparable across loss types).

### Logic-error rate (raw, %)

| metric | MSE l=0.05 | SmoothL1 l=0.05 | SmoothL1 l=0.2 | SmoothL1 l=0.5 | SmoothL1 l=1.0 |
|---|---|---|---|---|---|
| test AR overall | 0.0000 | 32.1423 | 0.0000 | 8.6016 | 0.0000 |
| test AR H<L | 0.0000 | 0.7439 | 0.0000 | 0.0000 | 0.0000 |
| test AR C>H | 0.0000 | 32.1423 | 0.0000 | 8.6016 | 0.0000 |
| test AR C<L | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| val AR overall | 0.0000 | 35.9749 | 0.0000 | 10.9032 | 0.0000 |
| val AR H<L | 0.0000 | 1.3262 | 0.0000 | 0.0000 | 0.0000 |
| val AR C>H | 0.0000 | 35.9749 | 0.0000 | 10.9032 | 0.0000 |
| val AR C<L | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| test TF | 1.6023 | 2.1853 | 0.3183 | 0.2289 | 0.5150 |
| val TF | 8.1111 | 4.0108 | 0.4659 | 0.4086 | 0.2652 |

Per-step test AR logic-error % (h=1..30):

- MSE l=0.05: 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
- SmoothL1 l=0.05: 0.0, 0.1, 0.6, 1.2, 2.0, 2.7, 1.4, 0.8, 0.6, 0.0, 0.0, 0.0, 3.8, 12.9, 2.5, 0.0, 0.0, 0.0, 19.8, 69.0, 92.7, 95.1, 80.2, 58.2, 78.4, 97.0, 99.0, 97.7, 88.8, 59.8
- SmoothL1 l=0.2: 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
- SmoothL1 l=0.5: 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.4, 35.2, 53.1, 17.9, 0.0, 0.0, 6.4, 42.9, 52.4, 45.4, 4.3
- SmoothL1 l=1.0: 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

### Test price MAE (raw), drift and range width

| metric | MSE l=0.05 | SmoothL1 l=0.05 | SmoothL1 l=0.2 | SmoothL1 l=0.5 | SmoothL1 l=1.0 |
|---|---|---|---|---|---|
| High MAE h1..30 | 15.9495 | 14.5219 | 13.2473 | 14.3189 | 13.4027 |
| Low MAE h1..30 | 17.6615 | 16.9611 | 14.8690 | 16.4139 | 14.9504 |
| Close MAE h1..30 | 17.3706 | 16.1056 | 14.2376 | 15.6805 | 14.3616 |
| High MAE h1 | 2.9547 | 2.7732 | 2.7599 | 2.7588 | 2.8020 |
| Low MAE h1 | 3.1045 | 2.9874 | 3.0357 | 2.9995 | 3.0587 |
| Close MAE h1 | 3.8916 | 3.8870 | 3.8769 | 3.8935 | 3.8927 |
| pred Close drift h=30 (%) | -2.5752 | 6.1117 | 3.1224 | 5.7168 | 3.1168 |
| actual Close drift h=30 (%) | 1.2105 | 1.2105 | 1.2105 | 1.2105 | 1.2105 |
| raw predicted (H-L)/C (%) | 1.5713 | 0.4174 | 0.5064 | 0.5374 | 0.7011 |
| actual (H-L)/C (%) | 1.2767 | 1.2767 | 1.2767 | 1.2767 | 1.2767 |

### Full test (932 days, B&H +35.03%) - PredHL Pure Peak

| metric | MSE l=0.05 | SmoothL1 l=0.05 | SmoothL1 l=0.2 | SmoothL1 l=0.5 | SmoothL1 l=1.0 |
|---|---|---|---|---|---|
| TotalReturn(%) | 21.71 | 18.78 | 49.31 | 19.40 | 52.21 |
| Sharpe | 0.45 | 0.37 | 0.79 | 0.38 | 0.81 |
| Calmar | 0.65 | 0.17 | 0.74 | 0.17 | 0.68 |
| MaxDrawdown(%) | -8.35 | -27.44 | -15.47 | -28.14 | -17.59 |
| TimeInMarketPct | 57.73 | 79.18 | 69.64 | 79.83 | 71.03 |
| ExposureAdjReturnPct | 37.61 | 23.72 | 70.81 | 24.30 | 73.50 |
| Trades | 165 | 88 | 118 | 84 | 113 |

### Full test (932 days, B&H +35.03%) - PredHL Pure Trough2Peak

| metric | MSE l=0.05 | SmoothL1 l=0.05 | SmoothL1 l=0.2 | SmoothL1 l=0.5 | SmoothL1 l=1.0 |
|---|---|---|---|---|---|
| TotalReturn(%) | -2.24 | 68.08 | 37.39 | 65.04 | 40.69 |
| Sharpe | -0.13 | 1.10 | 0.74 | 1.08 | 0.78 |
| Calmar | -0.07 | 1.12 | 0.53 | 1.24 | 0.60 |
| MaxDrawdown(%) | -8.70 | -13.41 | -16.90 | -11.63 | -15.96 |
| TimeInMarketPct | 1.93 | 67.92 | 57.83 | 66.09 | 58.37 |
| ExposureAdjReturnPct | -115.98 | 100.24 | 64.65 | 98.40 | 69.71 |
| Trades | 17 | 71 | 103 | 80 | 100 |

### 2022 stress (B&H -25.36%) - PredHL Pure Peak

| metric | MSE l=0.05 | SmoothL1 l=0.05 | SmoothL1 l=0.2 | SmoothL1 l=0.5 | SmoothL1 l=1.0 |
|---|---|---|---|---|---|
| TotalReturn(%) | 1.49 | -17.09 | -11.08 | -17.77 | -14.96 |
| Sharpe | 0.20 | -1.06 | -0.71 | -1.19 | -1.01 |
| Calmar | 0.34 | -1.26 | -1.19 | -1.26 | -1.26 |
| MaxDrawdown(%) | -5.65 | -17.15 | -11.82 | -17.77 | -15.04 |
| TimeInMarketPct | 53.57 | 72.45 | 62.76 | 70.41 | 64.29 |
| ExposureAdjReturnPct | 2.78 | -23.59 | -17.66 | -25.24 | -23.27 |
| Trades | 33 | 23 | 27 | 23 | 26 |

### 2022 stress (B&H -25.36%) - PredHL Pure Trough2Peak

| metric | MSE l=0.05 | SmoothL1 l=0.05 | SmoothL1 l=0.2 | SmoothL1 l=0.5 | SmoothL1 l=1.0 |
|---|---|---|---|---|---|
| TotalReturn(%) | -4.35 | -3.05 | -4.09 | -2.55 | -6.23 |
| Sharpe | -1.11 | -0.12 | -0.22 | -0.10 | -0.36 |
| Calmar | -0.87 | -0.30 | -0.31 | -0.29 | -0.50 |
| MaxDrawdown(%) | -6.41 | -13.08 | -16.90 | -11.28 | -15.96 |
| TimeInMarketPct | 6.12 | 60.20 | 54.59 | 56.63 | 55.10 |
| ExposureAdjReturnPct | -71.05 | -5.07 | -7.49 | -4.50 | -11.31 |
| Trades | 4 | 16 | 19 | 17 | 19 |

### Findings

- Under SmoothL1(β=0.1) the logic-error rate is not monotone in λ: λ=0.05 -> 32.14%, λ=0.2 -> 0.00%, λ=0.5 -> 8.60%, λ=1.0 -> 0.00% (test AR). λ=0.5 also fails on validation (10.90%). Its best checkpoint is epoch 4, like λ=0.05 (epoch 4), whereas λ=0.2 and λ=1.0 selected epoch 8; single seed, so this may be seed/epoch-selection sensitivity.
- λ=0.2 and λ=1.0 are sweet spots: 0% raw logic error on test and val AR, and PredHL Pure Trough2Peak stays active (full test TimeInMarket 57.83% / 58.37%, return +37.39% / +40.69%). PredHL Pure Peak full test +49.31% / +52.21% (B&H +35.03%). Both beat MSE λ=0.05 on price MAE (e.g. Close 14.24 / 14.36 vs 17.37) but not on 2022 stress (T2P -4.09% / -6.23%, Peak -11.08% / -14.96% vs MSE λ=0.05 T2P -4.35%, Peak +1.49%).
- Predicted h=30 Close drift stays positive for all SmoothL1 weights (+3.12% at λ=0.2 and λ=1.0), unlike MSE λ=0.05 (-2.58%), which is why Trough2Peak does not collapse. Raw (H-L)/C width is 0.51% / 0.70% vs actual 1.28%.
- Caveat: single seed (42); recommend checking λ=0.2 and λ=1.0 on other seeds before adopting.

## SmoothL1(β=0.1) + λ=0.2: full L=10/60/90, H=30, seed=42 (added 2026-12-17)

Checkpoints in struct_penalty_work/smoothl1_w0.2_full/ckpt/: L10 HL reused from sweep_smoothl1/w_0.2; L60 and L90 HL newly trained (python -m src.train --ckpt-dir struct_penalty_work/smoothl1_w0.2_full/train/L<L> --pairs <L>:30 --models hl --loss smooth_l1 --smooth-l1-beta 0.1 --struct-weight 0.2 --seed 42); Close models and scalers copied from model_checkpoints_revised/. Evaluation outputs: struct_penalty_work/smoothl1_w0.2_full/results/. model_checkpoints_revised/ unchanged (md5 verified); nothing pushed to GitHub.
Baseline: L=10 MSE is the MSE + λ=0.05 checkpoint (current model_checkpoints_revised L10 HL). L=60/90 MSE baselines are the original MSE checkpoints in model_checkpoints_revised (trained without the structural penalty, i.e. λ=0; results_revised). Note: test windows differ by L (L10 932, L60 882, L90 852), so compare within each L.

### Training

| metric | SL1+0.2 L10 | SL1+0.2 L60 | SL1+0.2 L90 | MSE+0.05 L10 | MSE L60 | MSE L90 |
|---|---|---|---|---|---|---|
| best epoch | 8 | 10 | 6 | 5 | nan | nan |
| best val loss | 0.603673 | 0.602058 | 0.611461 | 1.105663 | nan | nan |
| stopped epoch | 14 | 16 | 12 | 11 | nan | nan |
| runtime_s | 50.8 | 172.1 | 209.0 | 41.9 | nan | nan |

MSE L60/L90 training (from results_revised/training_summary.csv, val MSE): L60 best epoch 6, val 1.141305, 12 epochs, 130 s; L90 best epoch 6, val 1.194079, 12 epochs, 212 s. Val losses not comparable across loss types.

### Raw logic-error rate (%)

| metric | SL1+0.2 L10 | SL1+0.2 L60 | SL1+0.2 L90 | MSE+0.05 L10 | MSE L60 | MSE L90 |
|---|---|---|---|---|---|---|
| test AR overall | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| test AR H<L | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| test AR C>H | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| test AR C<L | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| val AR overall | 0.0000 | 0.0000 | 0.7608 | 0.0000 | 0.0000 | 0.0000 |
| val AR H<L | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| val AR C>H | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| val AR C<L | 0.0000 | 0.0000 | 0.7608 | 0.0000 | 0.0000 | 0.0000 |
| test TF | 0.3183 | 0.1738 | 1.2089 | 1.6023 | 0.0605 | 0.2621 |
| val TF | 0.4659 | 0.3598 | 1.9725 | 8.1111 | 0.0455 | 0.0863 |

### Test price MAE (raw), h=30 predicted Close drift, raw range width

| metric | SL1+0.2 L10 | SL1+0.2 L60 | SL1+0.2 L90 | MSE+0.05 L10 | MSE L60 | MSE L90 |
|---|---|---|---|---|---|---|
| High MAE h1..30 | 13.2473 | 13.2290 | 13.1785 | 15.9495 | 16.5007 | 14.7422 |
| Low MAE h1..30 | 14.8690 | 14.5341 | 14.3796 | 17.6615 | 17.5624 | 15.9082 |
| Close MAE h1..30 | 14.2376 | 14.0985 | 13.9584 | 17.3706 | 17.2172 | 15.5826 |
| High MAE h1 | 2.7599 | 2.8340 | 2.8123 | 2.9547 | 3.4356 | 2.7933 |
| Low MAE h1 | 3.0357 | 3.0003 | 3.0392 | 3.1045 | 3.1148 | 3.0725 |
| Close MAE h1 | 3.8769 | 3.8639 | 3.8914 | 3.8916 | 4.2657 | 3.7820 |
| pred Close drift h=30 (%) | 3.1224 | 3.1472 | 1.8912 | -2.5752 | 5.1998 | -0.7096 |
| actual Close drift h=30 (%) | 1.2105 | 1.4744 | 1.4835 | 1.2105 | 1.4744 | 1.4835 |
| raw predicted (H-L)/C (%) | 0.5064 | 0.7304 | 0.6035 | 1.5713 | 0.9761 | 1.2203 |

### Full test - PredHL Pure Peak

| metric | SL1+0.2 L10 | SL1+0.2 L60 | SL1+0.2 L90 | MSE+0.05 L10 | MSE L60 | MSE L90 |
|---|---|---|---|---|---|---|
| TotalReturn(%) | 49.31 | 62.42 | 24.58 | 21.71 | 33.85 | 16.74 |
| B&H(%) | 35.03 | 46.36 | 50.25 | 35.03 | 46.36 | 50.25 |
| Sharpe | 0.79 | 1.00 | 0.52 | 0.45 | 0.59 | 0.40 |
| Calmar | 0.74 | 1.31 | 0.44 | 0.65 | 0.47 | 0.54 |
| MaxDrawdown(%) | -15.47 | -11.25 | -15.14 | -8.35 | -18.34 | -8.66 |
| TimeInMarketPct | 69.64 | 69.95 | 63.50 | 57.73 | 79.48 | 55.75 |
| ExposureAdjReturnPct | 70.81 | 89.23 | 38.71 | 37.61 | 42.59 | 30.03 |
| Trades | 118 | 115 | 129 | 165 | 77 | 147 |

### Full test - PredHL Pure Trough2Peak

| metric | SL1+0.2 L10 | SL1+0.2 L60 | SL1+0.2 L90 | MSE+0.05 L10 | MSE L60 | MSE L90 |
|---|---|---|---|---|---|---|
| TotalReturn(%) | 37.39 | 21.17 | 43.51 | -2.24 | 40.52 | 2.17 |
| B&H(%) | 35.03 | 46.36 | 50.25 | 35.03 | 46.36 | 50.25 |
| Sharpe | 0.74 | 0.50 | 0.97 | -0.13 | 0.73 | 0.13 |
| Calmar | 0.53 | 0.38 | 1.25 | -0.07 | 0.59 | 0.08 |
| MaxDrawdown(%) | -16.90 | -14.71 | -8.94 | -8.70 | -17.21 | -8.12 |
| TimeInMarketPct | 57.83 | 59.18 | 49.30 | 1.93 | 66.44 | 9.51 |
| ExposureAdjReturnPct | 64.65 | 35.77 | 88.26 | -115.98 | 60.99 | 22.83 |
| Trades | 103 | 94 | 102 | 17 | 75 | 30 |

### Full test - Close Peak

| metric | SL1+0.2 L10 | SL1+0.2 L60 | SL1+0.2 L90 | MSE+0.05 L10 | MSE L60 | MSE L90 |
|---|---|---|---|---|---|---|
| TotalReturn(%) | 25.12 | 58.17 | 70.38 | 25.56 | 50.21 | 40.63 |
| B&H(%) | 35.03 | 46.36 | 50.25 | 35.03 | 46.36 | 50.25 |
| Sharpe | 0.43 | 0.81 | 0.97 | 0.53 | 0.74 | 0.83 |
| Calmar | 0.22 | 0.77 | 0.86 | 0.41 | 0.49 | 0.61 |
| MaxDrawdown(%) | -28.29 | -18.19 | -19.65 | -15.35 | -25.03 | -17.42 |
| TimeInMarketPct | 93.35 | 93.42 | 92.72 | 39.91 | 93.42 | 48.83 |
| ExposureAdjReturnPct | 26.91 | 62.26 | 75.90 | 64.04 | 53.74 | 83.21 |
| Trades | 30 | 29 | 31 | 280 | 29 | 217 |

### Full test - Close Trough2Peak

| metric | SL1+0.2 L10 | SL1+0.2 L60 | SL1+0.2 L90 | MSE+0.05 L10 | MSE L60 | MSE L90 |
|---|---|---|---|---|---|---|
| TotalReturn(%) | 29.30 | 32.03 | 74.31 | -4.66 | 46.07 | 18.91 |
| B&H(%) | 35.03 | 46.36 | 50.25 | 35.03 | 46.36 | 50.25 |
| Sharpe | 0.48 | 0.56 | 1.03 | -0.18 | 0.70 | 0.71 |
| Calmar | 0.24 | 0.40 | 0.91 | -0.08 | 0.53 | 0.28 |
| MaxDrawdown(%) | -29.41 | -20.70 | -19.43 | -15.46 | -21.29 | -18.38 |
| TimeInMarketPct | 90.13 | 90.14 | 89.08 | 7.19 | 90.14 | 23.83 |
| ExposureAdjReturnPct | 32.51 | 35.54 | 83.42 | -64.82 | 51.11 | 79.37 |
| Trades | 30 | 29 | 31 | 13 | 29 | 26 |

### Full test - HL Peak

| metric | SL1+0.2 L10 | SL1+0.2 L60 | SL1+0.2 L90 | MSE+0.05 L10 | MSE L60 | MSE L90 |
|---|---|---|---|---|---|---|
| TotalReturn(%) | 25.12 | 50.21 | 24.36 | 22.81 | 33.10 | 23.68 |
| B&H(%) | 35.03 | 46.36 | 50.25 | 35.03 | 46.36 | 50.25 |
| Sharpe | 0.43 | 0.74 | 0.46 | 0.44 | 0.54 | 0.54 |
| Calmar | 0.22 | 0.49 | 0.26 | 0.25 | 0.34 | 0.33 |
| MaxDrawdown(%) | -28.29 | -25.03 | -25.52 | -22.55 | -25.03 | -19.64 |
| TimeInMarketPct | 93.35 | 93.42 | 92.25 | 59.87 | 93.42 | 50.00 |
| ExposureAdjReturnPct | 26.91 | 53.74 | 26.41 | 38.10 | 35.43 | 47.36 |
| Trades | 30 | 29 | 33 | 187 | 29 | 212 |

### Full test - HL Trough2Peak

| metric | SL1+0.2 L10 | SL1+0.2 L60 | SL1+0.2 L90 | MSE+0.05 L10 | MSE L60 | MSE L90 |
|---|---|---|---|---|---|---|
| TotalReturn(%) | 29.30 | 46.07 | 54.12 | -11.95 | 42.43 | 23.04 |
| B&H(%) | 35.03 | 46.36 | 50.25 | 35.03 | 46.36 | 50.25 |
| Sharpe | 0.48 | 0.70 | 0.88 | -0.76 | 0.66 | 0.63 |
| Calmar | 0.24 | 0.53 | 0.82 | -0.27 | 0.50 | 0.36 |
| MaxDrawdown(%) | -29.41 | -21.29 | -16.58 | -12.70 | -21.29 | -17.55 |
| TimeInMarketPct | 90.13 | 90.14 | 88.03 | 3.00 | 90.14 | 24.65 |
| ExposureAdjReturnPct | 32.51 | 51.11 | 61.48 | -397.76 | 47.07 | 93.48 |
| Trades | 30 | 29 | 34 | 22 | 29 | 30 |

### 2022 stress - PredHL Pure Peak

| metric | SL1+0.2 L10 | SL1+0.2 L60 | SL1+0.2 L90 | MSE+0.05 L10 | MSE L60 | MSE L90 |
|---|---|---|---|---|---|---|
| TotalReturn(%) | -11.08 | -3.83 | -6.47 | 1.49 | -13.23 | 1.12 |
| B&H(%) | -25.36 | -17.32 | -15.12 | -25.36 | -17.32 | -15.12 |
| Sharpe | -0.71 | -0.19 | -0.46 | 0.20 | -0.86 | 0.19 |
| Calmar | -1.19 | -0.48 | -0.77 | 0.34 | -1.12 | 0.22 |
| MaxDrawdown(%) | -11.82 | -11.26 | -14.03 | -5.65 | -16.24 | -8.66 |
| TimeInMarketPct | 62.76 | 59.22 | 55.03 | 53.57 | 73.74 | 53.69 |
| ExposureAdjReturnPct | -17.66 | -6.47 | -11.76 | 2.78 | -17.94 | 2.09 |
| Trades | 27 | 31 | 28 | 33 | 20 | 26 |

### 2022 stress - PredHL Pure Trough2Peak

| metric | SL1+0.2 L10 | SL1+0.2 L60 | SL1+0.2 L90 | MSE+0.05 L10 | MSE L60 | MSE L90 |
|---|---|---|---|---|---|---|
| TotalReturn(%) | -4.09 | -6.67 | 2.44 | -4.35 | -4.80 | 0.20 |
| B&H(%) | -25.36 | -17.32 | -15.12 | -25.36 | -17.32 | -15.12 |
| Sharpe | -0.22 | -0.51 | 0.33 | -1.11 | -0.27 | 0.08 |
| Calmar | -0.31 | -0.63 | 0.47 | -0.87 | -0.59 | 0.08 |
| MaxDrawdown(%) | -16.90 | -14.71 | -8.94 | -6.41 | -11.42 | -4.49 |
| TimeInMarketPct | 54.59 | 50.28 | 38.93 | 6.12 | 60.34 | 10.07 |
| ExposureAdjReturnPct | -7.49 | -13.27 | 6.27 | -71.05 | -7.96 | 1.99 |
| Trades | 19 | 20 | 18 | 4 | 15 | 6 |

### 2022 stress - Close Peak

| metric | SL1+0.2 L10 | SL1+0.2 L60 | SL1+0.2 L90 | MSE+0.05 L10 | MSE L60 | MSE L90 |
|---|---|---|---|---|---|---|
| TotalReturn(%) | -20.83 | -14.18 | -2.35 | -2.36 | -22.39 | 13.40 |
| B&H(%) | -25.36 | -17.32 | -15.12 | -25.36 | -17.32 | -15.12 |
| Sharpe | -1.18 | -0.79 | -0.06 | -0.10 | -1.42 | 1.54 |
| Calmar | -1.18 | -1.07 | -0.22 | -0.26 | -1.20 | 2.91 |
| MaxDrawdown(%) | -22.21 | -18.19 | -18.16 | -11.67 | -25.04 | -8.19 |
| TimeInMarketPct | 92.86 | 93.30 | 90.60 | 45.92 | 93.30 | 45.64 |
| ExposureAdjReturnPct | -22.43 | -15.20 | -2.59 | -5.14 | -24.00 | 29.36 |
| Trades | 7 | 6 | 7 | 52 | 6 | 40 |

### 2022 stress - Close Trough2Peak

| metric | SL1+0.2 L10 | SL1+0.2 L60 | SL1+0.2 L90 | MSE+0.05 L10 | MSE L60 | MSE L90 |
|---|---|---|---|---|---|---|
| TotalReturn(%) | -19.84 | -19.03 | 0.65 | 5.51 | -19.96 | -1.17 |
| B&H(%) | -25.36 | -17.32 | -15.12 | -25.36 | -17.32 | -15.12 |
| Sharpe | -1.13 | -1.21 | 0.16 | 1.15 | -1.32 | -0.17 |
| Calmar | -1.20 | -1.27 | 0.06 | 2.86 | -1.27 | -0.18 |
| MaxDrawdown(%) | -20.80 | -20.38 | -17.27 | -2.52 | -21.29 | -10.93 |
| TimeInMarketPct | 89.29 | 89.94 | 85.91 | 9.69 | 89.94 | 24.83 |
| ExposureAdjReturnPct | -22.22 | -21.16 | 0.76 | 56.84 | -22.19 | -4.71 |
| Trades | 7 | 6 | 7 | 4 | 6 | 4 |

### 2022 stress - HL Peak

| metric | SL1+0.2 L10 | SL1+0.2 L60 | SL1+0.2 L90 | MSE+0.05 L10 | MSE L60 | MSE L90 |
|---|---|---|---|---|---|---|
| TotalReturn(%) | -20.83 | -22.39 | -15.40 | -11.56 | -22.39 | 13.40 |
| B&H(%) | -25.36 | -17.32 | -15.12 | -25.36 | -17.32 | -15.12 |
| Sharpe | -1.18 | -1.42 | -1.06 | -0.79 | -1.42 | 1.54 |
| Calmar | -1.18 | -1.20 | -1.05 | -0.93 | -1.20 | 2.91 |
| MaxDrawdown(%) | -22.21 | -25.04 | -23.56 | -15.78 | -25.04 | -8.19 |
| TimeInMarketPct | 92.86 | 93.30 | 90.60 | 59.69 | 93.30 | 45.64 |
| ExposureAdjReturnPct | -22.43 | -24.00 | -17.00 | -19.37 | -24.00 | 29.36 |
| Trades | 7 | 6 | 7 | 39 | 6 | 40 |

### 2022 stress - HL Trough2Peak

| metric | SL1+0.2 L10 | SL1+0.2 L60 | SL1+0.2 L90 | MSE+0.05 L10 | MSE L60 | MSE L90 |
|---|---|---|---|---|---|---|
| TotalReturn(%) | -19.84 | -19.96 | -1.63 | -0.47 | -19.96 | -0.53 |
| B&H(%) | -25.36 | -17.32 | -15.12 | -25.36 | -17.32 | -15.12 |
| Sharpe | -1.13 | -1.32 | -0.01 | -0.08 | -1.32 | -0.06 |
| Calmar | -1.20 | -1.27 | -0.20 | -0.18 | -1.27 | -0.11 |
| MaxDrawdown(%) | -20.80 | -21.29 | -13.68 | -3.28 | -21.29 | -8.15 |
| TimeInMarketPct | 89.29 | 89.94 | 85.91 | 5.10 | 89.94 | 20.81 |
| ExposureAdjReturnPct | -22.22 | -22.19 | -1.90 | -9.21 | -22.19 | -2.55 |
| Trades | 7 | 6 | 7 | 8 | 6 | 4 |

### Market-regime breakdown (SmoothL1 + λ=0.2, all strategies)

L=10, full_test:

| Strategy | Regime | Days | StrategyReturn(%) | B&H(%) | Excess(%) | StrategyMaxDD(%) | B&H_MaxDD(%) | StrategySharpe | B&H_Sharpe | TimeInMarket(%) |
|---|---|---|---|---|---|---|---|---|---|---|
| Close Peak | Bull | 320 | 4.40 | 0.70 | 3.70 | -9.99 | -11.28 | 0.34 | 0.11 | 92.81 |
| Close Peak | Sideways | 394 | -3.72 | -0.07 | -3.65 | -31.10 | -29.96 | -0.07 | 0.08 | 93.91 |
| Close Peak | Bear | 157 | 29.34 | 39.60 | -10.26 | -10.32 | -8.86 | 1.57 | 1.92 | 92.99 |
| Close Peak | Warmup | 61 | -3.76 | -3.87 | 0.11 | -9.73 | -9.73 | -0.80 | -0.82 | 93.44 |
| Close Trough2Peak | Bull | 320 | 9.04 | 0.70 | 8.34 | -9.30 | -11.28 | 0.63 | 0.11 | 90.00 |
| Close Trough2Peak | Sideways | 394 | -0.90 | -0.07 | -0.83 | -29.63 | -29.96 | 0.04 | 0.08 | 90.61 |
| Close Trough2Peak | Bear | 157 | 24.75 | 39.60 | -14.84 | -12.13 | -8.86 | 1.37 | 1.92 | 89.17 |
| Close Trough2Peak | Warmup | 61 | -4.08 | -3.87 | -0.21 | -9.73 | -9.73 | -0.88 | -0.82 | 90.16 |
| HL Peak | Bull | 320 | 4.40 | 0.70 | 3.70 | -9.99 | -11.28 | 0.34 | 0.11 | 92.81 |
| HL Peak | Sideways | 394 | -3.72 | -0.07 | -3.65 | -31.10 | -29.96 | -0.07 | 0.08 | 93.91 |
| HL Peak | Bear | 157 | 29.34 | 39.60 | -10.26 | -10.32 | -8.86 | 1.57 | 1.92 | 92.99 |
| HL Peak | Warmup | 61 | -3.76 | -3.87 | 0.11 | -9.73 | -9.73 | -0.80 | -0.82 | 93.44 |
| HL Trough2Peak | Bull | 320 | 9.04 | 0.70 | 8.34 | -9.30 | -11.28 | 0.63 | 0.11 | 90.00 |
| HL Trough2Peak | Sideways | 394 | -0.90 | -0.07 | -0.83 | -29.63 | -29.96 | 0.04 | 0.08 | 90.61 |
| HL Trough2Peak | Bear | 157 | 24.75 | 39.60 | -14.84 | -12.13 | -8.86 | 1.37 | 1.92 | 89.17 |
| HL Trough2Peak | Warmup | 61 | -4.08 | -3.87 | -0.21 | -9.73 | -9.73 | -0.88 | -0.82 | 90.16 |
| PredHL Pure Peak | Bull | 320 | 6.07 | 0.70 | 5.37 | -7.56 | -11.28 | 0.50 | 0.11 | 72.50 |
| PredHL Pure Peak | Sideways | 394 | 0.49 | -0.07 | 0.56 | -23.67 | -29.96 | 0.09 | 0.08 | 68.78 |
| PredHL Pure Peak | Bear | 157 | 44.12 | 39.60 | 4.52 | -6.43 | -8.86 | 2.51 | 1.92 | 67.52 |
| PredHL Pure Peak | Warmup | 61 | -2.80 | -3.87 | 1.08 | -4.00 | -9.73 | -0.76 | -0.82 | 65.57 |
| PredHL Pure Trough2Peak | Bull | 320 | 4.19 | 0.70 | 3.49 | -6.46 | -11.28 | 0.39 | 0.11 | 62.50 |
| PredHL Pure Trough2Peak | Sideways | 394 | -5.16 | -0.07 | -5.09 | -18.64 | -29.96 | -0.23 | 0.08 | 56.09 |
| PredHL Pure Trough2Peak | Bear | 157 | 28.42 | 39.60 | -11.18 | -6.59 | -8.86 | 2.22 | 1.92 | 56.05 |
| PredHL Pure Trough2Peak | Warmup | 61 | 8.27 | -3.87 | 12.14 | -2.35 | -9.73 | 2.50 | -0.82 | 49.18 |

L=10, stress_2022:

| Strategy | Regime | Days | StrategyReturn(%) | B&H(%) | Excess(%) | StrategyMaxDD(%) | B&H_MaxDD(%) | StrategySharpe | B&H_Sharpe | TimeInMarket(%) |
|---|---|---|---|---|---|---|---|---|---|---|
| Close Peak | Bull | 11 | -5.98 | -6.46 | 0.48 | -5.98 | -6.46 | -5.28 | -5.73 | 81.82 |
| Close Peak | Sideways | 62 | -21.94 | -22.90 | 0.96 | -21.94 | -22.90 | -4.64 | -4.79 | 96.77 |
| Close Peak | Bear | 62 | 10.06 | 7.79 | 2.27 | -8.86 | -8.86 | 1.62 | 1.22 | 90.32 |
| Close Peak | Warmup | 61 | -1.98 | -3.98 | 2.00 | -11.05 | -12.87 | -0.29 | -0.68 | 93.44 |
| Close Trough2Peak | Bull | 11 | -6.25 | -6.46 | 0.21 | -6.25 | -6.46 | -5.58 | -5.73 | 72.73 |
| Close Trough2Peak | Sideways | 62 | -20.95 | -22.90 | 1.96 | -20.95 | -22.90 | -4.41 | -4.79 | 95.16 |
| Close Trough2Peak | Bear | 62 | 7.53 | 7.79 | -0.26 | -8.86 | -8.86 | 1.28 | 1.22 | 85.48 |
| Close Trough2Peak | Warmup | 61 | 0.60 | -3.98 | 4.57 | -9.22 | -12.87 | 0.22 | -0.68 | 90.16 |
| HL Peak | Bull | 11 | -5.98 | -6.46 | 0.48 | -5.98 | -6.46 | -5.28 | -5.73 | 81.82 |
| HL Peak | Sideways | 62 | -21.94 | -22.90 | 0.96 | -21.94 | -22.90 | -4.64 | -4.79 | 96.77 |
| HL Peak | Bear | 62 | 10.06 | 7.79 | 2.27 | -8.86 | -8.86 | 1.62 | 1.22 | 90.32 |
| HL Peak | Warmup | 61 | -1.98 | -3.98 | 2.00 | -11.05 | -12.87 | -0.29 | -0.68 | 93.44 |
| HL Trough2Peak | Bull | 11 | -6.25 | -6.46 | 0.21 | -6.25 | -6.46 | -5.58 | -5.73 | 72.73 |
| HL Trough2Peak | Sideways | 62 | -20.95 | -22.90 | 1.96 | -20.95 | -22.90 | -4.41 | -4.79 | 95.16 |
| HL Trough2Peak | Bear | 62 | 7.53 | 7.79 | -0.26 | -8.86 | -8.86 | 1.28 | 1.22 | 85.48 |
| HL Trough2Peak | Warmup | 61 | 0.60 | -3.98 | 4.57 | -9.22 | -12.87 | 0.22 | -0.68 | 90.16 |
| PredHL Pure Peak | Bull | 11 | -2.93 | -6.46 | 3.53 | -4.35 | -6.46 | -2.93 | -5.73 | 54.55 |
| PredHL Pure Peak | Sideways | 62 | -13.58 | -22.90 | 9.32 | -13.58 | -22.90 | -3.46 | -4.79 | 59.68 |
| PredHL Pure Peak | Bear | 62 | 8.98 | 7.79 | 1.19 | -4.30 | -8.86 | 1.79 | 1.22 | 59.68 |
| PredHL Pure Peak | Warmup | 61 | -2.74 | -3.98 | 1.24 | -10.07 | -12.87 | -0.56 | -0.68 | 70.49 |
| PredHL Pure Trough2Peak | Bull | 11 | 0.27 | -6.46 | 6.73 | -2.09 | -6.46 | 0.57 | -5.73 | 54.55 |
| PredHL Pure Trough2Peak | Sideways | 62 | -6.99 | -22.90 | 15.91 | -7.43 | -22.90 | -1.93 | -4.79 | 43.55 |
| PredHL Pure Trough2Peak | Bear | 62 | 2.95 | 7.79 | -4.83 | -6.59 | -8.86 | 0.67 | 1.22 | 59.68 |
| PredHL Pure Trough2Peak | Warmup | 61 | -0.10 | -3.98 | 3.88 | -10.75 | -12.87 | 0.06 | -0.68 | 60.66 |

L=60, full_test:

| Strategy | Regime | Days | StrategyReturn(%) | B&H(%) | Excess(%) | StrategyMaxDD(%) | B&H_MaxDD(%) | StrategySharpe | B&H_Sharpe | TimeInMarket(%) |
|---|---|---|---|---|---|---|---|---|---|---|
| Close Peak | Bull | 320 | 1.37 | 0.70 | 0.68 | -10.52 | -11.28 | 0.15 | 0.11 | 94.38 |
| Close Peak | Sideways | 369 | 18.54 | 13.89 | 4.65 | -20.08 | -20.18 | 0.83 | 0.63 | 92.41 |
| Close Peak | Bear | 132 | 37.75 | 28.44 | 9.31 | -6.93 | -8.86 | 2.13 | 1.68 | 93.94 |
| Close Peak | Warmup | 61 | -4.45 | -0.63 | -3.81 | -9.02 | -9.02 | -0.80 | -0.01 | 93.44 |
| Close Trough2Peak | Bull | 320 | 1.16 | 0.70 | 0.46 | -10.69 | -11.28 | 0.14 | 0.11 | 90.94 |
| Close Trough2Peak | Sideways | 369 | 18.18 | 13.89 | 4.29 | -19.14 | -20.18 | 0.83 | 0.63 | 89.43 |
| Close Trough2Peak | Bear | 132 | 20.27 | 28.44 | -8.17 | -12.82 | -8.86 | 1.47 | 1.68 | 90.15 |
| Close Trough2Peak | Warmup | 61 | -8.17 | -0.63 | -7.54 | -10.22 | -9.02 | -1.68 | -0.01 | 90.16 |
| HL Peak | Bull | 320 | -1.83 | 0.70 | -2.53 | -12.65 | -11.28 | -0.05 | 0.11 | 94.06 |
| HL Peak | Sideways | 369 | 20.65 | 13.89 | 6.76 | -21.67 | -20.18 | 0.90 | 0.63 | 93.50 |
| HL Peak | Bear | 132 | 32.72 | 28.44 | 4.28 | -8.54 | -8.86 | 1.96 | 1.68 | 91.67 |
| HL Peak | Warmup | 61 | -4.44 | -0.63 | -3.81 | -9.02 | -9.02 | -0.80 | -0.01 | 93.44 |
| HL Trough2Peak | Bull | 320 | -1.11 | 0.70 | -1.81 | -9.68 | -11.28 | -0.02 | 0.11 | 90.94 |
| HL Trough2Peak | Sideways | 369 | 15.45 | 13.89 | 1.57 | -22.21 | -20.18 | 0.71 | 0.63 | 90.24 |
| HL Trough2Peak | Bear | 132 | 39.33 | 28.44 | 10.89 | -8.54 | -8.86 | 2.30 | 1.68 | 87.88 |
| HL Trough2Peak | Warmup | 61 | -8.17 | -0.63 | -7.54 | -10.22 | -9.02 | -1.68 | -0.01 | 90.16 |
| PredHL Pure Peak | Bull | 320 | 1.75 | 0.70 | 1.05 | -8.54 | -11.28 | 0.18 | 0.11 | 73.44 |
| PredHL Pure Peak | Sideways | 369 | 24.24 | 13.89 | 10.35 | -13.09 | -20.18 | 1.21 | 0.63 | 71.54 |
| PredHL Pure Peak | Bear | 132 | 23.39 | 28.44 | -5.05 | -6.10 | -8.86 | 1.74 | 1.68 | 60.61 |
| PredHL Pure Peak | Warmup | 61 | 4.14 | -0.63 | 4.77 | -4.91 | -9.02 | 1.15 | -0.01 | 62.30 |
| PredHL Pure Trough2Peak | Bull | 320 | -4.73 | 0.70 | -5.42 | -9.21 | -11.28 | -0.36 | 0.11 | 63.12 |
| PredHL Pure Trough2Peak | Sideways | 369 | 12.26 | 13.89 | -1.63 | -12.52 | -20.18 | 0.74 | 0.63 | 57.18 |
| PredHL Pure Trough2Peak | Bear | 132 | 21.02 | 28.44 | -7.42 | -6.87 | -8.86 | 1.97 | 1.68 | 58.33 |
| PredHL Pure Trough2Peak | Warmup | 61 | -6.38 | -0.63 | -5.75 | -7.56 | -9.02 | -2.04 | -0.01 | 52.46 |

L=60, stress_2022:

| Strategy | Regime | Days | StrategyReturn(%) | B&H(%) | Excess(%) | StrategyMaxDD(%) | B&H_MaxDD(%) | StrategySharpe | B&H_Sharpe | TimeInMarket(%) |
|---|---|---|---|---|---|---|---|---|---|---|
| Close Peak | Bull | 11 | -6.46 | -6.46 | -0.00 | -6.46 | -6.46 | -5.73 | -5.73 | 100.00 |
| Close Peak | Sideways | 48 | -13.26 | -16.60 | 3.34 | -16.65 | -16.60 | -3.54 | -4.14 | 91.67 |
| Close Peak | Bear | 59 | 10.69 | 6.66 | 4.03 | -6.15 | -8.86 | 1.70 | 1.10 | 93.22 |
| Close Peak | Warmup | 61 | -4.45 | -0.63 | -3.81 | -9.02 | -9.02 | -0.80 | -0.01 | 93.44 |
| Close Trough2Peak | Bull | 11 | -6.46 | -6.46 | -0.00 | -6.46 | -6.46 | -5.73 | -5.73 | 100.00 |
| Close Trough2Peak | Sideways | 48 | -13.82 | -16.60 | 2.78 | -17.19 | -16.60 | -3.72 | -4.14 | 89.58 |
| Close Trough2Peak | Bear | 59 | 9.38 | 6.66 | 2.72 | -5.88 | -8.86 | 1.62 | 1.10 | 88.14 |
| Close Trough2Peak | Warmup | 61 | -8.17 | -0.63 | -7.54 | -10.22 | -9.02 | -1.68 | -0.01 | 90.16 |
| HL Peak | Bull | 11 | -8.87 | -6.46 | -2.41 | -8.87 | -6.46 | -9.42 | -5.73 | 81.82 |
| HL Peak | Sideways | 48 | -17.65 | -16.60 | -1.05 | -17.65 | -16.60 | -4.50 | -4.14 | 97.92 |
| HL Peak | Bear | 59 | 8.23 | 6.66 | 1.56 | -5.88 | -8.86 | 1.44 | 1.10 | 91.53 |
| HL Peak | Warmup | 61 | -4.44 | -0.63 | -3.81 | -9.02 | -9.02 | -0.80 | -0.01 | 93.44 |
| HL Trough2Peak | Bull | 11 | -4.73 | -6.46 | 1.73 | -4.73 | -6.46 | -8.76 | -5.73 | 72.73 |
| HL Trough2Peak | Sideways | 48 | -18.83 | -16.60 | -2.23 | -18.83 | -16.60 | -4.94 | -4.14 | 95.83 |
| HL Trough2Peak | Bear | 59 | 12.72 | 6.66 | 6.06 | -5.88 | -8.86 | 2.21 | 1.10 | 88.14 |
| HL Trough2Peak | Warmup | 61 | -8.17 | -0.63 | -7.54 | -10.22 | -9.02 | -1.68 | -0.01 | 90.16 |
| PredHL Pure Peak | Bull | 11 | -6.15 | -6.46 | 0.31 | -6.78 | -6.46 | -5.82 | -5.73 | 63.64 |
| PredHL Pure Peak | Sideways | 48 | -8.03 | -16.60 | 8.57 | -8.08 | -16.60 | -2.08 | -4.14 | 58.33 |
| PredHL Pure Peak | Bear | 59 | 7.00 | 6.66 | 0.34 | -4.30 | -8.86 | 1.49 | 1.10 | 55.93 |
| PredHL Pure Peak | Warmup | 61 | 4.14 | -0.63 | 4.77 | -4.91 | -9.02 | 1.15 | -0.01 | 62.30 |
| PredHL Pure Trough2Peak | Bull | 11 | 0.19 | -6.46 | 6.64 | -2.09 | -6.46 | 0.42 | -5.73 | 54.55 |
| PredHL Pure Trough2Peak | Sideways | 48 | -2.18 | -16.60 | 14.42 | -6.56 | -16.60 | -0.72 | -4.14 | 35.42 |
| PredHL Pure Trough2Peak | Bear | 59 | 1.73 | 6.66 | -4.93 | -6.87 | -8.86 | 0.45 | 1.10 | 59.32 |
| PredHL Pure Trough2Peak | Warmup | 61 | -6.38 | -0.63 | -5.75 | -7.56 | -9.02 | -2.04 | -0.01 | 52.46 |

L=90, full_test:

| Strategy | Regime | Days | StrategyReturn(%) | B&H(%) | Excess(%) | StrategyMaxDD(%) | B&H_MaxDD(%) | StrategySharpe | B&H_Sharpe | TimeInMarket(%) |
|---|---|---|---|---|---|---|---|---|---|---|
| Close Peak | Bull | 320 | 12.03 | 0.70 | 11.33 | -9.50 | -11.28 | 0.81 | 0.11 | 91.56 |
| Close Peak | Sideways | 361 | 20.77 | 21.47 | -0.70 | -15.49 | -19.09 | 0.95 | 0.95 | 93.63 |
| Close Peak | Bear | 110 | 22.34 | 24.13 | -1.78 | -10.01 | -8.86 | 1.63 | 1.73 | 94.55 |
| Close Peak | Warmup | 61 | 2.93 | -1.03 | 3.96 | -11.93 | -15.62 | 0.61 | -0.04 | 90.16 |
| Close Trough2Peak | Bull | 320 | 18.34 | 0.70 | 17.64 | -9.80 | -11.28 | 1.25 | 0.11 | 87.19 |
| Close Trough2Peak | Sideways | 361 | 16.25 | 21.47 | -5.21 | -15.23 | -19.09 | 0.78 | 0.95 | 90.58 |
| Close Trough2Peak | Bear | 110 | 24.46 | 24.13 | 0.33 | -10.01 | -8.86 | 1.76 | 1.73 | 91.82 |
| Close Trough2Peak | Warmup | 61 | 1.80 | -1.03 | 2.84 | -12.44 | -15.62 | 0.43 | -0.04 | 85.25 |
| HL Peak | Bull | 320 | 1.68 | 0.70 | 0.99 | -9.44 | -11.28 | 0.17 | 0.11 | 92.50 |
| HL Peak | Sideways | 361 | 14.85 | 21.47 | -6.62 | -18.70 | -19.09 | 0.71 | 0.95 | 93.07 |
| HL Peak | Bear | 110 | 8.48 | 24.13 | -15.64 | -12.39 | -8.86 | 0.78 | 1.73 | 90.91 |
| HL Peak | Warmup | 61 | -1.84 | -1.03 | -0.81 | -16.12 | -15.62 | -0.19 | -0.04 | 88.52 |
| HL Trough2Peak | Bull | 320 | 1.18 | 0.70 | 0.48 | -10.44 | -11.28 | 0.14 | 0.11 | 89.38 |
| HL Trough2Peak | Sideways | 361 | 27.30 | 21.47 | 5.84 | -18.71 | -19.09 | 1.22 | 0.95 | 88.92 |
| HL Trough2Peak | Bear | 110 | 15.77 | 24.13 | -8.36 | -9.65 | -8.86 | 1.50 | 1.73 | 82.73 |
| HL Trough2Peak | Warmup | 61 | 3.36 | -1.03 | 4.39 | -10.59 | -15.62 | 0.73 | -0.04 | 85.25 |
| PredHL Pure Peak | Bull | 320 | -6.52 | 0.70 | -7.22 | -10.87 | -11.28 | -0.44 | 0.11 | 67.19 |
| PredHL Pure Peak | Sideways | 361 | 19.39 | 21.47 | -2.08 | -10.51 | -19.09 | 1.10 | 0.95 | 63.16 |
| PredHL Pure Peak | Bear | 110 | 12.48 | 24.13 | -11.64 | -7.34 | -8.86 | 1.21 | 1.73 | 58.18 |
| PredHL Pure Peak | Warmup | 61 | -0.75 | -1.03 | 0.28 | -9.29 | -15.62 | -0.05 | -0.04 | 55.74 |
| PredHL Pure Trough2Peak | Bull | 320 | 1.82 | 0.70 | 1.12 | -7.18 | -11.28 | 0.21 | 0.11 | 54.06 |
| PredHL Pure Trough2Peak | Sideways | 361 | 12.46 | 21.47 | -9.00 | -11.06 | -19.09 | 0.82 | 0.95 | 47.09 |
| PredHL Pure Trough2Peak | Bear | 110 | 26.52 | 24.13 | 2.40 | -4.68 | -8.86 | 3.10 | 1.73 | 47.27 |
| PredHL Pure Trough2Peak | Warmup | 61 | -0.95 | -1.03 | 0.08 | -6.69 | -15.62 | -0.15 | -0.04 | 40.98 |

L=90, stress_2022:

| Strategy | Regime | Days | StrategyReturn(%) | B&H(%) | Excess(%) | StrategyMaxDD(%) | B&H_MaxDD(%) | StrategySharpe | B&H_Sharpe | TimeInMarket(%) |
|---|---|---|---|---|---|---|---|---|---|---|
| Close Peak | Bull | 11 | -1.56 | -6.46 | 4.90 | -2.98 | -6.46 | -2.23 | -5.73 | 63.64 |
| Close Peak | Sideways | 40 | -7.81 | -11.05 | 3.25 | -12.38 | -15.46 | -2.49 | -3.43 | 95.00 |
| Close Peak | Bear | 37 | 4.53 | 3.08 | 1.45 | -8.86 | -8.86 | 1.25 | 0.89 | 94.59 |
| Close Peak | Warmup | 61 | 2.93 | -1.03 | 3.96 | -11.93 | -15.62 | 0.61 | -0.04 | 90.16 |
| Close Trough2Peak | Bull | 11 | 1.69 | -6.46 | 8.15 | -0.92 | -6.46 | 3.87 | -5.73 | 45.45 |
| Close Trough2Peak | Sideways | 40 | -7.80 | -11.05 | 3.25 | -12.37 | -15.46 | -2.49 | -3.43 | 95.00 |
| Close Trough2Peak | Bear | 37 | 5.45 | 3.08 | 2.37 | -8.86 | -8.86 | 1.48 | 0.89 | 89.19 |
| Close Trough2Peak | Warmup | 61 | 1.80 | -1.03 | 2.84 | -12.44 | -15.62 | 0.43 | -0.04 | 85.25 |
| HL Peak | Bull | 11 | -5.00 | -6.46 | 1.46 | -5.36 | -6.46 | -4.40 | -5.73 | 72.73 |
| HL Peak | Sideways | 40 | -9.02 | -11.05 | 2.03 | -14.47 | -15.46 | -2.78 | -3.43 | 95.00 |
| HL Peak | Bear | 37 | -0.28 | 3.08 | -3.36 | -8.86 | -8.86 | 0.05 | 0.89 | 94.59 |
| HL Peak | Warmup | 61 | -1.84 | -1.03 | -0.81 | -16.12 | -15.62 | -0.19 | -0.04 | 88.52 |
| HL Trough2Peak | Bull | 11 | -3.46 | -6.46 | 3.00 | -5.08 | -6.46 | -3.20 | -5.73 | 72.73 |
| HL Trough2Peak | Sideways | 40 | -6.44 | -11.05 | 4.61 | -14.14 | -15.46 | -2.05 | -3.43 | 87.50 |
| HL Trough2Peak | Bear | 37 | 5.38 | 3.08 | 2.30 | -6.15 | -8.86 | 1.52 | 0.89 | 89.19 |
| HL Trough2Peak | Warmup | 61 | 3.36 | -1.03 | 4.39 | -10.59 | -15.62 | 0.73 | -0.04 | 85.25 |
| PredHL Pure Peak | Bull | 11 | -7.03 | -6.46 | -0.57 | -7.66 | -6.46 | -6.86 | -5.73 | 63.64 |
| PredHL Pure Peak | Sideways | 40 | 0.65 | -11.05 | 11.70 | -7.13 | -15.46 | 0.30 | -3.43 | 55.00 |
| PredHL Pure Peak | Bear | 37 | 0.72 | 3.08 | -2.36 | -3.88 | -8.86 | 0.37 | 0.89 | 51.35 |
| PredHL Pure Peak | Warmup | 61 | -0.75 | -1.03 | 0.28 | -9.29 | -15.62 | -0.05 | -0.04 | 55.74 |
| PredHL Pure Trough2Peak | Bull | 11 | -2.21 | -6.46 | 4.25 | -2.21 | -6.46 | -3.77 | -5.73 | 54.55 |
| PredHL Pure Trough2Peak | Sideways | 40 | -0.71 | -11.05 | 10.34 | -6.27 | -15.46 | -0.21 | -3.43 | 32.50 |
| PredHL Pure Trough2Peak | Bear | 37 | 6.53 | 3.08 | 3.45 | -3.52 | -8.86 | 2.26 | 0.89 | 37.84 |
| PredHL Pure Trough2Peak | Warmup | 61 | -0.95 | -1.03 | 0.08 | -6.69 | -15.62 | -0.15 | -0.04 | 40.98 |


## 5-seed stability: L=10, H=30, SmoothL1(β=0.1) + λ=0.2 (added 2026-12-17)

Seeds 42 (reused from sweep_smoothl1/w_0.2), 123, 456, 789, 2024. Each seed: struct_penalty_work/smoothl1_w0.2_seeds/seed_<seed>/ (ckpt/, results/, train.log). std = sample std (ddof=1).

### Training

| metric | seed 42 | seed 123 | seed 456 | seed 789 | seed 2024 | mean ± std |
|---|---|---|---|---|---|---|
| best epoch | 8 | 4 | 5 | 5 | 5 | 5 ± 2 |
| best val SmoothL1 | 0.603673 | 0.604849 | 0.604991 | 0.605218 | 0.600236 | 0.603793 ± 0.002077 |
| stopped epoch | 14 | 10 | 11 | 11 | 11 | 11 ± 2 |
| runtime_s | 50.8 | 36.5 | 40.2 | 40.0 | 39.9 | 41.5 ± 5.4 |

### Raw logic-error rate (%)

| metric | seed 42 | seed 123 | seed 456 | seed 789 | seed 2024 | mean ± std |
|---|---|---|---|---|---|---|
| test AR overall | 0.0000 | 0.0000 | 1.9528 | 0.0000 | 0.0000 | 0.3906 ± 0.8733 |
| test AR H<L | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 ± 0.0000 |
| test AR C>H | 0.0000 | 0.0000 | 1.9528 | 0.0000 | 0.0000 | 0.3906 ± 0.8733 |
| test AR C<L | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 ± 0.0000 |
| val AR overall | 0.0000 | 0.0000 | 0.1541 | 0.0000 | 0.4803 | 0.1269 ± 0.2085 |
| val AR H<L | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 ± 0.0000 |
| val AR C>H | 0.0000 | 0.0000 | 0.1541 | 0.0000 | 0.4803 | 0.1269 ± 0.2085 |
| val AR C<L | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 ± 0.0000 |
| test TF | 0.3183 | 0.3970 | 0.3112 | 0.0107 | 0.0072 | 0.2089 ± 0.1856 |
| val TF | 0.4659 | 0.2796 | 0.1075 | 0.0000 | 0.0287 | 0.1763 ± 0.1950 |

Per-step test AR logic-error %: only seed 456 has non-zero steps: h=28 16.3%, h=29 42.3%, h=30 0.0%; all other seeds 0.0% at every step.

### Test price MAE, h=30 drift

| metric | seed 42 | seed 123 | seed 456 | seed 789 | seed 2024 | mean ± std |
|---|---|---|---|---|---|---|
| High MAE h1..30 | 13.2473 | 17.1958 | 13.6447 | 13.7772 | 13.2070 | 14.2144 ± 1.6848 |
| Low MAE h1..30 | 14.8690 | 19.0725 | 15.7729 | 15.3341 | 14.5726 | 15.9242 ± 1.8182 |
| Close MAE h1..30 | 14.2376 | 18.7727 | 14.8443 | 14.7412 | 14.1234 | 15.3438 ± 1.9418 |
| pred Close drift h=30 (%) | 3.1224 | 6.4228 | 4.3996 | 2.6037 | 3.0397 | 3.9176 ± 1.5522 |
| raw predicted (H-L)/C (%) | 0.5064 | 0.7594 | 0.4351 | 0.7601 | 0.6897 | 0.6301 ± 0.1504 |

### Full test (932 days, B&H +35.03%) - PredHL Pure Peak

| metric | seed 42 | seed 123 | seed 456 | seed 789 | seed 2024 | mean ± std |
|---|---|---|---|---|---|---|
| TotalReturn(%) | 49.31 | 38.38 | 56.19 | 28.74 | 36.73 | 41.87 ± 10.86 |
| Sharpe | 0.79 | 0.62 | 0.84 | 0.52 | 0.63 | 0.68 ± 0.13 |
| Calmar | 0.74 | 0.43 | 0.90 | 0.41 | 0.48 | 0.59 ± 0.22 |
| MaxDrawdown(%) | -15.47 | -21.13 | -14.15 | -17.26 | -18.29 | -17.26 ± 2.69 |
| TimeInMarketPct | 69.64 | 79.94 | 70.82 | 68.13 | 71.35 | 71.98 ± 4.62 |
| ExposureAdjReturnPct | 70.81 | 48.01 | 79.35 | 42.18 | 51.48 | 58.37 ± 15.90 |
| Trades | 118 | 81 | 104 | 119 | 115 | 107 ± 16 |

### Full test (932 days, B&H +35.03%) - PredHL Pure Trough2Peak

| metric | seed 42 | seed 123 | seed 456 | seed 789 | seed 2024 | mean ± std |
|---|---|---|---|---|---|---|
| TotalReturn(%) | 37.39 | 80.13 | 44.17 | 55.54 | 29.80 | 49.41 ± 19.61 |
| Sharpe | 0.74 | 1.22 | 0.78 | 1.03 | 0.57 | 0.87 ± 0.26 |
| Calmar | 0.53 | 1.32 | 0.80 | 0.91 | 0.47 | 0.81 ± 0.34 |
| MaxDrawdown(%) | -16.90 | -12.95 | -12.97 | -13.80 | -15.37 | -14.40 ± 1.71 |
| TimeInMarketPct | 57.83 | 67.70 | 62.34 | 54.08 | 61.37 | 60.66 ± 5.10 |
| ExposureAdjReturnPct | 64.65 | 118.35 | 70.85 | 102.70 | 48.56 | 81.02 ± 28.67 |
| Trades | 103 | 73 | 86 | 102 | 98 | 92 ± 13 |

### 2022 stress (B&H -25.36%) - PredHL Pure Peak

| metric | seed 42 | seed 123 | seed 456 | seed 789 | seed 2024 | mean ± std |
|---|---|---|---|---|---|---|
| TotalReturn(%) | -11.08 | -16.67 | -6.96 | -14.27 | -12.10 | -12.22 ± 3.64 |
| Sharpe | -0.71 | -1.06 | -0.36 | -0.89 | -0.77 | -0.76 ± 0.26 |
| Calmar | -1.19 | -1.26 | -0.72 | -1.26 | -1.26 | -1.14 ± 0.24 |
| MaxDrawdown(%) | -11.82 | -16.74 | -12.40 | -14.35 | -12.26 | -13.51 ± 2.05 |
| TimeInMarketPct | 62.76 | 70.41 | 65.31 | 67.35 | 63.78 | 65.92 ± 3.05 |
| ExposureAdjReturnPct | -17.66 | -23.68 | -10.66 | -21.19 | -18.97 | -18.43 ± 4.91 |
| Trades | 27 | 22 | 26 | 24 | 29 | 26 ± 3 |

### 2022 stress (B&H -25.36%) - PredHL Pure Trough2Peak

| metric | seed 42 | seed 123 | seed 456 | seed 789 | seed 2024 | mean ± std |
|---|---|---|---|---|---|---|
| TotalReturn(%) | -4.09 | -3.00 | 1.35 | -0.03 | -3.76 | -1.91 ± 2.43 |
| Sharpe | -0.22 | -0.12 | 0.19 | 0.08 | -0.21 | -0.06 ± 0.18 |
| Calmar | -0.31 | -0.30 | 0.16 | -0.00 | -0.31 | -0.15 ± 0.22 |
| MaxDrawdown(%) | -16.90 | -12.77 | -11.28 | -13.80 | -15.37 | -14.02 ± 2.19 |
| TimeInMarketPct | 54.59 | 58.16 | 52.04 | 54.59 | 50.51 | 53.98 ± 2.92 |
| ExposureAdjReturnPct | -7.49 | -5.16 | 2.59 | -0.05 | -7.44 | -3.51 ± 4.56 |
| Trades | 19 | 17 | 20 | 19 | 22 | 19 ± 2 |

### Stability assessment

- Logic error: test AR is 0.00% for 4/5 seeds; seed 456 has 1.95% (C>H only at h=28-29). Val AR: 0.00% for seeds 42/123/789, 0.15% (456), 0.48% (2024). So λ=0.2 keeps errors low but not exactly 0% for every seed.
- Forecast MAE is stable except seed 123 (Close MAE 18.77 vs 14.1-14.8 for the others).
- Trough2Peak never collapses: full-test PredHL Pure Trough2Peak TimeInMarket 54-68% for all seeds, return +29.80% to +80.13%.
- Backtest returns vary a lot across seeds (full-test Peak +28.74% to +56.19%; T2P +29.80% to +80.13%), so single-seed backtest numbers should not be over-interpreted.
- Across L at seed 42: test AR 0.00% for L=10/60/90; L=90 val AR 0.76% (all C<L). Price MAE lower than the MSE baselines at every L. Full-test PredHL Pure Peak beats the MSE baseline at L=10/60/90 in return, but L=90 (24.58%) is below B&H (50.25%). Full-test PredHL Pure Trough2Peak: L10 +37.39%, L60 +21.17% (MSE L60 +40.52%), L90 +43.51% (MSE L90 +2.17%). 2022 stress PredHL Pure Peak is negative for all L and worse than MSE at L=10 and L=90.

## Final configuration: SmoothL1(β=0.1) + λ=0.2 — 5-seed statistics for L=10, 60, 90 (H=30) (added 2026-12-17)

Seeds [42, 123, 456, 789, 2024]. std = sample std (ddof=1). L=10 seeds from struct_penalty_work/smoothl1_w0.2_seeds/; L=60/90 seed 42 from struct_penalty_work/smoothl1_w0.2_full/; L=60/90 other seeds from struct_penalty_work/smoothl1_w0.2_seeds_L60|L90/seed_<seed>/. Training: --models hl --loss smooth_l1 --smooth-l1-beta 0.1 --struct-weight 0.2. src/train.py default --struct-weight changed from 0.05 to 0.2.
Promotion: model_checkpoints_revised/ now holds the seed=42 SmoothL1(β=0.1)+λ=0.2 HL checkpoints for L=10/60/90 (Close models and scalers unchanged); previous MSE state backed up to struct_penalty_work/model_checkpoints_mse_final_backup/ and struct_penalty_work/results_revised_mse_final_backup/. results_revised/ CSVs replaced by struct_penalty_work/smoothl1_w0.2_full/results/. Per-seed values: results_revised/multiseed_L10_L60_L90_all_seeds.csv; summary: results_revised/multiseed_L10_L60_L90_summary.csv.
Runtime note: L=60/90 seeds other than 42 were trained two jobs in parallel (OMP/MKL_NUM_THREADS=4), so their runtimes are not comparable with single-job runs.

### L=10, H=30

Training:

| metric | seed 42 | seed 123 | seed 456 | seed 789 | seed 2024 | mean ± std |
|---|---|---|---|---|---|---|
| best epoch | 8 | 4 | 5 | 5 | 5 | 5 ± 2 |
| best val SmoothL1 | 0.603673 | 0.604849 | 0.604991 | 0.605218 | 0.600236 | 0.603793 ± 0.002077 |
| stopped epoch | 14 | 10 | 11 | 11 | 11 | 11 ± 2 |
| runtime_s | 50.8 | 36.5 | 40.2 | 40.0 | 39.9 | 41.5 ± 5.4 |

Raw logic-error rate (%):

| metric | seed 42 | seed 123 | seed 456 | seed 789 | seed 2024 | mean ± std |
|---|---|---|---|---|---|---|
| test AR viol | 0.0000 | 0.0000 | 1.9528 | 0.0000 | 0.0000 | 0.3906 ± 0.8733 |
| test AR H<L | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 ± 0.0000 |
| test AR C>H | 0.0000 | 0.0000 | 1.9528 | 0.0000 | 0.0000 | 0.3906 ± 0.8733 |
| test AR C<L | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 ± 0.0000 |
| val AR viol | 0.0000 | 0.0000 | 0.1541 | 0.0000 | 0.4803 | 0.1269 ± 0.2085 |
| val AR H<L | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 ± 0.0000 |
| val AR C>H | 0.0000 | 0.0000 | 0.1541 | 0.0000 | 0.4803 | 0.1269 ± 0.2085 |
| val AR C<L | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 ± 0.0000 |
| test TF viol | 0.3183 | 0.3970 | 0.3112 | 0.0107 | 0.0072 | 0.2089 ± 0.1856 |

Per-step test AR logic-error % (h=1..30):
- seed 42: 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
- seed 123: 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
- seed 456: 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 16.3, 42.3, 0.0
- seed 789: 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
- seed 2024: 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

Test price MAE and drift:

| metric | seed 42 | seed 123 | seed 456 | seed 789 | seed 2024 | mean ± std |
|---|---|---|---|---|---|---|
| High MAE h1..30 | 13.2473 | 17.1958 | 13.6447 | 13.7772 | 13.2070 | 14.2144 ± 1.6848 |
| Low MAE h1..30 | 14.8690 | 19.0725 | 15.7729 | 15.3341 | 14.5726 | 15.9242 ± 1.8182 |
| Close MAE h1..30 | 14.2376 | 18.7727 | 14.8443 | 14.7412 | 14.1234 | 15.3438 ± 1.9418 |
| pred Close drift h=30 (%) | 3.1224 | 6.4228 | 4.3996 | 2.6037 | 3.0397 | 3.9176 ± 1.5522 |
| actual Close drift h=30 (%) | 1.2105 | 1.2105 | 1.2105 | 1.2105 | 1.2105 | 1.2105 ± 0.0000 |

Full test (B&H +35.03%) - PredHL Pure Peak:

| metric | seed 42 | seed 123 | seed 456 | seed 789 | seed 2024 | mean ± std |
|---|---|---|---|---|---|---|
| TotalReturn(%) | 49.31 | 38.38 | 56.19 | 28.74 | 36.73 | 41.87 ± 10.86 |
| Sharpe | 0.79 | 0.62 | 0.84 | 0.52 | 0.63 | 0.68 ± 0.13 |
| Calmar | 0.74 | 0.43 | 0.90 | 0.41 | 0.48 | 0.59 ± 0.22 |
| MaxDrawdown(%) | -15.47 | -21.13 | -14.15 | -17.26 | -18.29 | -17.26 ± 2.69 |
| TimeInMarketPct | 69.64 | 79.94 | 70.82 | 68.13 | 71.35 | 71.98 ± 4.62 |
| ExposureAdjReturnPct | 70.81 | 48.01 | 79.35 | 42.18 | 51.48 | 58.37 ± 15.90 |
| Trades | 118 | 81 | 104 | 119 | 115 | 107 ± 16 |

Full test (B&H +35.03%) - PredHL Pure Trough2Peak:

| metric | seed 42 | seed 123 | seed 456 | seed 789 | seed 2024 | mean ± std |
|---|---|---|---|---|---|---|
| TotalReturn(%) | 37.39 | 80.13 | 44.17 | 55.54 | 29.80 | 49.41 ± 19.61 |
| Sharpe | 0.74 | 1.22 | 0.78 | 1.03 | 0.57 | 0.87 ± 0.26 |
| Calmar | 0.53 | 1.32 | 0.80 | 0.91 | 0.47 | 0.81 ± 0.34 |
| MaxDrawdown(%) | -16.90 | -12.95 | -12.97 | -13.80 | -15.37 | -14.40 ± 1.71 |
| TimeInMarketPct | 57.83 | 67.70 | 62.34 | 54.08 | 61.37 | 60.66 ± 5.10 |
| ExposureAdjReturnPct | 64.65 | 118.35 | 70.85 | 102.70 | 48.56 | 81.02 ± 28.67 |
| Trades | 103 | 73 | 86 | 102 | 98 | 92 ± 13 |

2022 stress (B&H -25.36%) - PredHL Pure Peak:

| metric | seed 42 | seed 123 | seed 456 | seed 789 | seed 2024 | mean ± std |
|---|---|---|---|---|---|---|
| TotalReturn(%) | -11.08 | -16.67 | -6.96 | -14.27 | -12.10 | -12.22 ± 3.64 |
| Sharpe | -0.71 | -1.06 | -0.36 | -0.89 | -0.77 | -0.76 ± 0.26 |
| Calmar | -1.19 | -1.26 | -0.72 | -1.26 | -1.26 | -1.14 ± 0.24 |
| MaxDrawdown(%) | -11.82 | -16.74 | -12.40 | -14.35 | -12.26 | -13.51 ± 2.05 |
| TimeInMarketPct | 62.76 | 70.41 | 65.31 | 67.35 | 63.78 | 65.92 ± 3.05 |
| ExposureAdjReturnPct | -17.66 | -23.68 | -10.66 | -21.19 | -18.97 | -18.43 ± 4.91 |
| Trades | 27 | 22 | 26 | 24 | 29 | 26 ± 3 |

2022 stress (B&H -25.36%) - PredHL Pure Trough2Peak:

| metric | seed 42 | seed 123 | seed 456 | seed 789 | seed 2024 | mean ± std |
|---|---|---|---|---|---|---|
| TotalReturn(%) | -4.09 | -3.00 | 1.35 | -0.03 | -3.76 | -1.91 ± 2.43 |
| Sharpe | -0.22 | -0.12 | 0.19 | 0.08 | -0.21 | -0.06 ± 0.18 |
| Calmar | -0.31 | -0.30 | 0.16 | -0.00 | -0.31 | -0.15 ± 0.22 |
| MaxDrawdown(%) | -16.90 | -12.77 | -11.28 | -13.80 | -15.37 | -14.02 ± 2.19 |
| TimeInMarketPct | 54.59 | 58.16 | 52.04 | 54.59 | 50.51 | 53.98 ± 2.92 |
| ExposureAdjReturnPct | -7.49 | -5.16 | 2.59 | -0.05 | -7.44 | -3.51 ± 4.56 |
| Trades | 19 | 17 | 20 | 19 | 22 | 19 ± 2 |

### L=60, H=30

Training:

| metric | seed 42 | seed 123 | seed 456 | seed 789 | seed 2024 | mean ± std |
|---|---|---|---|---|---|---|
| best epoch | 10 | 8 | 4 | 4 | 5 | 6 ± 3 |
| best val SmoothL1 | 0.602058 | 0.600662 | 0.603154 | 0.600981 | 0.606118 | 0.602595 ± 0.002200 |
| stopped epoch | 16 | 14 | 10 | 10 | 11 | 12 ± 3 |
| runtime_s | 172.1 | 177.9 | 127.3 | 128.0 | 141.1 | 149.3 ± 24.2 |

Raw logic-error rate (%):

| metric | seed 42 | seed 123 | seed 456 | seed 789 | seed 2024 | mean ± std |
|---|---|---|---|---|---|---|
| test AR viol | 0.0000 | 0.6727 | 0.0000 | 0.5102 | 3.1557 | 0.8677 ± 1.3140 |
| test AR H<L | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 ± 0.0000 |
| test AR C>H | 0.0000 | 0.0000 | 0.0000 | 0.4119 | 0.9826 | 0.2789 ± 0.4319 |
| test AR C<L | 0.0000 | 0.6727 | 0.0000 | 0.0983 | 2.1731 | 0.5888 ± 0.9288 |
| val AR viol | 0.0000 | 0.8220 | 0.0000 | 0.1818 | 0.3674 | 0.2742 ± 0.3419 |
| val AR H<L | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 ± 0.0000 |
| val AR C>H | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.3674 | 0.0735 ± 0.1643 |
| val AR C<L | 0.0000 | 0.8220 | 0.0000 | 0.1818 | 0.0000 | 0.2008 ± 0.3561 |
| test TF viol | 0.1738 | 0.7559 | 0.0378 | 0.3250 | 0.0718 | 0.2729 ± 0.2922 |

Per-step test AR logic-error % (h=1..30):
- seed 42: 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
- seed 123: 16.6, 3.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
- seed 456: 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
- seed 789: 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.9, 2.2, 7.3
- seed 2024: 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.6, 15.9, 11.6, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.2, 23.7, 38.3

Test price MAE and drift:

| metric | seed 42 | seed 123 | seed 456 | seed 789 | seed 2024 | mean ± std |
|---|---|---|---|---|---|---|
| High MAE h1..30 | 13.2290 | 13.5959 | 13.1835 | 13.3933 | 14.0930 | 13.4989 ± 0.3694 |
| Low MAE h1..30 | 14.5341 | 14.4620 | 14.7663 | 15.1499 | 16.5224 | 15.0869 ± 0.8461 |
| Close MAE h1..30 | 14.0985 | 14.2520 | 14.1486 | 14.4393 | 15.4981 | 14.4873 ± 0.5799 |
| pred Close drift h=30 (%) | 3.1472 | 1.3776 | 3.2283 | 3.4985 | 4.4730 | 3.1449 ± 1.1202 |
| actual Close drift h=30 (%) | 1.4744 | 1.4744 | 1.4744 | 1.4744 | 1.4744 | 1.4744 ± 0.0000 |

Full test (B&H +46.36%) - PredHL Pure Peak:

| metric | seed 42 | seed 123 | seed 456 | seed 789 | seed 2024 | mean ± std |
|---|---|---|---|---|---|---|
| TotalReturn(%) | 62.42 | 22.96 | 39.36 | 49.69 | 47.09 | 44.30 ± 14.53 |
| Sharpe | 1.00 | 0.49 | 0.69 | 0.83 | 0.78 | 0.76 ± 0.19 |
| Calmar | 1.31 | 0.49 | 0.54 | 0.67 | 0.74 | 0.75 ± 0.33 |
| MaxDrawdown(%) | -11.25 | -12.26 | -18.35 | -18.25 | -15.56 | -15.13 ± 3.30 |
| TimeInMarketPct | 69.95 | 57.14 | 68.71 | 69.05 | 72.90 | 67.55 ± 6.05 |
| ExposureAdjReturnPct | 89.23 | 40.18 | 57.29 | 71.96 | 64.59 | 64.65 ± 18.10 |
| Trades | 115 | 141 | 111 | 110 | 97 | 115 ± 16 |

Full test (B&H +46.36%) - PredHL Pure Trough2Peak:

| metric | seed 42 | seed 123 | seed 456 | seed 789 | seed 2024 | mean ± std |
|---|---|---|---|---|---|---|
| TotalReturn(%) | 21.17 | 8.88 | 38.71 | 48.00 | 43.28 | 32.01 ± 16.43 |
| Sharpe | 0.50 | 0.27 | 0.80 | 0.96 | 0.86 | 0.68 ± 0.29 |
| Calmar | 0.38 | 0.19 | 0.85 | 0.87 | 0.85 | 0.63 ± 0.32 |
| MaxDrawdown(%) | -14.71 | -12.83 | -11.41 | -13.52 | -12.61 | -13.02 ± 1.21 |
| TimeInMarketPct | 59.18 | 43.65 | 57.71 | 57.37 | 63.27 | 56.24 ± 7.42 |
| ExposureAdjReturnPct | 35.77 | 20.34 | 67.08 | 83.67 | 68.41 | 55.05 ± 26.07 |
| Trades | 94 | 106 | 94 | 98 | 82 | 95 ± 9 |

2022 stress (B&H -17.32%) - PredHL Pure Peak:

| metric | seed 42 | seed 123 | seed 456 | seed 789 | seed 2024 | mean ± std |
|---|---|---|---|---|---|---|
| TotalReturn(%) | -3.83 | -6.36 | -2.72 | 0.56 | -2.85 | -3.04 ± 2.49 |
| Sharpe | -0.19 | -0.42 | -0.09 | 0.14 | -0.11 | -0.13 ± 0.20 |
| Calmar | -0.48 | -0.72 | -0.34 | 0.07 | -0.35 | -0.36 ± 0.29 |
| MaxDrawdown(%) | -11.26 | -12.26 | -11.37 | -11.02 | -11.45 | -11.47 ± 0.47 |
| TimeInMarketPct | 59.22 | 50.84 | 59.78 | 60.89 | 63.13 | 58.77 ± 4.68 |
| ExposureAdjReturnPct | -6.47 | -12.51 | -4.55 | 0.92 | -4.51 | -5.42 ± 4.83 |
| Trades | 31 | 29 | 30 | 28 | 26 | 29 ± 2 |

2022 stress (B&H -17.32%) - PredHL Pure Trough2Peak:

| metric | seed 42 | seed 123 | seed 456 | seed 789 | seed 2024 | mean ± std |
|---|---|---|---|---|---|---|
| TotalReturn(%) | -6.67 | -7.84 | -6.73 | -3.44 | -1.63 | -5.26 ± 2.61 |
| Sharpe | -0.51 | -0.66 | -0.50 | -0.22 | -0.05 | -0.39 ± 0.25 |
| Calmar | -0.63 | -0.92 | -0.82 | -0.36 | -0.18 | -0.58 ± 0.31 |
| MaxDrawdown(%) | -14.71 | -11.84 | -11.40 | -13.52 | -12.61 | -12.82 ± 1.33 |
| TimeInMarketPct | 50.28 | 36.31 | 46.37 | 46.37 | 54.75 | 46.82 ± 6.81 |
| ExposureAdjReturnPct | -13.27 | -21.59 | -14.51 | -7.42 | -2.98 | -11.95 ± 7.11 |
| Trades | 20 | 20 | 22 | 22 | 19 | 21 ± 1 |

### L=90, H=30

Training:

| metric | seed 42 | seed 123 | seed 456 | seed 789 | seed 2024 | mean ± std |
|---|---|---|---|---|---|---|
| best epoch | 6 | 6 | 5 | 5 | 7 | 6 ± 1 |
| best val SmoothL1 | 0.611461 | 0.609709 | 0.610816 | 0.606422 | 0.610663 | 0.609814 ± 0.001997 |
| stopped epoch | 12 | 12 | 11 | 11 | 13 | 12 ± 1 |
| runtime_s | 209.0 | 245.7 | 224.7 | 224.6 | 266.0 | 234.0 ± 22.1 |

Raw logic-error rate (%):

| metric | seed 42 | seed 123 | seed 456 | seed 789 | seed 2024 | mean ± std |
|---|---|---|---|---|---|---|
| test AR viol | 0.0000 | 5.1408 | 0.0000 | 0.0000 | 0.0000 | 1.0282 ± 2.2991 |
| test AR H<L | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 ± 0.0000 |
| test AR C>H | 0.0000 | 5.1408 | 0.0000 | 0.0000 | 0.0000 | 1.0282 ± 2.2991 |
| test AR C<L | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 ± 0.0000 |
| val AR viol | 0.7608 | 0.4275 | 0.0000 | 0.0000 | 0.0000 | 0.2376 ± 0.3461 |
| val AR H<L | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 ± 0.0000 |
| val AR C>H | 0.0000 | 0.4275 | 0.0000 | 0.0000 | 0.0000 | 0.0855 ± 0.1912 |
| val AR C<L | 0.7608 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1522 ± 0.3402 |
| test TF viol | 1.2089 | 1.9757 | 0.2973 | 0.0900 | 0.1369 | 0.7418 ± 0.8260 |

Per-step test AR logic-error % (h=1..30):
- seed 42: 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
- seed 123: 0.0, 0.0, 0.0, 0.0, 2.7, 38.3, 39.7, 1.5, 0.0, 0.0, 0.0, 0.0, 2.2, 0.1, 0.0, 0.0, 0.0, 0.0, 5.0, 23.0, 28.8, 12.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
- seed 456: 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
- seed 789: 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
- seed 2024: 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

Test price MAE and drift:

| metric | seed 42 | seed 123 | seed 456 | seed 789 | seed 2024 | mean ± std |
|---|---|---|---|---|---|---|
| High MAE h1..30 | 13.1785 | 13.0766 | 14.2322 | 13.1810 | 14.0920 | 13.5520 ± 0.5607 |
| Low MAE h1..30 | 14.3796 | 14.4911 | 14.6624 | 14.4063 | 14.8512 | 14.5581 ± 0.1976 |
| Close MAE h1..30 | 13.9584 | 14.0336 | 14.6856 | 13.9815 | 14.7842 | 14.2886 ± 0.4097 |
| pred Close drift h=30 (%) | 1.8912 | 3.1580 | 0.2900 | 1.6912 | 0.2287 | 1.4518 ± 1.2255 |
| actual Close drift h=30 (%) | 1.4835 | 1.4835 | 1.4835 | 1.4835 | 1.4835 | 1.4835 ± 0.0000 |

Full test (B&H +50.25%) - PredHL Pure Peak:

| metric | seed 42 | seed 123 | seed 456 | seed 789 | seed 2024 | mean ± std |
|---|---|---|---|---|---|---|
| TotalReturn(%) | 24.58 | 39.74 | -2.68 | 44.51 | -5.33 | 20.16 ± 23.28 |
| Sharpe | 0.52 | 0.73 | 0.01 | 0.82 | -0.05 | 0.41 ± 0.40 |
| Calmar | 0.44 | 0.58 | -0.05 | 0.65 | -0.08 | 0.31 ± 0.35 |
| MaxDrawdown(%) | -15.14 | -17.94 | -15.18 | -17.59 | -19.85 | -17.14 ± 2.00 |
| TimeInMarketPct | 63.50 | 68.90 | 50.47 | 65.61 | 52.93 | 60.28 ± 8.11 |
| ExposureAdjReturnPct | 38.71 | 57.68 | -5.31 | 67.84 | -10.07 | 29.77 ± 35.80 |
| Trades | 129 | 107 | 138 | 126 | 144 | 129 ± 14 |

Full test (B&H +50.25%) - PredHL Pure Trough2Peak:

| metric | seed 42 | seed 123 | seed 456 | seed 789 | seed 2024 | mean ± std |
|---|---|---|---|---|---|---|
| TotalReturn(%) | 43.51 | 49.71 | -1.12 | 45.84 | 3.65 | 28.32 ± 24.85 |
| Sharpe | 0.97 | 1.05 | 0.03 | 1.01 | 0.15 | 0.64 ± 0.51 |
| Calmar | 1.25 | 0.85 | -0.02 | 1.27 | 0.10 | 0.69 ± 0.62 |
| MaxDrawdown(%) | -8.94 | -14.90 | -17.62 | -9.27 | -10.63 | -12.27 ± 3.82 |
| TimeInMarketPct | 49.30 | 56.34 | 30.05 | 52.82 | 32.75 | 44.25 ± 12.03 |
| ExposureAdjReturnPct | 88.26 | 88.24 | -3.73 | 86.79 | 11.15 | 54.14 ± 46.34 |
| Trades | 102 | 94 | 80 | 98 | 88 | 92 ± 9 |

2022 stress (B&H -15.12%) - PredHL Pure Peak:

| metric | seed 42 | seed 123 | seed 456 | seed 789 | seed 2024 | mean ± std |
|---|---|---|---|---|---|---|
| TotalReturn(%) | -6.47 | -8.76 | -3.20 | -8.40 | -7.28 | -6.82 ± 2.22 |
| Sharpe | -0.46 | -0.68 | -0.23 | -0.65 | -0.61 | -0.53 ± 0.19 |
| Calmar | -0.77 | -1.06 | -0.60 | -0.94 | -0.97 | -0.87 ± 0.18 |
| MaxDrawdown(%) | -14.03 | -13.66 | -8.96 | -14.78 | -12.41 | -12.77 ± 2.29 |
| TimeInMarketPct | 55.03 | 59.06 | 47.65 | 57.05 | 49.66 | 53.69 ± 4.86 |
| ExposureAdjReturnPct | -11.76 | -14.83 | -6.72 | -14.72 | -14.66 | -12.54 ± 3.50 |
| Trades | 28 | 26 | 24 | 28 | 25 | 26 ± 2 |

2022 stress (B&H -15.12%) - PredHL Pure Trough2Peak:

| metric | seed 42 | seed 123 | seed 456 | seed 789 | seed 2024 | mean ± std |
|---|---|---|---|---|---|---|
| TotalReturn(%) | 2.44 | -5.72 | -0.20 | 1.04 | 0.93 | -0.30 ± 3.17 |
| Sharpe | 0.33 | -0.51 | 0.04 | 0.19 | 0.18 | 0.05 ± 0.33 |
| Calmar | 0.47 | -0.67 | -0.04 | 0.19 | 0.23 | 0.04 ± 0.43 |
| MaxDrawdown(%) | -8.94 | -14.25 | -8.74 | -9.27 | -6.97 | -9.63 ± 2.73 |
| TimeInMarketPct | 38.93 | 42.95 | 26.85 | 39.60 | 35.57 | 36.78 ± 6.14 |
| ExposureAdjReturnPct | 6.27 | -13.32 | -0.74 | 2.63 | 2.61 | -0.51 ± 7.58 |
| Trades | 18 | 18 | 13 | 18 | 17 | 17 ± 2 |

### Overview across L

| L | test AR viol % mean±std | seeds with test AR = 0% | val AR viol % mean±std | Close MAE mean±std | full Peak return mean±std | full T2P return mean±std | full T2P time-in-market mean±std | stress Peak return mean±std | stress T2P return mean±std |
|---|---|---|---|---|---|---|---|---|---||
| 10 | 0.39 ± 0.87 | 4/5 | 0.13 ± 0.21 | 15.34 ± 1.94 | 41.87 ± 10.86 | 49.41 ± 19.61 | 60.66 ± 5.10 | -12.22 ± 3.64 | -1.91 ± 2.43 |
| 60 | 0.87 ± 1.31 | 2/5 | 0.27 ± 0.34 | 14.49 ± 0.58 | 44.30 ± 14.53 | 32.01 ± 16.43 | 56.24 ± 7.42 | -3.04 ± 2.49 | -5.26 ± 2.61 |
| 90 | 1.03 ± 2.30 | 4/5 | 0.24 ± 0.35 | 14.29 ± 0.41 | 20.16 ± 23.28 | 28.32 ± 24.85 | 44.25 ± 12.03 | -6.82 ± 2.22 | -0.30 ± 3.17 |

Stability notes:
- L=10: test AR 0% in 4/5 seeds (seed 456: 1.95%).
- L=60: test AR 0% in 2/5 seeds (42, 456); seed 123 0.67% (C<L), seed 789 0.51%, seed 2024 3.16%.
- L=90: test AR 0% in 4/5 seeds; seed 123 5.14% (C>H).
- PredHL Pure Trough2Peak stays active in all 15 runs (full-test time in market >= 30%). Full-test returns vary strongly by seed, especially L=90 (Peak -5.33% to +44.51%).
