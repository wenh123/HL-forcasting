# Multi-step ETF price forecasts and trading risk controls

Start with [the diagnostic replication guide](DIAGNOSTICS.md) for the fixed-midpoint
bound, feedback replay, direct baselines, Table 5 and both figures. The synthetic
checks run without market data. Full replication requires authorized local data
including the original SPY file, excluded from this branch snapshot.

This branch builds on `revision-eaai`. Run the Python modules below from the repository root.
The old `main.ipynb` predates the full-history model. Its outputs and the files in
`results_revised/` are historical. They do not describe the corrected execution rules.
See [the protocol changes](REVISION_NOTES.md) before comparing results.

See [the frozen extension](EXTENSION.md) for the later SPY evaluation, cross-instrument
transfer, saved checkpoints and paired multi-seed comparisons.

## Walk-forward evaluation

See [the expanding-window protocol](WALK_FORWARD.md) for hard-constrained outputs,
five-seed ensembles and majority voting in seven test periods from 2012 to 2025.
Each of SPY, QQQ, IWM and GLD is fitted on its own history. The three additional
ETFs share resampled dates when computing combined intervals.

## Run the study

Tested on Python 3.12, CPU. Use a clean virtual environment.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python -m src.run_study validate --out results/validation
python -m src.run_study evaluate --selection results/validation/selection.json --out results/selected
```

Each command needs a new output directory. Validation repeats the six Table 2 candidates
on L=10, H=30, seed 42. For each model, early stopping uses teacher-forced validation
regression loss. Across losses, compare autoregressive validation forecasts using
the lowest raw ordering error rate, then lowest mean High/Low MAE, then smallest
penalty. A remaining tie uses grid order. No trading results enter selection.

Evaluation trains from scratch at L=10/60/90 and seeds 42/123/456/789/2024, using
only dates common to all requested look-backs. It checks the selected data hash,
split boundaries, horizon, beta and epoch budget. Omitting `--selection` runs the fixed
paper specification (Smooth L1, beta 0.1, weight 0.2). Label it separately. All
results on the previously examined test interval are exploratory.

## Other runs

```sh
# Fixed paper hyperparameters with the corrected backtest and three trigger delays
python -m src.run_study evaluate --lookbacks 10 --triggers 3 1 2 --out results/fixed

# Match all three neural architectures and compare envelope rules
python -m src.run_study evaluate --selection results/validation/selection.json \
  --models decoder encdec itrans --envelopes --out results/architectures

# Small end-to-end check only. Do not report as research results.
python -m src.run_study evaluate --lookbacks 10 --seeds 42 --epochs 1 --draws 50 --out results/check

# Forecast-only tables with the original fixed hyperparameters and common dates
python -m src.run_arch_comparison
python -m src.run_ablations
```

The two forecast-only scripts write to `results_audit/` and retrain without private
checkpoints. For a single saved model, `python -m src.train --models hl --pairs 10:30`
followed by `python -m src.main` generates summary tables and plots. Only load
trusted, locally generated scaler pickles. Keep each training dataset and checkpoint
directory together.

For other series use `--csv PATH` with pipe-separated Date, Open, High, Low, Close,
Volume and raw prices. To freeze calendar boundaries, supply the same
`--split-dates TRAIN_END VAL_END` in both stages (ISO dates, inclusive).
Use new output folders for each series or chronological fold. Check common dates
before comparing separate runs. The included SPY file contains no dividend data.

## Reading the outputs

- `validation.csv` and `selection.json` record the candidate scores and selected setting.
- `forecasts.csv` records raw errors, range-width and path-extrema errors, parameter
  count, timing, ordering violations and envelope changes. The persistence benchmark
  repeats the origin H/L/C. The paired MAE interval uses per-origin model minus
  persistence H/L absolute errors averaged over all 30 horizons.
- `trading.csv` and `trading_summary.csv` show each run and mean/sample SD across seeds.
  `forecast_summary.csv` summarizes forecast metrics. Seed SD describes training
  variation on one realized price history.
- Under each model, envelope, period and trigger day, inspect `trades.csv` (if any),
  `daily_returns.csv`, `regimes.csv`, `costs.csv` and `paired_ci.csv`.
  Returns in the daily file are fractions. Trade returns and summary returns are percent.
  The paired file reports G3 minus each control, per seed and signal. Negative absolute
  drawdown difference favors G3. Intervals are descriptive 95% circular block bootstrap
  percentiles (30 trading days, 1,000 draws by default). A zero-volatility resample
  leaves the Sharpe interval undefined. Shorter periods than the block have no interval.
- Vary `--block`, `--draws`, `--costs 0.5 2 5 10` (per-side bps), and `--priority tp`
  for sensitivity checks. Use `--help` for all options.
