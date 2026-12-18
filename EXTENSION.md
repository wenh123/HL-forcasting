# Frozen forecast and trading evaluation

Run commands from the repository root with the pinned requirements. This separate
experiment keeps the archive, selection protocol and original results intact.

## Inputs

The SPY archive ends on 2025-09-16. The study uses its exact CSV bytes for training,
selection and the historical evaluation. Reproduce the six-candidate validation
in the README first. The extension freezes Smooth L1 with beta 0.1 and weight
0.05. A different validation winner should be reported separately. No test results
are read by the training command.

Save the four Yahoo Finance daily chart responses as `SYMBOL-daily.json`. Obtain
data in accordance with the provider's terms. The following shows the request
parameters for the study snapshot. Data availability and revisions depend on the provider.

```sh
mkdir -p results/market
for symbol in SPY QQQ IWM GLD
do
  curl -fsSL -A 'Mozilla/5.0' --max-time 45 \
    "https://query1.finance.yahoo.com/v8/finance/chart/${symbol}?period1=946684800&period2=1797465600&interval=1d&events=div%2Csplits" \
    -o "results/market/${symbol}-daily.json"
done
```

Use new output and checkpoint directories. The baseline command checks common
later dates, the archived SPY dates and overlapping closing prices, and writes
a SHA-256 digest of each effective input in `inputs.csv`. Compare the digests
to the study snapshot before treating a rerun as an exact replication.

```sh
python -m src.extension_baselines --market results/market --out results/extension
python -m src.extension fit --weights results/weights
python -m src.extension score --market results/market --weights results/weights --out results/extension
python -m src.extension_diagnostics --market results/market --out results/extension
python -m src.summarize_extension --out results/extension
```

Use `--job decoder-10-42` on both fit and score for a single run. The last two
commands require all five 10-day decoder runs and the full grid, respectively.
With saved checkpoints skip the fit step. Scoring reconstructs each scaler from
the training data. Weights use PyTorch state dictionaries. Do not load untrusted files.

## Scope and interpretation

* All models forecast 30 sessions. The full-history decoder uses 10, 60 and 90
  sessions. Other 10-session models use an encoder-decoder, inverted Transformer,
  raw price inputs, a close-only target or a zero penalty. Each uses seeds
  42, 123, 456, 789 and 2024. The latter three ablations are forecast-only.
* Use common SPY origins from 2022-03-11 to 2025-08-04. The historical sample
  and its stress slice through 2022-10-12 are exploratory. Later origins span
  2025-09-17 to 2026-11-03, with targets through 2026-12-16. Only the 10-day
  full decoder transfers to QQQ, IWM and GLD. The transfer uses SPY scalers.
* Forecast errors use uncorrected prices. For trading, expand the range to include
  the forecast close, start with cash in each window, check barriers from the
  third session after entry and assume lower-first double touches. See
  [execution rules](REVISION_NOTES.md). The cash sensitivity credits distributions
  after entry through exit. The primary equity series excludes distributions.
* `forecast_by_seed.csv` and `trade_by_seed.csv` contain per-run observations.
  Corresponding summaries use sample standard deviations across initializations.
  Daily wealth and net trade multiples are reconciled before aggregation. Inactive
  portfolios contribute zero return and zero drawdown. Risk ratios for constant
  portfolios are undefined even if a legacy summary field displays zero.
* `paired_effects.csv` compares the 10-day decoder to alternatives and its screened
  Peak exits to controls. All contrasts subtract the second method. A negative
  absolute drawdown difference favors the first. The primary contrast compares
  predicted exits with ATR. Each of 2,000 draws shares circular date blocks across
  seeds and methods. Use 30 sessions as primary and 15 and 60 for sensitivity.
  Per-run files with 1,000 draws are separate diagnostics.
* `candidates.csv` records peak dates, screening rates across all origins before
  portfolio restrictions and cumulative returns under a fixed entry schedule.
  `matched_exits.csv` records net percentages for each scheduled trade. Re-entry
  waits for the next filter-only entry. This supplementary schedule differs from
  the freely re-entering primary portfolios. `horizons.csv` compares endpoint
  error before and after repair. The scaled passive control uses the realized
  fraction of exposed return intervals and is descriptive only.
