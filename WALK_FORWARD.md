# Seven expanding-window experiments on SPY, QQQ, IWM and GLD

The experiment compares **plain**, **soft** and **hard** projections on the same
full-history Transformer. It uses a 10-session history and 30 future sessions.
Each test period begins in an even year Y between 2012 and 2024. Training ends
in December of Y-3 and validation covers Y-2 and Y-1. Test origins start with
the first session of Y and stop 30 bars before the end of Y+1. Test histories
may use preceding observations. No training or validation target crosses its
partition. Parameters stay fixed within a test period. All folds are retrospective.

## Run from the repository root

Supply authorized local inputs as described in [DIAGNOSTICS.md](DIAGNOSTICS.md). Skip the download example if snapshots are present. Automated retrieval requires appropriate permission.

Use a Python environment with the packages in requirements.txt. For CUDA use
a PyTorch build compatible with the local driver. GPU runs used Python 3.10.19,
PyTorch 2.5.1+cu121, NumPy 2.2.6, pandas 2.3.3, scikit-learn 1.7.2 and matplotlib
3.10.8. Keep a fresh directory for each version or environment. A repeat fit
command skips a job if its fit.json already exists. Resume only unchanged jobs.

```sh
python -m unittest -v
mkdir -p results/market
curl -fsSL -A 'Mozilla/5.0' --max-time 45 \
  'https://query1.finance.yahoo.com/v8/finance/chart/SPY?period1=946684800&period2=1797465600&interval=1d&events=div%2Csplits' \
  -o results/market/SPY-daily.json
python -m src.walk_forward --out results/fits --device cuda
python -m src.walk_score --fits results/fits --market results/market --out results/walk --device cuda
python -m src.walk_summary --out results/walk
python -m src.walk_checks --market results/market --out results/walk
```

For CPU execution substitute cpu for cuda. For a partial run use the same
`--years 2012` on fit and score. The last two commands require all seven folds.
For two GPUs replace the single fit command with these disjoint assignments.

```sh
CUDA_VISIBLE_DEVICES=0 python -m src.walk_forward --out results/fits --device cuda --years 2012 2014 2018 2022 &
p0=$!
CUDA_VISIBLE_DEVICES=1 python -m src.walk_forward --out results/fits --device cuda --years 2016 2020 2024 &
p1=$!
wait "$p0" && wait "$p1"
```

The SPY training archive is the locally supplied CSV. Scoring reuses the [frozen extension
reader](EXTENSION.md) for the complete 2025 series and cash distributions.
The reader checks dates and overlapping closes against the archive. Although
the cached snapshot contains observations through 2026-12-16, this evaluation
uses no test targets after 2025-12-31. Vendor revisions and GPU kernels may
change results. Use the provider's data according to its terms.

## Design and output files

- The plain head uses Smooth L1. The soft head adds an ordering penalty with
  weight 0.05 or 0.20 selected per fold on seed 42. Lower validation ordering
  error takes priority, then lower dollar endpoint MAE and smaller weight.
  The hard head transforms logits into a log close increment and two positive
  gaps before returning standardized relative H/L/C. This transformation runs
  inside teacher forcing and recursive inference. The hard model has no penalty.
  The two weight candidates plus four more soft fits and five fits each for
  plain and hard yield 16 checkpoints per fold. The unused candidate is retained
  for audit. Test scoring loads only the 15 selected models.
- Each fold stores prices with shape (3, origins, 30) in H/L/C order.
  Mean and median pool five reconstructed price paths componentwise. A median
  over these five ordered paths preserves weak order. A second, adaptive policy
  chooses the lower validation endpoint MAE between mean and median, with a
  median tie break. Choices appear in choices.csv. The fixed hard median
  remains the main ensemble. The voting rule gates the median Peak strategy
  on at least three individual screens and the median screen itself.
- See [execution rules](REVISION_NOTES.md). Each portfolio starts in cash
  and is liquidated by the final origin. Predicted, ATR, fixed and filter
  exits share the same entry test at the forecast origin. Stops start on the
  third session after entry. Primary net returns include 0.5 bp per side.
  Daily returns are fractions. Portfolio and net trade returns are percentages.
  The matched schedule holds cash after an early exit until the next
  filter-only entry. The passive exposure control uses the observed fraction
  of invested return intervals and is descriptive only.
- forecast_by_fold.csv and trading_by_fold.csv include five individual seeds,
  their average scores (members), pooled prices (mean or median), and the
  validation choice (selected). Members and selected rows are derived summaries.
  Trading also includes the gated vote. The means files weight each fold
  equally. The normalized loss relative_bp is the endpoint MAE at each
  origin divided by the origin close, multiplied by 10,000, then averaged.
  repaired_bp applies the envelope first. LER_raw_pct measures ordering before
  repair. The audit independently reconstructs all forecasts from saved price
  paths, checks violations and compares equal-entry calendars.
- intervals.csv subtracts each named forecast comparator from the hard median
  in basis points. Return and absolute drawdown subtract hard median ATR
  from hard median predicted exits in percentage points. Lower loss and
  drawdown favor the first method. Higher return favors the first method.
  Circular blocks are paired within each fold. The primary length is 30
  sessions with 15 and 60 as sensitivity checks. Percentiles of 2,000
  replicates condition on the fitted models and observed folds.

## Separate QQQ, IWM and GLD fits

The following extension repeats the SPY design on three additional instruments.
It uses each fund's own OHLCV series, scalers, validation set and weights.
It is distinct from applying the original frozen SPY model to later bars.
Use the four daily snapshots described in [EXTENSION.md](EXTENSION.md).
The first available dates in these snapshots are 2000-01-03 for QQQ,
2000-05-26 for IWM and 2004-11-18 for GLD. Each first close initializes
relative targets. The seven test calendars agree with SPY. Do not backfill
early history or pool rows across instruments.

Run from the repository root after obtaining the snapshots. Use a clean
output directory for each instrument. These commands use the same split,
five seeds, two soft candidates and three heads as above. Set the device
to cpu if needed. For a two-GPU run, apply the disjoint year assignments
above to both fit and score. Complete both assignments before summarizing.

```sh
set -e
for sym in QQQ IWM GLD
do
  dir="results/refit/$sym"
  python -m src.walk_forward --symbol "$sym" --market results/market --out "$dir/fits" --device cuda
  python -m src.walk_score --symbol "$sym" --market results/market --fits "$dir/fits" --out "$dir/results" --device cuda
  python -m src.walk_summary --out "$dir/results"
  python -m src.walk_checks --symbol "$sym" --market results/market --out "$dir/results"
done
python -m src.walk_panel --root results/refit
```

The new commands accept legacy SPY fits without a symbol field only for SPY.
A score directory cannot contain prior scores for the same fold. Reconstruct
statistics directly from saved scores by rerunning walk_summary for each
instrument, followed by walk_panel. Neither command needs raw vendor files.

The panel is an equal-weight average of three within-instrument contrasts
over seven periods. SPY remains a separate reference. Both the forecast dates
and the daily return dates must match across instruments for each period.
Each bootstrap draw uses identical date indices across the three instruments
within a period, then averages paired differences across instruments and
periods before computing percentile limits. The panel/intervals.csv sign counts
describe 21 instrument-period observations, which share calendar dates and
overlapping training histories. Portfolio contrasts average separate
period returns or drawdowns. They do not describe a multi-asset portfolio.
