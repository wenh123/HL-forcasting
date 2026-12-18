# Reproduce the fixed-midpoint analysis and feedback replay

Run from the repository root at the commit cited in the paper. The CPU analysis
uses saved walk-forward predictions and weights, refits the log-ratio baselines
and replays affected paths. It neither downloads data nor retrains the networks.

## Test without market data

The CPU analysis used Python 3.12.4 and the versions below. The GPU training
environment is described separately in [WALK_FORWARD.md](WALK_FORWARD.md).

~~~sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt scipy==1.15.1
export MPLBACKEND=Agg
python -m unittest -v test_diagnostics
~~~

The four synthetic tests check the repair bound and shortcut, midpoint ceiling,
equal weights, circular sampling and contrast signs. The full repository suite
also needs the legacy SPY input. Keep Python assertions enabled.

## Authorized inputs for the full run

Keep authorized data, predictions, checkpoints and outputs private. This
revision grants no vendor rights. Its snapshot excludes the legacy price file.
Earlier history is unchanged. Revisions to vendor files can alter results.

* Supply DecorderOnlyS&P.csv locally at the repository root. This pipe-separated
  archive has Date, Open, High, Low, Close and Volume for 6,465 SPY sessions
  from 2000-01-03 to 2025-09-16. The training loader checks its exact digest.
  The scoring loader preserves these values on overlapping dates.
* Place authorized daily chart JSON files under results/market/ as
  SYMBOL-daily.json. Each contains chart.result[0], timestamp, indicators.quote,
  events and USD metadata. The snapshots cover 2000 or inception through
  2026-12-16. The last evaluation target is in 2025.
* With the files in place, follow the fit and score stages in WALK_FORWARD.md.
  Skip the download examples. If the 28 scored folds and corresponding
  weights are available, skip training and scoring entirely.

Reference SHA-256 checksums follow. Use local files with the listed paths.

~~~
57e1d8e7fc2f52c720a298c9724f6340ee793b18a4f31162e049bf793d7bd2b2  DecorderOnlyS&P.csv
7e4665e6afab5a7337bb98da3cdfe1b3744c8442fa3efdfc834ff48b0db63523  results/market/GLD-daily.json
fc31c3f28efb67525e53665bdeb4c21b47b34ecd85fa7485834e90e5f822ced2  results/market/IWM-daily.json
a0fef48a047820db232fba6b2d0722858446cf03259e03caef091f8722e3c437  results/market/QQQ-daily.json
d678b1ab9904bac1e9ae51ed5965e485f6ad64791d11ae0cd12a099f00797c5e  results/market/SPY-daily.json
~~~

YEAR takes even values from 2012 through 2024. FUND is QQQ, IWM or GLD.
Retain the plain and selected soft05 or soft20 fits for seeds 42, 123, 456,
789 and 2024. Each prediction file must contain all three five-member heads.

~~~
results/fits/YEAR/KIND-SEED/{fit.json,model.pt}
results/walk/YEAR/{fold.json,predictions.npz,losses.csv}
results/refit/FUND/fits/YEAR/KIND-SEED/{fit.json,model.pt}
results/refit/FUND/results/YEAR/{fold.json,predictions.npz,losses.csv}
~~~

## Generate all diagnostics

Use a new output directory. The first command rejects existing output.
Start at the second command for an existing set of 28 fold outputs.

~~~sh
set -e
export MPLBACKEND=Agg
python -m src.diagnostics --archive results/refit --spy results/fits \
  --spy-results results/walk --market results/market --out results/diagnostics
python -m src.diagnostic_summary results/diagnostics
python -m src.diagnostic_plots results/diagnostics
~~~

The replay checks dates, fit identities, origin closes and archived errors.
Only paths with ordering violations need a CPU replay. Both arms share
weights and must agree at step one. The feedback arm repairs relative changes
before the next target projection. Both arms repair completed members before
median pooling. Inspect replay_max_bp for CPU versus saved discrepancies.
The archived maximum was below 0.008 bp. For larger differences check input
versions, precision and checkpoint identities.

## Audit the outputs

| File under the output directory | Interpretation |
|---|---|
| SYMBOL/YEAR/loss.csv | Per-origin losses in origin-close bp. Suffixes _first and _last use steps 1–5 and 16–30. |
| metrics.csv | 2,240 rows across 28 folds, 16 methods and five horizon selections. Use start=1 and end=30 for full paths. Twice half gives full-width MAE. The width field is predicted width. |
| replay.csv | 280 fold/head/seed rows. Sum affected by head. The archive has 5,873 plain and 3,958 soft paths with violations. |
| table5.csv | Endpoint MAE, hard minus historical error, hard midpoint MAE and maximum attainable improvement. |
| fold_effects.csv | 35 rows including the three-fund mean in each period. |
| intervals.csv | 540 intervals across 36 contrasts, five populations and three block lengths. |
| figures/Figure-1.pdf | Paired contrasts from intervals.csv with 30-session blocks. |
| figures/Figure-2.pdf | Endpoint and full-width errors by band from metrics.csv. |

For plotting alone, run the last command with a directory containing
metrics.csv and intervals.csv from one analysis. No weights are needed.

The extra row averages QQQ, IWM and GLD equally with equal fold weights.
SPY remains separate. Table 5 reference values are 317.1713 for hard,
311.5973 for historical, 315.9433 for midpoint and 1.2280 for ceiling in bp.
Subtract before rounding. The ceiling averages the positive part of absolute
half-width error minus absolute midpoint error. It assumes fixed midpoints
and unrestricted nonnegative half-widths with access to realized outcomes.

Contrasts subtract the second method from the first. For example,
soft_feedback-paired compares repaired and raw feedback at matched weights.
soft_after-raw compares final repair after pooling with no repair.
Each length (15, 30, 60) uses 2,000 circular bootstrap draws. The fold start
year seeds the shared dates within each period. The last block is truncated.
The 2.5th and 97.5th percentiles are pointwise limits. The two separate
Holm families are documented in [CI_EXPERIMENTS.md](CI_EXPERIMENTS.md)
for S2–S5 and [HOLDOUT_RUN.md](HOLDOUT_RUN.md) for S1.
