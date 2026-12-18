# Output constraints and price ranges

This exploratory extension uses the original seven folds, five initialization
seeds and four datasets. It never selects a trading rule. Keep SPY separate.
Use a fresh checkout of this revision and run from the repository root.
The recorded Linux environment used Python with torch 2.5.1+cu121,
NumPy 2.2.6, pandas 2.3.3, SciPy 1.15.3 and scikit-learn 1.7.2.
CUDA kernels need not be bitwise reproducible.

Follow EXTENSION.md for the four licensed input snapshots and WALK_FORWARD.md
for all four scored archives. Put the unmodified chart files in market/
(or symlink market to results/market). Each original file should be at
results/refit/SYMBOL/results/YEAR/predictions.npz. Retain the original SPY CSV.
Do not mix outputs from different versions. The fit command skips a seed
with an existing JSON completion record.

~~~bash
set -e
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest
python -m src.ci_reference results/refit
python -m src.ci_ranges
pids=()
for i in 0 1 2 3 4 5; do
  CUDA_VISIBLE_DEVICES=$((i%2)) python -m src.ci_fit --market market --out fits --device cuda --workers 6 --index "$i" >"worker$i.log" 2>&1 &
  pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
python -m src.ci_analysis
~~~

For one GPU, replace the loop and waits with a single ci_fit call omitting
--workers and --index. For a CPU also change cuda to cpu. Keep generated
files private. The reference/ archive contains the original componentwise
hard medians. The ranges/ directory contains four forecast arrays in basis
points and the foldwise selected parameters. Each of the 665 fits saves
a state dictionary, recursive dollar forecasts, epoch log and diagnostic JSON.
The 35 GLD common-start replicates are redundant and reuse the original median.

## Reading the results

The signed and projected heads differ only in the lower clipping bound.
Both match softplus locally at zero, as does the exponential control.
Diagnostics count raw gap floor and cap contacts across two channels.
A violation is a single step where high < close or low > close.
Common starts in November 2004. Rolling uses five training years and
the same two validation years as the original study.

Range models forecast full daily widths. The midpoint for their endpoint
score is borrowed from the archived hard median. This is a controlled
width replacement, not an independent forecast of both endpoints.
Only the width comparison is standalone. CARR uses a conditional mean
objective. The other range hyperparameters minimize validation width MAE.

analysis/ contains per-origin losses, metrics.csv (period means and median
violation proportions), fits.csv, leave.csv (omit the indicated period
across all funds), and contrasts.csv. Delta is reference minus method.
Each period and each additional fund receives equal weight. For each block
length, the 20 tests comprise two scores for nine hard-median contrasts
and a matched projected-minus-signed contrast. The main length is 30.
Use 15 and 60 as sensitivity checks. The 5,000 circular draws synchronize
funds and methods within periods. The centered two-sided bootstrap test
uses a plus-one correction. Holm adjustment is within each length.
Intervals are pointwise. Selection, refitting and new regimes are outside
the resampling model. Earlier analyses are outside this exploratory family.
