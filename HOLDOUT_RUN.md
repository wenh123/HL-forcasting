# Reproducing the held-out instrument comparison

The frozen design is HOLDOUT_PLAN.md at f2f8ec7459052a17688519c61184101ae66ac929.
Use the Linux environment in CI_EXPERIMENTS.md and an empty working
output tree at the repository root. Follow those instructions to prepare
market/ for the original four funds and reference/ for their softplus medians.
Use provider-approved Yahoo chart JSON for TLT, EFA and XLE from 2000-01-01
through 2025-12-31, including distributions and splits. Save to
market/SYMBOL-daily.json. The study request parameters were
period1=946684800, period2=1767225600, interval=1d, events=div%2Csplits.
Keep all inputs and generated paths private. Vendor histories may change.

~~~bash
set -e
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest
pids=()
for i in 0 1 2 3 4 5; do
  CUDA_VISIBLE_DEVICES=$((i%2)) python -u -m src.holdout "$i" 6 >"worker$i.log" 2>&1 &
  pids+=($!)
done
python -m src.holdout_score ranges
for pid in "${pids[@]}"; do wait "$pid"; done
python -m src.holdout_score score
~~~

A single CUDA worker can instead run python -m src.holdout 0 1.
A replication overwrites files. Use a fresh directory to avoid mixed runs.
Each neural fit saves weights, log, metadata and USD paths in fits/.
The 31 linear quantile models save the evaluated width predictions
in evaluation/ with a validation-selected moving median. These widths
and all errors are in origin-close basis points. The ten inputs use
the observed same-day close as the denominator for each historical range.
The first training bar supplies lag context. Target windows are disjoint
from validation and test partitions although adjacent origins overlap.

evaluation/metrics.csv contains 28 historical rows and three new ones.
hard and direct denote endpoint loss. quantile and median are width-only.
evaluation/contrasts.csv uses only the three new instruments. Negative
values favor recursive softplus. The three 30-session tests are primary.
Separate Holm adjustments at 15 and 60 are sensitivity analyses.
The raw pinball objective is optimized numerically to a fixed budget.
The regression estimates the conditional median of width, not interval
coverage. Direct neural prediction still compounds predicted daily changes
after the single network call. Its inputs include deterministic queries
in place of shifted labels, so the training problem also changes.
