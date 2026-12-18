# Locked instrument holdout

This protocol precedes acquiring the three additional instruments for this project.
Earlier results on SPY, QQQ, IWM and GLD through 2026-12-16 informed it.
The new assets are TLT, EFA and XLE. Use all three, no performance-based
substitution. This is an unseen-instrument historical evaluation after local
refitting. Test dates are shared with prior work. This is neither zero-shot
transfer nor a prospective time holdout. Use Yahoo daily unadjusted OHLCV
from 2000 or inception. Exclude observations after 2025. Do not impute.
Train through 2021, validate 2022-23, evaluate once on 2024-25 origins
whose 30 targets remain in period. Do not tune after test scoring.

* Recursive softplus vs direct multi-output Transformer. Same causal backbone,
  333315 parameters, same softplus gaps, history, seeds, Smooth L1, optimizer,
  and validation stopping schedule as d369368. Direct uses deterministic
  polynomial horizon queries (u,u^2,u^3), u=j/30 for j=1,...,29 after start.
  No targets or predictions fed back. Compound daily predicted returns as usual.
  Pool five seeds by median of price paths.
* Linear median quantile regression for 30 full widths in origin-close bp.
  Ten standardized trailing relative ranges as in the direct range ridge.
  Minimize mean pinball at 0.5 on standardized training targets with full-batch
  Adam (zero start, 1000 steps, rate .03 then .003 after 500 and .0003 after
  900). No penalty. Truncate negative predictions at zero. Include the
  validation-selected moving median from d369368 as a scale check.
* Three primary paired tests, recursive minus direct endpoint and width MAE,
  recursive minus quantile width MAE. Average dates then assets equally.
  Use 5000 circular block draws of 30 origins (seed 2066), same dates across
  assets and methods, percentile 95% intervals, centered two-sided plus-one
  tests with Holm across three. Also report 15 and 60 as sensitivity checks,
  order violations and fund results. No trading selection. Retain all results.
* Repeat these new comparators on the original 28 asset-periods using
  archived recursive medians. Treat this as retrospective only.
* If validation or execution fails document the cause and any changes.
