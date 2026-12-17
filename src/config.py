"""Shared setup: logging, device, paths, and backtest/strategy configuration.

Split out of main.ipynb (#step 0 and the config block at the top of #step4).
"""
import logging
from pathlib import Path
import warnings

import matplotlib
import torch

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

CSV_PATH = str(Path(__file__).resolve().parents[1] / "DecorderOnlyS&P.csv")
CKPT_DIR = "model_checkpoints"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- DecoderOnlyTSModel architecture ---
# Single source of truth: train.py fits with these, artifacts.py reconstructs
# the architecture with these before load_state_dict(). Keep them in sync by
# always importing from here rather than hardcoding either side. Changing
# these values makes checkpoints trained under a previous setting
# incompatible (different parameter shapes) with load_pretrained_artifacts().
#
# A larger variant (192/8/3/384/0.15) was tried and measured worse on both
# validation MSE (4/6 L,H/model-type combos regressed, avg val_loss +1%) and
# downstream backtest performance (best PredHL Pure Peak TotalReturn fell
# from +11.75% to -0.17%) on this ~4,400-4,500-sample dataset -- reverted.
MODEL_D_MODEL = 128
MODEL_NHEAD = 8
MODEL_NUM_LAYERS = 2
MODEL_D_FF = 256
MODEL_DROPOUT = 0.1

matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Liberation Sans']
matplotlib.rcParams['axes.unicode_minus'] = False
warnings.filterwarnings("ignore", message=r"Glyph .* missing from font\(s\)")

# --- Evaluation / model selection ---
EVAL_SPLIT = "test"
SELECT_BY = "Sharpe"
FINAL_STRATEGY = None
FINAL_K = None

HOLDS = [30]

# --- Entry / exit timing ---
ENTRY_LAG = 1
ENTRY_WHERE = "close"
EXIT_WHERE = "close"
MIN_HOLD_DAYS_LIST = [1, 2, 3, 5]
MIN_HOLD_DAYS = 3  # Aligned with paper (Section 4.4 / Table 7-11)
ALLOW_OVERLAP = False

# --- Capital / costs ---
INITIAL_CAPITAL = 100_000.0
FEE_BPS = 0.0
SLIPPAGE_BPS = 0.5  # Aligned with paper (0.5 bps per side)
RISK_FREE_RATE = 0.0

PLOT_WHAT = "both"

# --- PredHL Pure TP/SL ---
TP_BUFFER_BPS = 10
SL_BUFFER_BPS = 10
SAME_DAY_PRIORITY = "sl"

# --- Cost model ---
COST_MODEL = "static"
SLIPPAGE_BPS_BASE = SLIPPAGE_BPS
SLIPPAGE_BPS_K_ATR = 50.0

# --- Position sizing ---
POSITION_SIZING = "all_in"
RISK_PER_TRADE_PCT = 0.02
ATR_N = 14
ATR_MULT_STOP = 2.0

USE_POS_SCALE = True
POS_SCALE_MAX = None

VALID_STRATEGY_NAMES = {
    "Close Peak", "Close Trough2Peak",
    "HL Peak", "HL Trough2Peak",
    "PredHL Pure Peak", "PredHL Pure Trough2Peak",
}

# --- Out-of-sample stress window ---
OOS_STRESS_TEST = False
OOS_START = "2022-01-03"
OOS_END = "2022-10-12"

RUN_ALL_STRATEGIES_FOR_STRESS = True

COLS_ORDER = ["Strategy", "H", "TotalReturn(%)", "B&H(%)", "CAGR(%)",
              "Sharpe", "Sortino", "Calmar", "MaxDrawdown(%)",
              "ProfitFactor", "WinRate(%)", "Trades", "AvgHoldDays",
              # Reviewer #1, Point 3: exposure-aware metrics (added by backtest.collect_summary)
              "TimeInMarketPct", "CashIdleDays", "ExposureAdjReturnPct", "ExposureAdjExcessVsBH(%)"]
