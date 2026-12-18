"""Score a completed walk-forward fold without selecting on test performance."""
import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import config
from .backtest import (backtest_plan_predhl_pure, compute_net_trade_returns,
                       equity_curve_from_trades, position_mask_from_trades)
from .extension import ASSETS, distribution_check, origins, read_daily
from .inference import enforce_ohlc_physical_constraints
from .revision_common import H, SEEDS, price_metrics, test_origins
from .summarize_extension import statistics
from .walk_forward import L, YEARS, fold_data, make_decoder, predict_paths, select_soft, verify_fit

HEADS = ("hard", "soft", "plain")
RULES = ("predicted", "atr", "fixed", "filter")


def ensembles(paths):
    """Pool already reconstructed USD trajectories over the five model fits."""
    return {"mean": paths.mean(axis=0), "median": np.median(paths, axis=0)}


def choose_pool(errors):
    return min(("median", "mean"), key=errors.__getitem__)


def vote_mask(paths, closes):
    """Each member votes on next-close Peak entry using information available at t."""
    if len(paths) != 5:
        raise ValueError("Expected five forecasts")
    votes = []
    for prices in paths:
        high, low, _ = enforce_ohlc_physical_constraints(*prices)
        k = high.argmax(axis=1)
        tp = high.max(axis=1) * (1 - config.TP_BUFFER_BPS / 1e4)
        low_to_peak = np.minimum.accumulate(low[:, 1:], axis=1)
        sl = low_to_peak[np.arange(len(k)), np.maximum(k - 1, 0)] * (1 + config.SL_BUFFER_BPS / 1e4)
        votes.append((k > 0) & (sl < closes) & (closes < tp))
    return np.sum(votes, axis=0) >= 3


def portfolio(bars, prices, label, daily, ledger, eligible=None):
    high, low, _ = enforce_ohlc_physical_constraints(*prices)
    signal = np.stack([high, low], axis=-1)
    rows = []
    for rule in RULES:
        t = backtest_plan_predhl_pure(bars, signal, H, mode="sell_at_peak", min_hold_days=3,
                                      boundary=rule, same_day_priority="sl", eligible=eligible)
        equity = equity_curve_from_trades(t, bars).equity
        returns = equity.pct_change().iloc[1:].to_numpy()
        daily[f"{label}_{rule}"] = returns
        total, dd = statistics(returns)
        net = compute_net_trade_returns(t, config.FEE_BPS, config.SLIPPAGE_BPS, None, None)
        np.testing.assert_allclose(total, 100 * ((1 + net/100).prod() - 1), atol=1e-7)
        if len(t):
            if not ((t.origin < t.entry_date) & (t.entry_idx < t.exit_idx)).all():
                raise ValueError("Invalid execution timing")
            if (t.entry_idx.values[1:] <= t.exit_idx.values[:-1]).any():
                raise ValueError("Overlapping positions")
            ledger.append(t.assign(model=label, rule=rule, net_pct=net))
        held = position_mask_from_trades(t, len(bars)).sum()
        cash, bh_cash = distribution_check(bars, t)
        row = dict(model=label, rule=rule, trades=len(t), exposure=100 * held / len(bars),
                   return_pct=total, abs_mdd=dd, cash_pct=cash, bh_cash_pct=bh_cash)
        for cost in (2, 5, 10):
            net = compute_net_trade_returns(t, config.FEE_BPS, cost, None, None)
            row[f"cost_{cost}bp"] = 100 * ((1 + net/100).prod() - 1)
        rows.append(row)
    return rows


def loss_series(prices, truth):
    high, low, _ = prices
    return (np.abs(high - truth["aH"]) + np.abs(low - truth["aL"])).mean(axis=1) / 2


def score_fold(year, fits, market, out, device, symbol="SPY"):
    data = fold_data(year, symbol, market)
    valid = test_origins(data, "val")
    root = fits / str(year)
    candidates = [json.loads((root / f"soft{w}-42/fit.json").read_text()) for w in ("05", "20")]
    for info, kind in zip(candidates, ("soft05", "soft20")):
        verify_fit(info, symbol, year, kind, 42)
    soft = select_soft(candidates)
    if json.loads((root / "selection.json").read_text())["soft"] != soft:
        raise ValueError("Validation choice changed")
    val_rows, selections = [], {}
    for head in HEADS:
        kind = soft if head == "soft" else head
        paths = []
        for seed in SEEDS:
            folder = root / f"{kind}-{seed}"
            info = json.loads((folder / "fit.json").read_text())
            verify_fit(info, symbol, year, kind, seed)
            with np.load(folder / "validation.npz") as z:
                np.testing.assert_array_equal(valid["dates"], z["dates"])
                paths.append(z["prices"])
        errors = {}
        for method, prices in ensembles(np.stack(paths)).items():
            errors[method] = loss_series(prices, valid).mean()
        selections[head] = choose_pool(errors)
        val_rows.append(dict(head=head, kind=kind, selected=selections[head], **errors))
    dest = out / str(year)
    dest.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(val_rows).to_csv(dest / "validation.csv", index=False)

    frame = read_daily(market, symbol)
    first, last = f"{year}-01-01", f"{year+1}-12-31"
    loader, bars, truth = origins(frame, L, data["sc"], first, last)
    period = frame[frame.Date.between(first, last)]
    np.testing.assert_array_equal(bars.Date, period.Date.iloc[:-H])
    np.testing.assert_array_equal(truth["aC"][:, -1], period.Close.iloc[H:])
    meta = {"symbol": symbol, "year": year, "start": str(frame.Date.min().date()),
            "first": str(bars.Date.min().date()), "last": str(bars.Date.max().date()),
            "last_target": str(period.Date.max().date()), "origins": len(bars), "soft": soft}
    for name in ("train", "val"):
        df = data[name + "_df"]
        meta[name + "_last"] = str(df.Date.max().date())
        meta[name + "_n"] = len(data["ds_" + name])
    metrics, portfolios, ledger = [], [], []
    daily = {"Date": bars.Date.iloc[1:].to_numpy(), "passive": bars.Close.pct_change().iloc[1:].to_numpy()}
    losses = {"Date": truth["dates"]}
    saved = {"dates": truth["dates"]}

    def record(label, prices):
        repaired = enforce_ohlc_physical_constraints(*prices)
        row = price_metrics(*prices, truth)
        if label.startswith("hard") and row["LER_raw_pct"] != 0:
            raise ValueError("Hard head violated price ordering")
        losses[label] = loss_series(prices, truth)
        repaired_loss = loss_series(repaired, truth)
        row["repaired_mae"] = repaired_loss.mean()
        row["relative_bp"] = 1e4 * np.mean(losses[label] / truth["b0"])
        row["repaired_bp"] = 1e4 * np.mean(repaired_loss / truth["b0"])
        metrics.append(dict(model=label, **row))

    persistence = np.repeat(bars[["High", "Low", "Close"]].to_numpy().T[:, :, None], H, axis=2)
    record("persistence", persistence)
    for head in HEADS:
        kind = soft if head == "soft" else head
        members = []
        for seed in SEEDS:
            folder = root / f"{kind}-{seed}"
            model = make_decoder(kind, data["sc"])
            state = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
            model.load_state_dict(state)
            prices = predict_paths(model.to(device), loader, data["sc"], truth, device)
            members.append(prices)
            label = f"{head}_{seed}"
            record(label, prices)
            saved[label] = prices
            portfolios.extend(portfolio(bars, prices, label, daily, ledger))
        members = np.stack(members)
        pooled = ensembles(members)
        for method, prices in pooled.items():
            label = f"{head}_{method}"
            record(label, prices)
            portfolios.extend(portfolio(bars, prices, label, daily, ledger))
        mask = vote_mask(members, truth["b0"])
        portfolios.extend(portfolio(bars, pooled["median"], f"{head}_vote", daily, ledger, mask))
        saved[f"{head}_vote"] = mask

    np.savez_compressed(dest / "predictions.npz", **saved)
    pd.DataFrame(metrics).to_csv(dest / "forecasts.csv", index=False)
    pd.DataFrame(portfolios).to_csv(dest / "portfolios.csv", index=False)
    if ledger:
        pd.concat(ledger, ignore_index=True).to_csv(dest / "trades.csv", index=False)
    pd.DataFrame(daily).to_csv(dest / "daily.csv", index=False)
    pd.DataFrame(losses).assign(origin_close=truth["b0"]).to_csv(dest / "losses.csv", index=False)
    (dest / "fold.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("fits", "market", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--years", type=int, nargs="+", choices=YEARS, default=YEARS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--symbol", choices=ASSETS, default="SPY")
    args = parser.parse_args()
    logging.disable(logging.INFO)
    torch.set_num_threads(2)
    for year in args.years:
        print(f"Scoring {year}", flush=True)
        score_fold(year, args.fits, args.market, args.out, torch.device(args.device), args.symbol)
