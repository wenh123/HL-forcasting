"""Expanding-window single-asset training. Test scoring is a separate command."""
import argparse
import hashlib
import json
import logging
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch

from . import config
from .extension import ASSETS, read_daily
from .model import DecoderOnlyTSModel, OrderedReturns
from .revision_common import (EPOCHS, H, LR, PATIENCE, SEEDS, build_data, loaders,
                              price_metrics, test_origins, to_price)
from .train import train_one_model, y_scaler_stats

L = 10
YEARS = tuple(range(2012, 2026, 2))
ARCHIVE = "57e1d8e7fc2f52c720a298c9724f6340ee793b18a4f31162e049bf793d7bd2b2"
PENALTIES = {"soft05": .05, "soft20": .20, "plain": 0., "hard": 0.}


def verify_fit(info, symbol, year, kind, seed):
    # The original SPY-only archive predates the symbol field.
    if (info.get("symbol", "SPY"), info["year"], info["kind"], info["seed"]) != (symbol, year, kind, seed):
        raise ValueError("Checkpoint does not match asset, year, model or seed")


def fold_data(year, symbol="SPY", market=None):
    if year not in YEARS:
        raise ValueError(year)
    splits = (f"{year-3}-12-31", f"{year-1}-12-31")
    if symbol != "SPY":
        if symbol not in ASSETS or market is None:
            raise ValueError("Specify a supported asset and --market for non-SPY training")
        frame = read_daily(market, symbol)
        cols = ["Date", "Open", "High", "Low", "Close", "Volume"]
        return build_data(L, date_splits=splits, frame=frame.loc[frame.Date <= f"{year+1}-12-31", cols])
    if hashlib.sha256(Path(config.CSV_PATH).read_bytes()).hexdigest() != ARCHIVE:
        raise ValueError("Unexpected single-asset training archive")
    return build_data(L, date_splits=splits)


def make_decoder(kind, sc):
    model = DecoderOnlyTSModel()
    if kind == "hard":
        model.out = torch.nn.Sequential(model.out, OrderedReturns(*y_scaler_stats(sc, "cpu")))
    return model


def fit_decoder(data, kind, seed, device, epochs=EPOCHS):
    torch.manual_seed(seed)
    model = make_decoder(kind, data["sc"])
    train, val, _ = loaders(data, seed)
    info = dict(kind=kind, seed=seed, parameters=sum(p.numel() for p in model.parameters()))
    model, _ = train_one_model(model, train, val, device, epochs, LR, PATIENCE,
                               struct_weight=PENALTIES[kind],
                               y_stats=y_scaler_stats(data["sc"], device), info=info)
    return model, info


@torch.no_grad()
def predict_paths(model, loader, sc, actual, device):
    model.eval()
    z = torch.cat([model.predict(x.to(device), H).cpu() for x, _ in loader]).numpy()
    paths = np.stack(to_price(z, sc, actual["b0"]))
    if not np.isfinite(paths).all() or paths.min() <= 0:
        raise ValueError("Invalid predicted prices")
    return paths


def fit_job(root, year, kind, seed, device, symbol, data):
    folder = root / str(year) / f"{kind}-{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    done = folder / "fit.json"
    if done.exists():
        info = json.loads(done.read_text())
        verify_fit(info, symbol, year, kind, seed)
        return info
    print(f"Training {symbol} {year} {kind} {seed}", flush=True)
    with (folder / "epochs.log").open("w") as log, redirect_stdout(log):
        model, info = fit_decoder(data, kind, seed, device)
        actual = test_origins(data, "val")
        paths = predict_paths(model, loaders(data, seed)[1], data["sc"], actual, device)
    info.update(torch=str(torch.__version__), device=str(device),
                gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None)
    info.update(symbol=symbol, year=year, **price_metrics(*paths, actual))
    if kind == "hard" and info["LER_raw_pct"] != 0:
        raise ValueError("Invalid validation ordering")
    torch.save(model.state_dict(), folder / "model.pt")
    np.savez_compressed(folder / "validation.npz", prices=paths, dates=actual["dates"])
    done.write_text(json.dumps(info, indent=2))
    return info


def select_soft(rows):
    if {r["kind"] for r in rows} != {"soft05", "soft20"} or len(rows) != 2:
        raise ValueError("Expected the two soft-penalty validation fits")
    return min(rows, key=lambda r: (r["LER_raw_pct"], r["AvgHL_MAE"], PENALTIES[r["kind"]]))["kind"]


def fit_grid(root, years, device, symbol="SPY", market=None):
    torch.set_num_threads(2)
    logging.disable(logging.INFO)
    for year in years:
        data = fold_data(year, symbol, market)
        val = [fit_job(root, year, k, 42, device, symbol, data) for k in ("soft05", "soft20")]
        chosen = select_soft(val)
        (root / str(year) / "selection.json").write_text(json.dumps({"soft": chosen}))
        for seed in SEEDS:
            for kind in ("hard", "plain", chosen):
                fit_job(root, year, kind, seed, device, symbol, data)
        print(f"Finished {year}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--years", type=int, nargs="+", choices=YEARS, default=YEARS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--symbol", choices=ASSETS, default="SPY")
    parser.add_argument("--market", type=Path)
    args = parser.parse_args()
    fit_grid(args.out, args.years, torch.device(args.device), args.symbol, args.market)
