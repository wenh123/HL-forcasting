"""Matched output and training-window controls for the four-fund experiment."""
import argparse
import json
import logging
import math
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch

from .extension import ASSETS, origins, read_daily
from .model import OrderedReturns
from .revision_common import EPOCHS, LR, PATIENCE, build_data, loaders
from .train import train_one_model, y_scaler_stats
from .walk_forward import H, L, SEEDS, YEARS, fold_data, make_decoder, predict_paths

HEADS = ("signed", "project", "exponential")
WINDOWS = ("common", "rolling")


class GapControl(OrderedReturns):
    """Match softplus value and slope at zero, keeping the original center."""
    def __init__(self, mean, scale, kind):
        super().__init__(mean, scale)
        if kind not in HEADS:
            raise ValueError(kind)
        self.kind = kind

    def raw_gaps(self, x):
        a = math.log(2.)
        if self.kind == "exponential":
            return self.gap_scale * a * torch.exp((x / (2*a)).clamp(max=20.))
        return self.gap_scale * (a + .5*x)

    def forward(self, z):
        center = (z[..., 2]*self.scale[2] + self.mean[2]).clamp(-.25, .25)
        lower = -.25 if self.kind == "signed" else 1e-6
        u, d = self.raw_gaps(z[..., :2]).clamp(lower, .25).unbind(-1)
        log_returns = torch.stack((center+u, center-d, center), dim=-1)
        return (torch.expm1(log_returns) - self.mean) / self.scale


def tasks():
    # GLD already starts on the common date. Use its archived forecasts.
    return [(s, y, k) for y in reversed(YEARS) for k in HEADS + WINDOWS
            for s in ASSETS if (s, k) != ("GLD", "common")]


def history_start(year, kind):
    if kind not in WINDOWS:
        raise ValueError(kind)
    return "2004-11-18" if kind == "common" else f"{year-7}-01-01"


def dataset(frame, sym, year, kind, market):
    if kind in HEADS:
        return fold_data(year, sym, market)
    mask = frame.Date.between(history_start(year, kind), f"{year+1}-12-31")
    cols = ["Date", "Open", "High", "Low", "Close", "Volume"]
    return build_data(L, date_splits=(f"{year-3}-12-31", f"{year-1}-12-31"),
                      frame=frame.loc[mask, cols].reset_index(drop=True))


def fit_group(sym, year, kind, out, market, device):
    folder = out / sym / str(year) / kind
    folder.mkdir(parents=True, exist_ok=True)
    frame = read_daily(market, sym)
    data = dataset(frame, sym, year, kind, market)
    sc = data["sc"]
    loader, bars, truth = origins(frame, L, sc, f"{year}-01-01", f"{year+1}-12-31")
    assert data["train_df"].Date.max().year == year-3
    assert data["val_df"].Date.max().year == year-1
    assert len(loader.dataset) == len(frame[frame.Date.dt.year.isin([year, year+1])])-H
    for seed in SEEDS:
        done = folder / f"{seed}.json"
        if done.exists():
            continue
        torch.manual_seed(seed)
        model = make_decoder("hard" if kind in WINDOWS else "plain", sc)
        if kind in HEADS:
            layer = GapControl(*y_scaler_stats(sc, "cpu"), kind)
            model.out = torch.nn.Sequential(model.out, layer)
        train, val, _ = loaders(data, seed)
        info = dict(symbol=sym, year=year, kind=kind, seed=seed,
                    parameters=sum(p.numel() for p in model.parameters()),
                    train_start=str(data["train_df"].Date.min().date()), train_n=len(train.dataset),
                    val_n=len(val.dataset), origins=len(bars), torch=str(torch.__version__),
                    device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu")
        with (folder/f"{seed}.log").open("w") as log, redirect_stdout(log):
            train_one_model(model, train, val, device, EPOCHS, LR, PATIENCE, info=info)
        logits = []
        hook = model.out[0].register_forward_hook(lambda m, x, z: logits.append(z.detach()))
        paths = predict_paths(model, loader, sc, truth, device)
        hook.remove()
        layer = model.out[1]
        z = torch.cat(logits)
        gaps = (layer.raw_gaps(z[:, :2]) if kind in HEADS else
                torch.nn.functional.softplus(z[:, :2])*layer.gap_scale)
        info["floor_hits"] = int((gaps <= (-.25 if kind == "signed" else 1e-6)).sum())
        info["cap_hits"] = int((gaps >= .25).sum())
        info["center_hits"] = int(((z[:, 2]*layer.scale[2]+layer.mean[2]).abs() >= .25).sum())
        h, l, c = paths
        info["violations"] = int(((h<c) | (l>c)).sum())
        if kind != "signed" and info["violations"]:
            raise ValueError("Order failure")
        torch.save(model.state_dict(), folder/f"{seed}.pt")
        np.savez_compressed(folder/f"{seed}.npz", prices=paths, dates=truth["dates"])
        done.write_text(json.dumps(info, indent=2))
        print(sym, year, kind, seed, info["epochs_run"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--market", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(2)
    logging.disable(logging.INFO)
    for job in tasks()[args.index::args.workers]:
        fit_group(*job, args.out, args.market, torch.device(args.device))
