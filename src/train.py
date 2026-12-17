"""Train the HL and Close-only checkpoints that artifacts.py expects.

For each requested (L, H) pair this trains two DecoderOnlyTSModel instances
with teacher forcing (model.forward(hist_feat, tgt_in) against the main
regression loss -- the paper's Smooth L1 loss (beta=0.1) by default, or MSE --
plus, for the HL model, the paper's soft structural penalty L_struct):
  - the "HL" model, d_out=3, predicting relative High/Low/Close together
  - the "Close" model, d_out=1, predicting relative Close only

and writes, into --ckpt-dir (default: config.CKPT_DIR = "model_checkpoints"):
  model_hl_L{L}_H{H}.pt
  model_close_L{L}_H{H}.pt
  scalers_hl.pkl      -> {(L, H): Scalers, ...}
  scalers_close.pkl   -> {(L, H): Scalers, ...}

matching exactly what artifacts.load_pretrained_artifacts() reads, and using
the config.MODEL_* architecture constants (d_model/nhead/num_layers/d_ff/
dropout) that artifacts.py reconstructs before loading each state dict.

The Scalers saved per (L, H) are literally the object make_dataloaders()
fits for that (L, H, csv_path); since rebuild_evaluation_dataloaders() later
calls make_dataloaders() the same way, its dataloaders stay numerically
consistent with what these checkpoints were trained on.

Run with:
    python -m src.train
    python -m src.train --pairs 60:30 90:30 --epochs 60
    python -m src.train --pairs 10:30 --models hl --struct-weight 0.05
    python -m src.train --pairs 10:30 --models hl --loss smooth_l1 --smooth-l1-beta 0.1 --struct-weight 0.05

Main regression loss (Eaai261020.tex, eq. original-3-24/3-25):

    L_SmoothL1 = mean_i z_i,  z_i = (x_i^2) / (2 beta)      if |x_i| < beta
                                   |x_i| - beta / 2         otherwise
    with x_i = yhat_i - y_i, beta = 0.1,

averaged over the High/Low/Close channels and the forecasting steps; this is
exactly nn.SmoothL1Loss(beta=0.1).  --loss mse selects nn.MSELoss() instead
(the loss used by earlier runs of this script).  The same main loss is used for
the HL model and the Close-only model.

Soft structural penalty (Eaai261020.tex, eq. \ref{eq:constraint}):

    L_total = L_reg + (lambda_HL / H) * sum_h max(0, L_h - H_h)
                    + (lambda_C  / H) * sum_h [max(0, L_h - C_h) + max(0, C_h - H_h)]

The network outputs standardized relative changes, so the prediction is first
inverse-standardized per channel (H_h, L_h, C_h = relative changes vs the
previous close). All three targets share the same previous-close base, so
L_h > H_h <=> Low > High, etc. The penalty is the L1 (plain ReLU) form of the
paper, averaged over the batch; --struct-weight sets lambda_HL = lambda_C
(paper's standard setting: 0.05; final setting adopted in this revision: 0.2). 0 disables it; it never applies to the
Close-only model (d_out=1).

Early stopping / best-checkpoint selection always uses the validation MAIN
regression loss only (Smooth L1 or MSE, as selected by --loss), never including
the structural penalty, so it is comparable across penalty weights.  When the
penalty is active both the total loss and the main regression loss are logged.
Validation main-loss values are only comparable between runs that use the same
--loss.
"""
import argparse
import copy
import pickle
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW

from . import config
from .data import make_dataloaders
from .model import DecoderOnlyTSModel

D_MODEL, NHEAD, NUM_LAYERS, D_FF, DROPOUT = (
    config.MODEL_D_MODEL, config.MODEL_NHEAD, config.MODEL_NUM_LAYERS,
    config.MODEL_D_FF, config.MODEL_DROPOUT,
)
CLOSE_COL = slice(2, 3)  # Y columns are [High, Low, Close] -> Close is index 2


def parse_pairs(raw):
    pairs = []
    for item in raw:
        l_str, h_str = item.split(":")
        pairs.append((int(l_str), int(h_str)))
    return pairs


def y_scaler_stats(scalers, device):
    """Per-channel (mean, scale) of the target StandardScalers, order [High, Low, Close]."""
    mean = torch.tensor([float(scalers.y_scalers[c].mean_[0]) for c in ("High", "Low", "Close")],
                        dtype=torch.float32, device=device)
    scale = torch.tensor([float(scalers.y_scalers[c].scale_[0]) for c in ("High", "Low", "Close")],
                         dtype=torch.float32, device=device)
    return mean, scale


def structural_penalty(pred, y_stats, lambda_hl, lambda_c):
    """Paper eq. (constraint): L1 ReLU structural penalty on inverse-standardized
    relative High/Low/Close predictions, averaged over batch and horizon.

    pred: [B, T, 3] standardized relative predictions (teacher-forced output).
    Returns the weighted penalty tensor.
    """
    mean, scale = y_stats
    rel = pred * scale + mean  # back to relative-change space
    h_rel, l_rel, c_rel = rel[..., 0], rel[..., 1], rel[..., 2]
    v_hl = torch.relu(l_rel - h_rel).mean()                                   # violates High >= Low
    v_c = (torch.relu(l_rel - c_rel) + torch.relu(c_rel - h_rel)).mean()     # violates Low <= Close <= High
    return lambda_hl * v_hl + lambda_c * v_c


def train_one_model(model, dl_train, dl_val, device, epochs, lr, patience,
                     target_slice=None, grad_clip=1.0, log_prefix="",
                     struct_weight=0.0, y_stats=None, info=None, loss_fn=None):
    model.to(device)
    opt = AdamW(model.parameters(), lr=lr)
    if loss_fn is None:
        loss_fn = nn.SmoothL1Loss(beta=0.1)
    use_struct = struct_weight > 0 and target_slice is None and y_stats is not None

    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    bad_epochs = 0
    epochs_run = 0

    for epoch in range(1, epochs + 1):
        epochs_run = epoch
        model.train()
        train_loss_sum, train_reg_sum, train_n = 0.0, 0.0, 0
        for x_hist, y_seq in dl_train:
            x_hist, y_seq = x_hist.to(device), y_seq.to(device)
            if target_slice is not None:
                y_seq = y_seq[..., target_slice]
            opt.zero_grad()
            pred = model(x_hist, y_seq)
            reg = loss_fn(pred, y_seq)
            loss = reg
            if use_struct:
                loss = reg + structural_penalty(pred, y_stats, struct_weight, struct_weight)
            loss.backward()
            if grad_clip is not None:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            train_loss_sum += loss.item() * x_hist.size(0)
            train_reg_sum += reg.item() * x_hist.size(0)
            train_n += x_hist.size(0)
        train_loss = train_loss_sum / max(1, train_n)
        train_reg = train_reg_sum / max(1, train_n)

        model.eval()
        val_loss_sum, val_reg_sum, val_n = 0.0, 0.0, 0
        with torch.no_grad():
            for x_hist, y_seq in dl_val:
                x_hist, y_seq = x_hist.to(device), y_seq.to(device)
                if target_slice is not None:
                    y_seq = y_seq[..., target_slice]
                pred = model(x_hist, y_seq)
                reg = loss_fn(pred, y_seq)
                loss = reg
                if use_struct:
                    loss = reg + structural_penalty(pred, y_stats, struct_weight, struct_weight)
                val_loss_sum += loss.item() * x_hist.size(0)
                val_reg_sum += reg.item() * x_hist.size(0)
                val_n += x_hist.size(0)
        val_loss = val_loss_sum / max(1, val_n)
        val_reg = val_reg_sum / max(1, val_n)

        if use_struct:
            print(f"{log_prefix}epoch {epoch:3d}  train_loss={train_loss:.6f}  val_loss={val_loss:.6f}"
                  f"  train_reg={train_reg:.6f}  val_reg={val_reg:.6f}")
        else:
            print(f"{log_prefix}epoch {epoch:3d}  train_loss={train_loss:.6f}  val_loss={val_loss:.6f}")

        # selection criterion: validation main regression loss (identical to val_loss when no penalty)
        if val_reg < best_val - 1e-6:
            best_val = val_reg
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"{log_prefix}early stopping at epoch {epoch} (best val_reg={best_val:.6f})")
                break

    model.load_state_dict(best_state)
    model.eval()
    if info is not None:
        info.update(best_epoch=best_epoch, best_val=best_val, epochs_run=epochs_run)
    return model, best_val


def main():
    parser = argparse.ArgumentParser(description="Train HL and Close-only checkpoints.")
    parser.add_argument("--csv-path", default=config.CSV_PATH)
    parser.add_argument("--ckpt-dir", default=config.CKPT_DIR)
    parser.add_argument("--pairs", nargs="+", default=["60:30"],
                         help="L:H pairs to train, e.g. --pairs 60:30 90:30")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--loss", choices=["smooth_l1", "mse"], default="smooth_l1",
                         help="main regression loss: paper's Smooth L1 (default) or MSE")
    parser.add_argument("--smooth-l1-beta", type=float, default=0.1,
                         help="beta of nn.SmoothL1Loss (paper: 0.1); ignored with --loss mse")
    parser.add_argument("--struct-weight", type=float, default=0.2,
                         help="lambda_HL = lambda_C of the paper's soft structural penalty "
                              "(final revision setting 0.2; paper standard 0.05). 0 disables it.")
    parser.add_argument("--models", choices=["both", "hl", "close"], default="both",
                         help="which model(s) to train")
    args = parser.parse_args()
    if args.struct_weight < 0:
        raise ValueError("--struct-weight must be >= 0")
    if args.loss == "smooth_l1" and args.smooth_l1_beta <= 0:
        raise ValueError("--smooth-l1-beta must be > 0")

    def make_loss():
        if args.loss == "smooth_l1":
            return nn.SmoothL1Loss(beta=args.smooth_l1_beta)
        return nn.MSELoss()

    loss_desc = (f"smooth_l1(beta={args.smooth_l1_beta})" if args.loss == "smooth_l1" else "mse")

    pairs = parse_pairs(args.pairs)
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    def load_existing(name):
        pth = ckpt_dir / name
        if pth.exists():
            with open(pth, "rb") as f:
                return pickle.load(f)
        return {}

    # keep entries of pairs that are not retrained in this run
    scalers_hl = load_existing("scalers_hl.pkl")
    scalers_close = load_existing("scalers_close.pkl")

    for (L, H) in pairs:
        print(f"\n=== Training L={L}, H={H} (device={config.device}, loss={loss_desc}, "
              f"struct_weight={args.struct_weight}) ===")
        dl_train, dl_val, dl_test, scalers = make_dataloaders(
            args.csv_path, L=L, H=H, batch_size=args.batch_size,
            target_mode="relative", relative_def="ratio",
        )
        d_in = len(scalers.x_cols)
        stats = y_scaler_stats(scalers, config.device)

        if args.models in ("both", "hl"):
            torch.manual_seed(args.seed)
            t0 = time.time()
            print(f"  [HL model] d_in={d_in}, d_out=3, loss={loss_desc}, struct_weight={args.struct_weight}")
            hl_model = DecoderOnlyTSModel(
                d_in=d_in, d_out=3, d_model=D_MODEL, nhead=NHEAD,
                num_layers=NUM_LAYERS, d_ff=D_FF, dropout=DROPOUT,
            )
            info = {}
            hl_model, hl_val_loss = train_one_model(
                hl_model, dl_train, dl_val, config.device, args.epochs, args.lr, args.patience,
                log_prefix="    [HL]    ", struct_weight=args.struct_weight, y_stats=stats, info=info,
                loss_fn=make_loss(),
            )
            hl_path = ckpt_dir / f"model_hl_L{L}_H{H}.pt"
            torch.save(hl_model.state_dict(), hl_path)
            scalers_hl[(L, H)] = scalers
            print(f"  saved {hl_path} (best val_loss={hl_val_loss:.6f}, best_epoch={info['best_epoch']}, "
                  f"epochs_run={info['epochs_run']}, runtime_s={time.time() - t0:.1f})")

        if args.models in ("both", "close"):
            torch.manual_seed(args.seed)
            t0 = time.time()
            print(f"  [Close model] d_in={d_in}, d_out=1, loss={loss_desc}")
            close_model = DecoderOnlyTSModel(
                d_in=d_in, d_out=1, d_model=D_MODEL, nhead=NHEAD,
                num_layers=NUM_LAYERS, d_ff=D_FF, dropout=DROPOUT,
            )
            info = {}
            close_model, close_val_loss = train_one_model(
                close_model, dl_train, dl_val, config.device, args.epochs, args.lr, args.patience,
                target_slice=CLOSE_COL, log_prefix="    [Close] ", info=info, loss_fn=make_loss(),
            )
            close_path = ckpt_dir / f"model_close_L{L}_H{H}.pt"
            torch.save(close_model.state_dict(), close_path)
            scalers_close[(L, H)] = scalers
            print(f"  saved {close_path} (best val_loss={close_val_loss:.6f}, best_epoch={info['best_epoch']}, "
                  f"epochs_run={info['epochs_run']}, runtime_s={time.time() - t0:.1f})")

    if args.models in ("both", "hl"):
        with open(ckpt_dir / "scalers_hl.pkl", "wb") as f:
            pickle.dump(scalers_hl, f)
    if args.models in ("both", "close"):
        with open(ckpt_dir / "scalers_close.pkl", "wb") as f:
            pickle.dump(scalers_close, f)
    print(f"\nSaved scaler file(s) to {ckpt_dir}/")


if __name__ == "__main__":
    main()
