"""Loading of pretrained model checkpoints/scalers and rebuilding eval dataloaders.

Split out of main.ipynb (#step3). The notebook cell ran this as top-level
script code against global variables; here it's wrapped in functions so it
can be called explicitly once the rest of the pipeline is wired up.
"""
import pickle
from pathlib import Path
from typing import Dict, Tuple

import torch

from .config import (
    CKPT_DIR,
    CSV_PATH,
    MODEL_D_FF,
    MODEL_D_MODEL,
    MODEL_DROPOUT,
    MODEL_NHEAD,
    MODEL_NUM_LAYERS,
)
from .data import Scalers, make_dataloaders
from .model import DecoderOnlyTSModel

LHKey = Tuple[int, int]


def load_pretrained_artifacts(ckpt_dir: str = CKPT_DIR):
    """Load the HL (High/Low/Close) and Close-only model checkpoints + their scalers."""
    with open(f"{ckpt_dir}/scalers_hl.pkl", "rb") as f:
        global_scalers: Dict[LHKey, Scalers] = pickle.load(f)

    global_models: Dict[LHKey, DecoderOnlyTSModel] = {}
    for (L, H), scalers in global_scalers.items():
        Dx = len(scalers.x_cols)
        model = DecoderOnlyTSModel(
            d_in=Dx, d_out=3,
            d_model=MODEL_D_MODEL, nhead=MODEL_NHEAD, num_layers=MODEL_NUM_LAYERS,
            d_ff=MODEL_D_FF, dropout=MODEL_DROPOUT,
        )
        ckpt_path = f"{ckpt_dir}/model_hl_L{L}_H{H}.pt"
        model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
        model.eval()
        global_models[(L, H)] = model
        print(f"[LOAD] HL model L={L}, H={H} ✓")

    if not (Path(ckpt_dir) / "scalers_close.pkl").exists():
        return global_models, global_scalers, {}, {}
    with open(f"{ckpt_dir}/scalers_close.pkl", "rb") as f:
        global_scalers_close: Dict[LHKey, Scalers] = pickle.load(f)

    global_models_close: Dict[LHKey, DecoderOnlyTSModel] = {}
    for (L, H), scalers_c in global_scalers_close.items():
        Dx = len(scalers_c.x_cols)
        model_c = DecoderOnlyTSModel(
            d_in=Dx, d_out=1,
            d_model=MODEL_D_MODEL, nhead=MODEL_NHEAD, num_layers=MODEL_NUM_LAYERS,
            d_ff=MODEL_D_FF, dropout=MODEL_DROPOUT,
        )
        ckpt_path = f"{ckpt_dir}/model_close_L{L}_H{H}.pt"
        model_c.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
        model_c.eval()
        global_models_close[(L, H)] = model_c
        print(f"[LOAD] Close model L={L}, H={H} ✓")

    return global_models, global_scalers, global_models_close, global_scalers_close


def rebuild_evaluation_dataloaders(global_scalers: Dict[LHKey, Scalers],
                                    csv_path: str = CSV_PATH,
                                    date_splits=None):
    """Rebuild val/test dataloaders for every (L, H) pair found in the HL scalers."""
    global_dl_val = {}
    global_dl_test = {}

    for (L, H) in global_scalers.keys():
        _, dl_val, dl_test, _ = make_dataloaders(
            csv_path, L=L, H=H, batch_size=64,
            date_splits=date_splits, fitted_scalers=global_scalers[(L, H)],
            target_mode="relative", relative_def="ratio"
        )
        global_dl_val[(L, H)] = dl_val
        global_dl_test[(L, H)] = dl_test
        print(f"[REBUILD] DataLoader L={L}, H={H} ✓")

    return global_dl_val, global_dl_test
