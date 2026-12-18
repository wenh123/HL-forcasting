"""Fixed-query direct Transformer and linear median regression, see HOLDOUT_PLAN.md."""
import json
import logging
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .extension import ASSETS, origins, read_daily
from .model import DecoderOnlyTSModel, OrderedReturns
from .revision_common import build_data, loaders, LR, EPOCHS, PATIENCE
from .train import train_one_model, y_scaler_stats
from .walk_forward import YEARS, SEEDS, H, L, fold_data, predict_paths

NEW = ("TLT","EFA","XLE")
MARKET = Path("market")
FOLDS = [(s,y) for y in YEARS for s in ASSETS]+[(s,2024) for s in NEW]


class Direct(DecoderOnlyTSModel):
    def forward(self, hist_feat, tgt_in):
        return self.predict(hist_feat, tgt_in.shape[1])

    def predict(self, hist_feat, H):
        u = torch.arange(1,H+1,device=hist_feat.device,dtype=hist_feat.dtype)/H
        # Parent forward shifts its input right, dropping the final query.
        queries = torch.stack((u,u.square(),u**3),dim=1)
        return super().forward(hist_feat,queries.expand(len(hist_feat),-1,-1))


def median_width(x,y,xt):
    x,y,xt = [torch.as_tensor(a,dtype=torch.float64) for a in (x,y,xt)]
    mu,sd = y.mean(0), y.std(0,unbiased=False).clamp_min(1e-10)
    target = (y-mu)/sd
    w = torch.zeros((x.shape[1],y.shape[1]),dtype=x.dtype,requires_grad=True)
    b = torch.zeros_like(mu,requires_grad=True)
    opt = torch.optim.Adam([w,b],lr=.03)
    for i in range(1000):
        if i in (500,900):
            opt.param_groups[0]["lr"] *= .1
        opt.zero_grad()
        (.5*(x@w+b-target).abs().mean()).backward()
        opt.step()
    return ((xt@w+b)*sd+mu).detach().numpy().clip(min=0.)


def frame_for(s):
    if s in NEW:
        return read_daily(MARKET,s,last_bar=pd.Timestamp("2025-12-31"))
    return read_daily(MARKET,s)


def fit(s,y,kind,seed,device):
    frame = frame_for(s)
    if s in NEW:
        data = build_data(L,date_splits=("2021-12-31","2023-12-31"),
                          frame=frame.drop(columns="Dividend"))
    else:
        data = fold_data(y,s,MARKET)
    assert data["train_df"].Date.max().year==y-3 and data["val_df"].Date.max().year==y-1
    sc = data["sc"]
    torch.manual_seed(seed)
    model = Direct() if kind=="direct" else DecoderOnlyTSModel()
    model.out = torch.nn.Sequential(model.out,OrderedReturns(*y_scaler_stats(sc,"cpu")))
    train,val,_ = loaders(data,seed)
    info = dict(symbol=s,year=y,kind=kind,seed=seed,train_n=len(train.dataset),
                parameters=sum(p.numel() for p in model.parameters()))
    assert info["parameters"]==333315
    out = Path("fits")/f"{s}-{y}-{kind}-{seed}"
    out.parent.mkdir(exist_ok=True)
    with out.with_suffix(".log").open("w") as log, redirect_stdout(log):
        train_one_model(model,train,val,device,EPOCHS,LR,PATIENCE,info=info)
    loader,_,truth = origins(frame,L,sc,f"{y}-01-01",f"{y+1}-12-31")
    prices = predict_paths(model,loader,sc,truth,device)
    h,l,c = prices
    assert ((l<=c)&(c<=h)).all()
    torch.save(model.state_dict(),out.with_suffix(".pt"))
    np.savez_compressed(out.with_suffix(".npz"),dates=truth["dates"],prices=prices)
    out.with_suffix(".json").write_text(json.dumps(info))
    print(out,info["epochs_run"],flush=True)


if __name__=="__main__":
    logging.disable(logging.INFO)
    torch.set_num_threads(2)
    jobs = [(s,y,k,i) for s,y in FOLDS for k in (("direct","hard") if s in NEW else ("direct",)) for i in SEEDS]
    for task in jobs[int(sys.argv[1])::int(sys.argv[2])]:
        fit(*task,torch.device("cuda"))
