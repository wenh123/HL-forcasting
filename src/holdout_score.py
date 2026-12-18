"""Score the locked comparison once, after training. Dollars for paths, bp for widths."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .backtest import block_indices
from .ci_analysis import holm
from .holdout import FOLDS, H, L, NEW, SEEDS, frame_for, median_width

OUT = Path("evaluation")


def indices(df,y):
    year = df.Date.dt.year.to_numpy()
    end,cut,stop = np.searchsorted(year,[y-2,y,y+2])
    return end,np.arange(L,end-H),np.arange(end+L-1,cut-H),np.arange(cut,stop-H)


def ranges(df,y):
    end,tr,va,te = indices(df,y)
    close = df.Close.to_numpy()
    width = (df.High-df.Low).to_numpy()*1e4
    r = width/close
    z = (r-r[:end].mean())/r[:end].std()
    def features(i):
        return z[i[:,None]+np.arange(1-L,1)]
    def target(i):
        return width[i[:,None]+np.arange(1,H+1)]/close[i,None]
    q = median_width(features(tr),target(tr),features(te))
    candidates = {k:pd.Series(r).rolling(k).median().to_numpy() for k in (5,10,20,60)}
    k = min(candidates,key=lambda k: abs(candidates[k][va,None]-target(va)).mean())
    return dict(quantile=q,median=candidates[k][te],k=k,dates=df.Date.to_numpy()[te])


def pool(s,y,kind,dates):
    if kind=="hard" and s not in NEW:
        files = [Path(f"reference/{s}-{y}.npz")]
    else:
        files = [Path(f"fits/{s}-{y}-{kind}-{seed}.npz") for seed in SEEDS]
    prices = []
    for p in files:
        with np.load(p) as data:
            np.testing.assert_array_equal(dates,data["dates"])
            a = data["prices"]
            assert a.shape==(3,len(dates),H) and np.isfinite(a).all() and a.min()>0
            assert ((a[1]<=a[2])&(a[2]<=a[0])).all()
            prices.append(a)
    return np.median(prices,axis=0)


def score(s,y):
    df = frame_for(s)
    pos = indices(df,y)[-1]
    dates = df.Date.to_numpy()[pos]
    f = pos[:,None]+np.arange(1,H+1)
    h,l = (df[k].to_numpy()[f] for k in ("High","Low"))
    scale = 1e4/df.Close.to_numpy()[pos,None]
    loss = pd.DataFrame(index=dates)
    for kind in ("hard","direct"):
        a,b,c = pool(s,y,kind,dates)
        assert ((b<=c)&(c<=a)).all()
        loss[kind] = ((abs(a-h)+abs(b-l))*scale/2).mean(1)
        loss[kind+"_width"] = (abs(a-b-(h-l))*scale).mean(1)
    with np.load(OUT/f"{s}-{y}.npz") as r:
        np.testing.assert_array_equal(dates,r["dates"])
        loss["quantile"] = abs(r["quantile"]-(h-l)*scale).mean(1)
        loss["median"] = abs(r["median"][:,None]-(h-l)*scale).mean(1)
        k = int(r["k"])
    assert np.isfinite(loss.values).all() and loss.index.is_unique
    loss.to_csv(OUT/f"{s}-{y}.csv",index_label="Date")
    return dict(symbol=s,year=y,n=len(loss),k=k,**loss.mean().to_dict()),loss


def infer(panel):
    x = np.stack([panel.hard-panel.direct,panel.hard_width-panel.direct_width,
                  panel.hard_width-panel["quantile"]],axis=1)
    point = x.mean(0)
    rows = []
    for b in (30,15,60):
        idx = block_indices(len(x),b,5000,seed=2066)
        samples = x[idx].mean(1)
        lo,hi = np.quantile(samples,[.025,.975],axis=0)
        p = (1+(abs(samples-point)>=abs(point)).sum(0))/5001
        for i,key in enumerate(("direct_endpoint","direct_width","quantile_width")):
            rows.append(dict(block=b,contrast=key,delta=point[i],low=lo[i],high=hi[i],
                             p=p[i],adjusted=holm(p)[i]))
    return pd.DataFrame(rows)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    if sys.argv[1]=="ranges":
        for s,y in FOLDS:
            np.savez_compressed(OUT/f"{s}-{y}.npz",**ranges(frame_for(s),y))
            print(s,y,flush=True)
    elif sys.argv[1]=="score":
        fits = [json.loads(p.read_text()) for p in Path("fits").glob("*.json")]
        assert len(fits)==170 and all(f["parameters"]==333315 for f in fits)
        pd.DataFrame(fits).to_csv(OUT/"fits.csv",index=False)
        results,held = [],[]
        for s,y in FOLDS:
            row,loss = score(s,y)
            results.append(row)
            if s in NEW:
                if held:
                    np.testing.assert_array_equal(held[0].index,loss.index)
                held.append(loss)
        pd.DataFrame(results).to_csv(OUT/"metrics.csv",index=False)
        infer(sum(held)/len(NEW)).to_csv(OUT/"contrasts.csv",index=False)
    else:
        raise ValueError("Use ranges or score")
