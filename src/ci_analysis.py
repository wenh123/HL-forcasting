"""Score new experiments on aligned calendars and resample paired loss differences."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import block_indices
from .ci_fit import HEADS, WINDOWS
from .ci_ranges import RANGES
from .extension import ASSETS, read_daily
from .walk_forward import H, SEEDS, YEARS

METHODS = HEADS + WINDOWS + RANGES
PAIRS = [("hard",m) for m in METHODS] + [("project","signed")]
SCORES = ("endpoint", "width")


def holm(p):
    order = np.argsort(p)
    adj = np.maximum.accumulate(p[order]*np.arange(len(p),0,-1))
    return np.minimum(1., adj[np.argsort(order)])


def score(df, symbol, year, diagnostics):
    pos = np.flatnonzero(df.Date.dt.year.isin([year,year+1]))[:-H]
    dates = df.Date.to_numpy()[pos]
    future = pos[:,None]+np.arange(1,H+1)
    high, low = (df[col].to_numpy()[future] for col in ("High","Low"))
    scale = 1e4/df.Close.to_numpy()[pos,None]

    def load(file, key):
        with np.load(file) as z:
            np.testing.assert_array_equal(dates,z["dates"])
            return z[key]

    reference = load(f"reference/{symbol}-{year}.npz","prices")
    mid = (reference[0]+reference[1])/2
    values = {}
    for method in ("hard",)+METHODS:
        if method in RANGES:
            width = load(f"ranges/{symbol}-{year}.npz",method)/scale
            assert width.min() >= 0
            h, l = mid+width/2, mid-width/2
            rate = np.nan
        else:
            if method=="hard" or (method=="common" and symbol=="GLD"):
                h,l,c = reference
            else:
                folder = Path("fits")/symbol/str(year)/method
                members = []
                for seed in SEEDS:
                    info = json.loads((folder/f"{seed}.json").read_text())
                    assert (info["symbol"],info["year"],info["kind"],info["seed"]) == (symbol,year,method,seed)
                    m = load(folder/f"{seed}.npz","prices")
                    assert m.shape == (3,len(pos),H) and np.isfinite(m).all() and m.min()>0
                    assert ((m[0]<m[2])|(m[1]>m[2])).sum()==info["violations"]
                    members.append(m)
                    diagnostics.append(info)
                h,l,c = np.median(members,axis=0)
            rate = ((h<c)|(l>c)).mean()
            assert method=="signed" or rate==0
        assert h.shape == l.shape == high.shape and l.min()>0
        endpoint = (abs(h-high)+abs(l-low))*scale/2
        width_loss = abs((h-l)-(high-low))*scale
        np.testing.assert_allclose(endpoint,np.maximum(abs((h+l-high-low)*scale/2),width_loss/2),atol=1e-8)
        values[method] = (endpoint.mean(1),width_loss.mean(1),rate)
    loss = pd.DataFrame({m+"_"+k:values[m][j] for m in values for j,k in enumerate(SCORES)},index=dates)
    assert np.isfinite(loss.values).all()
    loss.to_csv(f"analysis/{symbol}-{year}.csv",index_label="Date")
    rows = [dict(symbol=symbol,year=year,method=m,n=len(pos),endpoint=e.mean(),width=w.mean(),ler=r)
            for m,(e,w,r) in values.items()]
    effects = np.stack([values[a][j]-values[m][j] for a,m in PAIRS for j in range(2)],axis=1)
    return rows, dates, effects


def summarize(panel):
    point = np.stack([x.mean(0) for x in panel])
    estimate = point.mean(0)
    leave = (point.sum(0)-point)/(len(panel)-1)
    names = [(a,m,k) for a,m in PAIRS for k in SCORES]
    pd.DataFrame(leave,index=YEARS,columns=[a+"_"+m+"_"+k for a,m,k in names]).to_csv(
        "analysis/leave.csv",index_label="omitted")
    rows = []
    draws = 5000
    for block in (15,30,60):
        sim = np.zeros((draws,len(names)))
        for y,x in zip(YEARS,panel):
            idx = block_indices(len(x),block,draws,seed=42+y)
            for start in range(0,draws,100):
                sim[start:start+100] += x[idx[start:start+100]].mean(1)/len(panel)
        lo,hi = np.quantile(sim,[.025,.975],axis=0)
        p = (1+(abs(sim-estimate)>=abs(estimate)).sum(0))/(draws+1)
        adj = holm(p)
        for i,(a,m,k) in enumerate(names):
            rows.append(dict(block=block,reference=a,method=m,metric=k,delta=estimate[i],lo=lo[i],hi=hi[i],
                             p=p[i],holm=adj[i],minimum=leave[:,i].min(),maximum=leave[:,i].max()))
    pd.DataFrame(rows).to_csv("analysis/contrasts.csv",index=False)


if __name__ == "__main__":
    Path("analysis").mkdir(exist_ok=True)
    frames = {s:read_daily(Path("market"),s) for s in ASSETS}
    rows, diagnostics, panel = [], [], []
    for year in YEARS:
        folds = []
        calendar = None
        for symbol,frame in frames.items():
            stats,dates,effects = score(frame,symbol,year,diagnostics)
            if calendar is not None:
                np.testing.assert_array_equal(calendar,dates)
            calendar = dates
            rows.extend(stats)
            if symbol!="SPY":
                folds.append(effects)
        assert len(folds)==3
        panel.append(np.mean(folds,axis=0))
    assert len(diagnostics)==665 and sum(map(len,panel))==3310
    pd.DataFrame(rows).to_csv("analysis/metrics.csv",index=False)
    pd.DataFrame(diagnostics).to_csv("analysis/fits.csv",index=False)
    summarize(panel)
