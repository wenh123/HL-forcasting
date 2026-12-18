"""Direct and time-series forecasts of full daily widths in origin-close bp."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter
from sklearn.linear_model import Ridge

from .extension import ASSETS, read_daily
from .walk_forward import YEARS, H, L

RANGES = ("median", "ewma", "carr", "direct")


def filtered(r, params, initial):
    w, a, b = params
    return lfilter([1.], [1., -b], w+a*r, zi=[b*initial])[0]


def carr(r, params, initial):
    w, a, b = params
    out = np.empty((len(r), H))
    out[:, 0] = filtered(r, params, initial)
    for h in range(1, H):
        out[:, h] = w+(a+b)*out[:, h-1]
    return out


def estimate(train):
    start = train.mean()

    def unpack(z):
        return z[0], z[1]*z[2], z[1]*(1-z[2])

    def loss(z):
        m = filtered(train, unpack(z), start)[:-1]
        return (np.log(m)+train[1:]/m).mean()

    fits = [minimize(loss, [start*(1-p), p, q], method="L-BFGS-B",
                     bounds=[(1e-6, None), (.00001, .99999), (0., 1.)])
            for p, q in [(.95,.15), (.8,.5), (.99,.05)]]
    return unpack(min((f for f in fits if f.success), key=lambda f:f.fun).x)


def forecasts(df, year):
    y = df.Date.dt.year.to_numpy()
    width = (df.High-df.Low).to_numpy()*1e4
    close = df.Close.to_numpy()
    r = width/close
    end = np.searchsorted(y, year-2)
    cut = np.searchsorted(y, year)
    train = np.arange(L, end-H)
    val = np.arange(end+L-1, cut-H)
    test = np.arange(cut, np.searchsorted(y, year+2)-H)
    truth = width[np.arange(len(df)-H)[:, None]+np.arange(1,H+1)]/close[:-H,None]
    predictions, info = {}, {}
    for name in ("median","ewma"):
        candidates = {}
        for k in (5,10,20,60):
            series = pd.Series(r)
            m = (series.rolling(k).median() if name=="median" else
                 series.ewm(span=k, adjust=False).mean()).to_numpy()
            candidates[k] = m
        best = min(candidates, key=lambda k: abs(candidates[k][val,None]-truth[val]).mean())
        predictions[name] = np.repeat(candidates[best][test,None], H, axis=1)
        info[name] = best
    params = estimate(r[:end])
    info.update(zip(("omega","alpha","beta"), params))
    predictions["carr"] = carr(r, params, r[:end].mean())[test]
    x = np.lib.stride_tricks.sliding_window_view(r,L)
    x = (x-r[:end].mean())/r[:end].std()
    models = {}
    for lam in (.0001,.001,.01,.1,1.,10.,100.):
        mdl = Ridge(alpha=len(train)*lam).fit(x[train-L+1], truth[train])
        models[lam] = mdl
    def predict(k, idx):
        return models[k].predict(x[idx-L+1]).clip(min=0.)
    best = min(models, key=lambda k: abs(predict(k,val)-truth[val]).mean())
    info["direct"] = best
    predictions["direct"] = predict(best,test)
    return dict(dates=df.Date.to_numpy()[test], **predictions), info


if __name__ == "__main__":
    root = Path(".")
    rows = []
    (root/"ranges").mkdir(exist_ok=True)
    for symbol in ASSETS:
        df = read_daily(root/"market", symbol)
        for year in YEARS:
            paths, info = forecasts(df, year)
            np.savez_compressed(root/f"ranges/{symbol}-{year}.npz", **paths)
            rows.append(dict(symbol=symbol,year=year,**info))
    pd.DataFrame(rows).to_csv(root/"ranges/parameters.csv", index=False)
