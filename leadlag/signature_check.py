"""Follow-up directional contrast and next-open cost diagnostics."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from statsmodels.stats.multitest import multipletests

from .network import POOLS,ROOT_OUT,YEARS,neutral
from .signature import OUT_SIG,REPEATS,ordered,strongest,LABELS
from .network_eval import CONTROLS,nw,daily_beta
from .network_book import performance
from .backtest import permissions,simulate,SCENARIOS


def contrast(h,sector,cap,t):
    """Apply the same relabeling to both directions before comparing them."""
    w = strongest(ordered(h),10)
    rng = np.random.default_rng(202600+t)
    p = np.stack([np.arange(len(cap))]+[rng.permutation(len(cap)) for _ in range(REPEATS)])
    r = h[-1][np.argsort(p,axis=1)]
    def source(a):
        z = np.take_along_axis(r@a,p,axis=1)
        return neutral(z.T,sector,cap)
    return source(w),source(w.T)


def inspect(panel,pool):
    dates,stocks = pd.DatetimeIndex(panel["dates"]),pd.Index(panel["stocks"])
    ret = pd.DataFrame(panel["close"]).pct_change(fill_method=None).to_numpy()
    cols = ["date","stock","sector",*CONTROLS,"sig10","rev_sig10",*LABELS]
    data = pd.read_parquet(OUT_SIG/f"{pool}.parquet",columns=cols)
    rows=[]
    for d,f in data.groupby("date"):
        t = dates.get_loc(d)
        ids = stocks.get_indexer(f.stock)
        if (ids<0).any():
            raise ValueError("Missing stock")
        sec = f.sector.to_numpy()
        up,down = contrast(ret[t-59:t+1,ids],sec,f.logcap.to_numpy(),t)
        np.testing.assert_allclose(up[:,0],f.sig10,atol=1e-10,rtol=0)
        np.testing.assert_allclose(down[:,0],f.rev_sig10,atol=1e-10,rtol=0)
        delta = up-down
        for label in LABELS:
            y = f[label].to_numpy()
            ok = np.isfinite(y)
            ic = np.corrcoef(rankdata(np.column_stack([delta,up[:,0],y])[ok],axis=0).T)[:-1,-1]
            beta = daily_beta(delta[ok,:1],y[ok],f[CONTROLS].to_numpy()[ok],sec[ok])[0]
            rows.append(dict(pool=pool,date=d,label=label,ic=ic[0],random=ic[1:-1].mean(),
                             forward=ic[-1],beta=beta))
    return pd.DataFrame(rows)


def open_schedule(frame,model,dates,stocks):
    targets = {}
    for _,part in frame.groupby(frame.date.dt.year):
        for day,f in part.groupby("date"):
            t = dates.get_loc(day)
            targets[t+1] = stocks.get_indexer(f.nlargest(30,model).stock)
            if (targets[t+1]<0).any() or dates[t+2].year!=day.year:
                raise ValueError("Bad target")
        targets[t+2] = np.array([],dtype=int)
    return targets


def book(panel):
    dates,stocks = pd.DatetimeIndex(panel["dates"]),pd.Index(panel["stocks"])
    active = (panel["tradestatus"]==1)&(panel["open"]>0)
    buy,sell = permissions(stocks,panel["raw_open"],panel["preclose"],panel["is_st"],active)
    close = pd.DataFrame(np.where(panel["tradestatus"]==1,panel["close"],np.nan)).ffill().fillna(0)
    op = np.where(active,panel["open"],close.shift(fill_value=0))
    rows = []
    for pool in POOLS:
        frame = pd.read_parquet(OUT_SIG/f"{pool}.parquet",columns=["date","stock","sig10","rev_sig10"])
        frame = frame[frame.date.dt.year.isin(YEARS)].copy()
        frame["net_flow"] = frame.sig10-frame.rev_sig10
        for k in ("sig10","net_flow"):
            plan = open_schedule(frame,k,dates,stocks)
            for case,scale in SCENARIOS.items():
                path,_ = simulate((dates,stocks,op,close.to_numpy(),buy,sell,panel[pool+"_index"]),plan,scale)
                rows.append(dict(pool=pool,signal=k,scenario=case,
                    turnover=(path.buy_frac+path.sell_frac).mean()/2,
                    **performance(path.nav.to_numpy(),path.benchmark.to_numpy())))
    result = pd.DataFrame(rows)
    result.to_csv(OUT_SIG/"book.csv",index=False)
    print(result[["pool","signal","scenario","cagr","index_cagr","ir"]].round(4).to_string(index=False),flush=True)


def summary(daily):
    rows=[]
    for (pool,label),f in daily.groupby(["pool","label"]):
        early = f[f.date.dt.year<YEARS[0]]
        test = f[f.date.dt.year.isin(YEARS)]
        row=dict(pool=pool,label=label,dev_ic=early.ic.mean(),ic=test.ic.mean(),
                 **{str(y):test.ic[test.date.dt.year==y].mean() for y in YEARS})
        for name,x in [("ic",test.ic),("beta",test.beta),
                       ("vs_forward",test.ic-test.forward),("vs_random",test.ic-test.random)]:
            _,t,p = nw(x,4)
            row.update({name:x.mean(),name+"_t":t,name+"_p":p})
        rows.append(row)
    result = pd.DataFrame(rows)
    for name in ("ic","beta","vs_forward","vs_random"):
        result[name+"_holm"] = multipletests(result[name+"_p"],method="holm")[1]
    # Count the post-hoc contrast alongside the original tests as a sensitivity check.
    main = pd.read_csv(OUT_SIG/"summary.csv")
    pairs = pd.read_csv(OUT_SIG/"comparisons.csv")
    for name,ref in (("ic","p"),("beta","beta_p")):
        joint = np.r_[main[ref],result[name+"_p"]]
        result[name+"_joint"] = multipletests(joint,method="holm")[1][len(main):]
    joint = np.r_[pairs.p,result.vs_forward_p,result.vs_random_p]
    adjusted = multipletests(joint,method="holm")[1][len(pairs):]
    result["vs_forward_joint"],result["vs_random_joint"] = np.split(adjusted,2)
    result.to_csv(OUT_SIG/"net_summary.csv",index=False)
    print(result.round(5).to_string(index=False))


def run():
    with np.load(ROOT_OUT/"panel.npz") as panel:
        book(panel)
        frames=[]
        for pool in POOLS:
            frames.append(inspect(panel,pool))
            print(pool,"complete",flush=True)
        daily=pd.concat(frames,ignore_index=True)
    daily.to_csv(OUT_SIG/"net_daily.csv",index=False)
    summary(daily)


if __name__=="__main__":
    run()
